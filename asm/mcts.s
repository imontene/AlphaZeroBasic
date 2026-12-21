# AlphaZeroBasic - Pure x86-64 Assembly MCTS (PUCT + Dirichlet(0.5) + Negamax Backprop)
# Windows x64 ABI, GAS Intel syntax

.intel_syntax noprefix
.include "defs.inc"

.section .rodata
.align 16
mcts_zero:      .float 0.0
mcts_one:       .float 1.0
mcts_neg_one:   .float -1.0
mcts_neg_inf:   .float -1.0e30
mcts_keep_p:    .float 0.75             # 1.0 - DIRICHLET_EPS
mcts_dir_eps:   .float 0.25             # DIRICHLET_EPS
.align 16
mcts_sign_mask: .long  0x80000000, 0, 0, 0

.section .text
.globl mcts_node_init
.globl mcts_search
.globl select_action

# =============================================================================
# void mcts_node_init(MCTSNode* nd [rcx], const GameState* st [rdx])
# =============================================================================
mcts_node_init:
    push    rbx
    sub     rsp, 32                     # 1 push (odd) -> aligned; 32 shadow
    mov     rbx, rcx

    # Copy 48-byte GameState
    movdqu  xmm0, [rdx]
    movdqu  [rbx + MN_STATE], xmm0
    movdqu  xmm0, [rdx + 16]
    movdqu  [rbx + MN_STATE + 16], xmm0
    movdqu  xmm0, [rdx + 32]
    movdqu  [rbx + MN_STATE + 32], xmm0

    # children[0..8] = -1, edge_P/N/W = 0
    xor     eax, eax
.Lmni_loop:
    cmp     eax, MAX_ACTIONS
    jge     .Lmni_rest
    mov     dword ptr [rbx + MN_CHILDREN + rax*4], -1
    mov     dword ptr [rbx + MN_EDGE_P + rax*4], 0
    mov     dword ptr [rbx + MN_EDGE_N + rax*4], 0
    mov     dword ptr [rbx + MN_EDGE_W + rax*4], 0
    inc     eax
    jmp     .Lmni_loop

.Lmni_rest:
    mov     dword ptr [rbx + MN_TOTAL_N], 0
    mov     byte ptr [rbx + MN_EXPANDED], 0

    # Fill legal mask
    mov     rcx, rbx                    # &nd->state (offset 0)
    lea     rdx, [rbx + MN_LEGAL]
    call    game_legal_mask

    add     rsp, 32
    pop     rbx
    ret

# =============================================================================
# void mcts_search(MCTSNode* nodes [rcx], const GameState* root_st [rdx],
#                  const DualHeadNet* net [r8], uint64_t* rng [r9],
#                  int32_t num_sims [rbp+48], float c_puct [rbp+56],
#                  int32_t add_noise [rbp+64], float* out_pi [rbp+72])
# =============================================================================
mcts_search:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    rsi
    push    rdi
    push    r12
    push    r13
    push    r14
    push    r15
    # 8 pushes (even -> rsp%16==8). sub rsp, 1032 (16*64 + 8) -> 16B aligned!
    # Locals:
    #   [rsp + 32]   : enc[84]       (336B -> 32..367)
    #   [rsp + 368]  : noise[12]     (48B  -> 368..415)
    #   [rsp + 416]  : path_node[64] (256B -> 416..671)
    #   [rsp + 672]  : path_act[64]  (256B -> 672..927)
    #   [rsp + 928]  : sim_idx (4), plen (4), curr_idx (4), best_a (4)
    #   [rsp + 944]  : best_score (4), sqrt_n (4), val (4), pad (4)
    #   [rsp + 960]  : tmp_state (48B -> 960..1007)
    sub     rsp, 1032

    mov     rbx, rcx                    # nodes
    mov     r12, r8                     # net
    mov     r13, r9                     # rng

    # Determine action_size from root_st->game_id
    mov     r14d, 9
    cmp     byte ptr [rdx + GS_GAME_ID], 0
    je      .Lmcts_init_root
    mov     r14d, 7

.Lmcts_init_root:
    mov     r15d, 1                     # node_count = 1
    mov     rcx, rbx                    # &nodes[0]
    # rdx is already root_st
    call    mcts_node_init

    # Expand root if non-terminal
    cmp     byte ptr [rbx + MN_STATE + GS_TERMINAL], 0
    jne     .Lmcts_sims_start

    mov     rcx, rbx                    # &nodes[0].state
    lea     rdx, [rsp + 32]             # enc
    call    game_encode

    mov     rcx, r12                    # net
    lea     rdx, [rsp + 32]             # enc
    lea     r8,  [rbx + MN_LEGAL]       # legal
    lea     r9,  [rbx + MN_EDGE_P]      # priors
    call    nn_forward_infer

    # Optional Dirichlet(0.5) root noise
    cmp     dword ptr [rbp + 64], 0
    je      .Lmcts_root_expanded

    mov     rcx, r13                    # rng
    lea     rdx, [rbx + MN_LEGAL]       # legal
    mov     r8d, r14d                   # action_size
    lea     r9,  [rsp + 368]            # noise
    call    rng_dirichlet_half

    movss   xmm2, [rip + mcts_keep_p]
    movss   xmm3, [rip + mcts_dir_eps]
    xor     eax, eax
.Lmcts_noise_loop:
    cmp     eax, r14d
    jge     .Lmcts_root_expanded
    cmp     byte ptr [rbx + MN_LEGAL + rax], 0
    je      .Lmcts_noise_next
    movss   xmm0, [rbx + MN_EDGE_P + rax*4]
    mulss   xmm0, xmm2
    movss   xmm1, [rsp + 368 + rax*4]
    mulss   xmm1, xmm3
    addss   xmm0, xmm1
    movss   [rbx + MN_EDGE_P + rax*4], xmm0
.Lmcts_noise_next:
    inc     eax
    jmp     .Lmcts_noise_loop

.Lmcts_root_expanded:
    mov     byte ptr [rbx + MN_EXPANDED], 1

    # --- Main MCTS Simulation Loop ---
.Lmcts_sims_start:
    mov     dword ptr [rsp + 928], 0    # sim_idx = 0

.Lmcts_sim_loop:
    mov     eax, [rsp + 928]
    cmp     eax, [rbp + 48]             # sim_idx < num_sims
    jge     .Lmcts_extract_pi

    mov     dword ptr [rsp + 936], 0    # curr_idx = 0
    mov     dword ptr [rsp + 932], 0    # plen = 0

    # 1. Selection
.Lmcts_select_loop:
    mov     eax, [rsp + 936]            # curr_idx
    imul    rsi, rax, MN_SIZE
    add     rsi, rbx                    # rsi = &nodes[curr_idx]

    cmp     byte ptr [rsi + MN_EXPANDED], 0
    je      .Lmcts_expand
    cmp     byte ptr [rsi + MN_STATE + GS_TERMINAL], 0
    jne     .Lmcts_expand

    # sqrt_n = sqrt(total_N > 0 ? total_N : 1)
    mov     eax, [rsi + MN_TOTAL_N]
    test    eax, eax
    jg      .Lmcts_has_n
    mov     eax, 1
.Lmcts_has_n:
    cvtsi2ss xmm0, eax
    sqrtss  xmm0, xmm0
    mulss   xmm0, [rbp + 56]            # xmm0 = c_puct * sqrt_n (hoisted!)
    movss   [rsp + 948], xmm0

    mov     dword ptr [rsp + 940], 0    # best_a = 0
    movss   xmm4, [rip + mcts_neg_inf]  # xmm4 = best_score
    xor     edi, edi                    # a = 0

.Lmcts_puct_loop:
    cmp     edi, r14d
    jge     .Lmcts_puct_done
    cmp     byte ptr [rsi + MN_LEGAL + rdi], 0
    je      .Lmcts_puct_next

    mov     eax, [rsi + MN_EDGE_N + rdi*4]
    test    eax, eax
    jg      .Lmcts_q_nonzero
    xorps   xmm1, xmm1                  # q = 0.0f
    jmp     .Lmcts_u_calc
.Lmcts_q_nonzero:
    cvtsi2ss xmm2, eax
    movss   xmm1, [rsi + MN_EDGE_W + rdi*4]
    divss   xmm1, xmm2                  # q = W / N
.Lmcts_u_calc:
    inc     eax                         # 1 + na
    cvtsi2ss xmm2, eax
    movss   xmm3, [rsi + MN_EDGE_P + rdi*4]
    mulss   xmm3, xmm0                  # P * (c_puct * sqrt_n)
    divss   xmm3, xmm2                  # U = P * c_puct * sqrt_n / (1 + na)
    addss   xmm1, xmm3                  # score = Q + U

    ucomiss xmm1, xmm4
    jbe     .Lmcts_puct_next
    movaps  xmm4, xmm1
    mov     [rsp + 940], edi            # best_a = a
.Lmcts_puct_next:
    inc     edi
    jmp     .Lmcts_puct_loop

.Lmcts_puct_done:
    # Record path[plen] = (curr_idx, best_a)
    mov     eax, [rsp + 932]            # plen
    mov     ecx, [rsp + 936]            # curr_idx
    mov     edx, [rsp + 940]            # best_a
    mov     [rsp + 416 + rax*4], ecx
    mov     [rsp + 672 + rax*4], edx
    inc     eax
    mov     [rsp + 932], eax

    # Check child = nd->children[best_a]
    mov     eax, [rsi + MN_CHILDREN + rdx*4]
    cmp     eax, -1
    jne     .Lmcts_descend

    # Allocate new child node: child = r15d++
    mov     edi, r15d
    inc     r15d
    mov     [rsi + MN_CHILDREN + rdx*4], edi

    # Copy parent state to tmp_state, apply_move(best_a), init child node
    movdqu  xmm0, [rsi + MN_STATE]
    movdqu  [rsp + 960], xmm0
    movdqu  xmm0, [rsi + MN_STATE + 16]
    movdqu  [rsp + 976], xmm0
    movdqu  xmm0, [rsi + MN_STATE + 32]
    movdqu  [rsp + 992], xmm0

    lea     rcx, [rsp + 960]
    # edx is already best_a
    call    game_apply_move

    mov     eax, edi
    imul    rcx, rax, MN_SIZE
    add     rcx, rbx                    # &nodes[child]
    lea     rdx, [rsp + 960]            # &tmp_state
    call    mcts_node_init

    mov     eax, edi
.Lmcts_descend:
    mov     [rsp + 936], eax            # curr_idx = child
    jmp     .Lmcts_select_loop

    # 2. Expand & Evaluate leaf (rsi = &nodes[curr_idx])
.Lmcts_expand:
    cmp     byte ptr [rsi + MN_STATE + GS_TERMINAL], 0
    je      .Lmcts_eval_nn

    # Terminal value from leaf.state.player's perspective
    movsx   eax, byte ptr [rsi + MN_STATE + GS_WINNER]
    test    eax, eax
    jz      .Lmcts_term_draw
    movsx   edx, byte ptr [rsi + MN_STATE + GS_PLAYER]
    cmp     eax, edx
    je      .Lmcts_term_win
    movss   xmm0, [rip + mcts_neg_one]
    jmp     .Lmcts_backprop
.Lmcts_term_win:
    movss   xmm0, [rip + mcts_one]
    jmp     .Lmcts_backprop
.Lmcts_term_draw:
    xorps   xmm0, xmm0
    jmp     .Lmcts_backprop

.Lmcts_eval_nn:
    mov     rcx, rsi                    # &leaf->state
    lea     rdx, [rsp + 32]             # enc
    call    game_encode

    mov     rcx, r12                    # net
    lea     rdx, [rsp + 32]             # enc
    lea     r8,  [rsi + MN_LEGAL]
    lea     r9,  [rsi + MN_EDGE_P]
    call    nn_forward_infer            # xmm0 = val
    mov     byte ptr [rsi + MN_EXPANDED], 1

    # 3. Negamax Backpropagation (xmm0 = val)
.Lmcts_backprop:
    mov     ecx, [rsp + 932]            # plen
    movaps  xmm2, [rip + mcts_sign_mask]
.Lmcts_bp_loop:
    dec     ecx
    js      .Lmcts_sim_next
    xorps   xmm0, xmm2                  # val = -val

    mov     eax, [rsp + 416 + rcx*4]    # p_idx
    mov     edx, [rsp + 672 + rcx*4]    # act
    imul    rsi, rax, MN_SIZE
    add     rsi, rbx                    # &nodes[p_idx]

    inc     dword ptr [rsi + MN_EDGE_N + rdx*4]
    movss   xmm1, [rsi + MN_EDGE_W + rdx*4]
    addss   xmm1, xmm0
    movss   [rsi + MN_EDGE_W + rdx*4], xmm1
    inc     dword ptr [rsi + MN_TOTAL_N]
    jmp     .Lmcts_bp_loop

.Lmcts_sim_next:
    inc     dword ptr [rsp + 928]
    jmp     .Lmcts_sim_loop

    # --- Extract Policy Distribution pi from root.edge_N ---
.Lmcts_extract_pi:
    mov     rdi, [rbp + 72]             # out_pi
    xor     ecx, ecx                    # total = 0
    xor     eax, eax
.Lmcts_sum_n:
    cmp     eax, r14d
    jge     .Lmcts_sum_done
    add     ecx, [rbx + MN_EDGE_N + rax*4]
    inc     eax
    jmp     .Lmcts_sum_n

.Lmcts_sum_done:
    test    ecx, ecx
    jle     .Lmcts_uniform
    cvtsi2ss xmm1, ecx
    movss   xmm0, [rip + mcts_one]
    divss   xmm0, xmm1                  # inv = 1 / total
    xor     eax, eax
.Lmcts_pi_loop:
    cmp     eax, r14d
    jge     .Lmcts_done
    cvtsi2ss xmm1, dword ptr [rbx + MN_EDGE_N + rax*4]
    mulss   xmm1, xmm0
    movss   [rdi + rax*4], xmm1
    inc     eax
    jmp     .Lmcts_pi_loop

.Lmcts_uniform:
    xor     ecx, ecx
    xor     eax, eax
.Lmcts_cnt_leg:
    cmp     eax, r14d
    jge     .Lmcts_fill_u
    movzx   edx, byte ptr [rbx + MN_LEGAL + rax]
    add     ecx, edx
    inc     eax
    jmp     .Lmcts_cnt_leg
.Lmcts_fill_u:
    xorps   xmm0, xmm0
    test    ecx, ecx
    jle     .Lmcts_u_loop_start
    cvtsi2ss xmm1, ecx
    movss   xmm0, [rip + mcts_one]
    divss   xmm0, xmm1
.Lmcts_u_loop_start:
    xor     eax, eax
.Lmcts_u_loop:
    cmp     eax, r14d
    jge     .Lmcts_done
    cmp     byte ptr [rbx + MN_LEGAL + rax], 0
    je      .Lmcts_u_zero
    movss   [rdi + rax*4], xmm0
    jmp     .Lmcts_u_next
.Lmcts_u_zero:
    mov     dword ptr [rdi + rax*4], 0
.Lmcts_u_next:
    inc     eax
    jmp     .Lmcts_u_loop

.Lmcts_done:
    add     rsp, 1032
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rdi
    pop     rsi
    pop     rbx
    pop     rbp
    ret

# =============================================================================
# int32_t select_action(const float* pi [rcx], const uint8_t* legal [rdx],
#                       int32_t act_size [r8d], int32_t temp_sample [r9d],
#                       uint64_t* rng [rbp+48]) -> eax
# =============================================================================
select_action:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    rsi
    push    rdi
    sub     rsp, 40                     # 4 pushes (even) -> +40 -> 16B aligned!

    mov     rbx, rcx                    # pi
    mov     rsi, rdx                    # legal
    mov     edi, r8d                    # act_size

    test    r9d, r9d
    jz      .Lsel_greedy

    # Sample proportionally from pi
    mov     rcx, [rbp + 48]             # rng
    call    rng_next_f32                # xmm0 = r
    xorps   xmm1, xmm1                  # acc = 0.0f
    xor     r10d, r10d                  # last_legal = 0
    xor     eax, eax                    # a = 0
.Lsel_samp_loop:
    cmp     eax, edi
    jge     .Lsel_ret_last
    cmp     byte ptr [rsi + rax], 0
    je      .Lsel_samp_next
    mov     r10d, eax
    addss   xmm1, [rbx + rax*4]
    ucomiss xmm1, xmm0                  # acc >= r  (r <= acc)
    jae     .Lsel_done
.Lsel_samp_next:
    inc     eax
    jmp     .Lsel_samp_loop
.Lsel_ret_last:
    mov     eax, r10d
    jmp     .Lsel_done

.Lsel_greedy:
    xor     r10d, r10d                  # best_a = 0
    movss   xmm0, [rip + mcts_neg_one]  # best_p = -1.0f
    xor     eax, eax
.Lsel_gr_loop:
    cmp     eax, edi
    jge     .Lsel_ret_best
    cmp     byte ptr [rsi + rax], 0
    je      .Lsel_gr_next
    movss   xmm1, [rbx + rax*4]
    ucomiss xmm1, xmm0
    jbe     .Lsel_gr_next
    movaps  xmm0, xmm1
    mov     r10d, eax
.Lsel_gr_next:
    inc     eax
    jmp     .Lsel_gr_loop
.Lsel_ret_best:
    mov     eax, r10d

.Lsel_done:
    add     rsp, 40
    pop     rdi
    pop     rsi
    pop     rbx
    pop     rbp
    ret
