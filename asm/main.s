# AlphaZeroBasic - Pure x86-64 Assembly Main Driver, Self-Play, Training & Arena
# Windows x64 ABI, GAS Intel syntax

.intel_syntax noprefix
.include "defs.inc"

.section .rodata
.align 8
str_flag_game:      .asciz "--game"
str_flag_iters:     .asciz "--iters"
str_flag_games:     .asciz "--games"
str_flag_sims:      .asciz "--sims"
str_flag_epochs:    .asciz "--epochs"
str_flag_batch:     .asciz "--batch"
str_flag_egames:    .asciz "--eval-games"
str_flag_esims:     .asciz "--eval-sims"
str_flag_lr:        .asciz "--lr"
str_flag_cpuct:     .asciz "--cpuct"
str_flag_seed:      .asciz "--seed"
str_flag_json:      .asciz "--json"
str_flag_trace:     .asciz "--trace"
str_ttt:            .asciz "ttt"
str_c4:             .asciz "c4"

fmt_t_iter:         .asciz "TRACE {\"iter\":%d,"
fmt_t_sp:           .asciz "\"sp_ms\":%.3f,"
fmt_t_tr:           .asciz "\"tr_ms\":%.3f,"
fmt_t_itms:         .asciz "\"iter_ms\":%.3f,"
fmt_t_sims:         .asciz "\"sims\":%lld,"
fmt_t_sps:          .asciz "\"sims_per_sec\":%.1f,"
fmt_t_buf:          .asciz "\"buffer\":%d,"
fmt_t_pl:           .asciz "\"policy_loss\":%.4f,"
fmt_t_vl:           .asciz "\"value_loss\":%.4f}\n"

# Output format strings (single-arg sequential printf for 100% safe Windows x64 varargs)
fmt_j_head:         .asciz "{\"lang\":\"asm\",\"game\":\"%s\","
fmt_j_iters:        .asciz "\"iters\":%d,"
fmt_j_games:        .asciz "\"games_per_iter\":%d,"
fmt_j_sims:         .asciz "\"mcts_sims\":%d,"
fmt_j_epochs:       .asciz "\"train_epochs\":%d,"
fmt_j_batch:        .asciz "\"batch_size\":%d,"
fmt_j_egames:       .asciz "\"eval_games\":%d,"
fmt_j_esims:        .asciz "\"eval_sims\":%d,"
fmt_j_sp:           .asciz "\"selfplay_ms\":%.3f,"
fmt_j_tr:           .asciz "\"train_ms\":%.3f,"
fmt_j_ev:           .asciz "\"eval_ms\":%.3f,"
fmt_j_tot:          .asciz "\"total_ms\":%.3f,"
fmt_j_tsims:        .asciz "\"total_sims\":%lld,"
fmt_j_esimst:       .asciz "\"eval_sims_total\":%lld,"
fmt_j_tsamp:        .asciz "\"total_samples\":%lld,"
fmt_j_sps:          .asciz "\"sims_per_sec\":%.1f,"
fmt_j_pl:           .asciz "\"final_policy_loss\":%.4f,"
fmt_j_vl:           .asciz "\"final_value_loss\":%.4f,"
fmt_j_w:            .asciz "\"eval_wins\":%d,"
fmt_j_d:            .asciz "\"eval_draws\":%d,"
fmt_j_l:            .asciz "\"eval_losses\":%d,"
fmt_j_pct:          .asciz "\"eval_score_pct\":%.1f}\n"

fmt_h_head:         .asciz "[asm] game=%s "
fmt_h_tot:          .asciz "total=%.2fms "
fmt_h_sp:           .asciz "(selfplay=%.2fms, "
fmt_h_tr:           .asciz "train=%.2fms, "
fmt_h_ev:           .asciz "eval=%.2fms) | "
fmt_h_sps:          .asciz "sims/s=%.1f | "
fmt_h_pl:           .asciz "loss=(p:%.4f, "
fmt_h_vl:           .asciz "v:%.4f) | "
fmt_h_wdl:          .asciz "vs_random=%dW/"
fmt_h_d:            .asciz "%dD/"
fmt_h_l:            .asciz "%dL "
fmt_h_pct:          .asciz "(%.1f%%)\n"

.align 8
const_1000_d:       .double 1000.0
const_100_d:        .double 100.0
const_half_d:       .double 0.5
const_zero_d:       .double 0.0
const_lr_def:       .float  0.01
const_cpuct_def:    .float  1.5
const_one_f:        .float  1.0
const_neg_one_f:    .float  -1.0

.section .bss
.align 16
qpc_freq:           .quad 0
rng_state:          .quad 0

# Config globals
cfg_game_id:        .long 0
cfg_iters:          .long 0
cfg_games:          .long 0
cfg_sims:           .long 0
cfg_epochs:         .long 0
cfg_batch:          .long 0
cfg_eval_games:     .long 0
cfg_eval_sims:      .long 0
cfg_lr:             .long 0
cfg_cpuct:          .long 0
cfg_seed:           .quad 0
cfg_json:           .long 0
cfg_trace:          .long 0
cfg_in_dim:         .long 0
cfg_act_size:       .long 0
cfg_temp_moves:     .long 0

# Heap pointers
ptr_net:            .quad 0
ptr_buf:            .quad 0
ptr_indices:        .quad 0
ptr_hist:           .quad 0
ptr_nodes:          .quad 0

# Runtime stats
buf_len:            .long 0
buf_pos:            .long 0
stat_total_sims:    .quad 0
stat_eval_sims:     .quad 0
stat_total_samples: .quad 0
stat_sp_ms:         .quad 0
stat_tr_ms:         .quad 0
stat_ev_ms:         .quad 0
stat_tot_ms:        .quad 0
stat_p_loss:        .long 0
stat_v_loss:        .long 0
stat_wins:          .long 0
stat_draws:         .long 0
stat_losses:        .long 0
iter_sims_cur:      .quad 0
iter_sp_ms_cur:     .quad 0
iter_tr_ms_cur:     .quad 0

.section .text
.globl main

# Helper: double now_ms() -> xmm0
now_ms:
    sub     rsp, 40                     # 0 pushes -> +40 -> 16B aligned!
    lea     rcx, [rsp + 32]             # int64_t counter
    call    QueryPerformanceCounter
    mov     rax, [rsp + 32]
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rip + const_1000_d]
    mov     rax, [rip + qpc_freq]
    cvtsi2sd xmm1, rax
    divsd   xmm0, xmm1
    add     rsp, 40
    ret

# Helper: print_double(const char* fmt [rcx], double val [xmm1])
# Copies xmm1 into rdx per Windows x64 varargs ABI!
print_double:
    sub     rsp, 40
    movq    rdx, xmm1
    call    printf
    add     rsp, 40
    ret

# =============================================================================
# int main(int argc [ecx], char** argv [rdx])
# =============================================================================
main:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    rsi
    push    rdi
    push    r12
    push    r13
    push    r14
    push    r15
    # 8 pushes (even). Reserve 360 bytes (16*22 + 8 = 360 -> 16B aligned!).
    # Locals:
    #   [rsp + 64]  : GameState state (48B -> 64..111)
    #   [rsp + 112] : float pi[12]    (48B -> 112..159)
    #   [rsp + 160] : uint8_t legal[16] (16B -> 160..175)
    #   [rsp + 176] : int legal_acts[12] (48B -> 176..223)
    #   [rsp + 224] : double t_total_start (8B)
    #   [rsp + 232] : double t0 (8B)
    #   [rsp + 240] : float pl (4B), float vl (4B), float ep_p (4B), float ep_v (4B)
    #   [rsp + 256] : int it (4), int g (4), int ep (4), int n_batches (4)
    #   [rsp + 272] : int hlen (4), int move_idx (4), int az_player (4), int start_b (4)
    #   [rsp + 288] : int argc_save (4), pad (4), char** argv_save (8)
    #   Note: [rsp+32..63] available for stack args 5..8 of calls!
    sub     rsp, 360

    mov     [rsp + 288], ecx            # argc
    mov     [rsp + 296], rdx            # argv

    # QueryPerformanceFrequency
    lea     rcx, [rip + qpc_freq]
    call    QueryPerformanceFrequency

    # Defaults
    mov     dword ptr [rip + cfg_game_id], 0
    mov     dword ptr [rip + cfg_iters], 4
    mov     dword ptr [rip + cfg_games], 10
    mov     dword ptr [rip + cfg_sims], 40
    mov     dword ptr [rip + cfg_epochs], 5
    mov     dword ptr [rip + cfg_batch], 32
    mov     dword ptr [rip + cfg_eval_games], 20
    mov     dword ptr [rip + cfg_eval_sims], 25
    movss   xmm0, [rip + const_lr_def]
    movss   [rip + cfg_lr], xmm0
    movss   xmm0, [rip + const_cpuct_def]
    movss   [rip + cfg_cpuct], xmm0
    mov     qword ptr [rip + cfg_seed], 42
    mov     dword ptr [rip + cfg_json], 0
    mov     dword ptr [rip + cfg_trace], 0

    # --- Parse CLI args ---
    mov     ebx, 1                      # i = 1
.Larg_loop:
    cmp     ebx, [rsp + 288]
    jge     .Larg_done
    mov     rax, [rsp + 296]            # argv
    mov     rsi, [rax + rbx*8]          # argv[i]

    # --game
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_game]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_iters
    inc     ebx
    cmp     ebx, [rsp + 288]
    jge     .Larg_done
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    lea     rdx, [rip + str_ttt]
    call    strcmp
    test    eax, eax
    setne   al
    movzx   eax, al
    mov     [rip + cfg_game_id], eax
    jmp     .Larg_next

.Larg_chk_iters:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_iters]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_games
    inc     ebx
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    call    atoi
    mov     [rip + cfg_iters], eax
    jmp     .Larg_next

.Larg_chk_games:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_games]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_sims
    inc     ebx
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    call    atoi
    mov     [rip + cfg_games], eax
    jmp     .Larg_next

.Larg_chk_sims:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_sims]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_epochs
    inc     ebx
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    call    atoi
    mov     [rip + cfg_sims], eax
    jmp     .Larg_next

.Larg_chk_epochs:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_epochs]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_batch
    inc     ebx
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    call    atoi
    mov     [rip + cfg_epochs], eax
    jmp     .Larg_next

.Larg_chk_batch:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_batch]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_egames
    inc     ebx
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    call    atoi
    mov     [rip + cfg_batch], eax
    jmp     .Larg_next

.Larg_chk_egames:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_egames]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_esims
    inc     ebx
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    call    atoi
    mov     [rip + cfg_eval_games], eax
    jmp     .Larg_next

.Larg_chk_esims:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_esims]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_lr
    inc     ebx
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    call    atoi
    mov     [rip + cfg_eval_sims], eax
    jmp     .Larg_next

.Larg_chk_lr:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_lr]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_cpuct
    inc     ebx
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    call    atof
    cvtsd2ss xmm0, xmm0
    movss   [rip + cfg_lr], xmm0
    jmp     .Larg_next

.Larg_chk_cpuct:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_cpuct]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_seed
    inc     ebx
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    call    atof
    cvtsd2ss xmm0, xmm0
    movss   [rip + cfg_cpuct], xmm0
    jmp     .Larg_next

.Larg_chk_seed:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_seed]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_json
    inc     ebx
    mov     rax, [rsp + 296]
    mov     rcx, [rax + rbx*8]
    xor     edx, edx
    mov     r8d, 10
    call    strtoull
    mov     [rip + cfg_seed], rax
    jmp     .Larg_next

.Larg_chk_json:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_json]
    call    strcmp
    test    eax, eax
    jnz     .Larg_chk_trace
    mov     dword ptr [rip + cfg_json], 1
    jmp     .Larg_next

.Larg_chk_trace:
    mov     rcx, rsi
    lea     rdx, [rip + str_flag_trace]
    call    strcmp
    test    eax, eax
    jnz     .Larg_next
    mov     dword ptr [rip + cfg_trace], 1

.Larg_next:
    inc     ebx
    jmp     .Larg_loop

.Larg_done:
    # Set game dimensions
    cmp     dword ptr [rip + cfg_game_id], 0
    jne     .Lset_c4
    mov     dword ptr [rip + cfg_in_dim], 27
    mov     dword ptr [rip + cfg_act_size], 9
    mov     dword ptr [rip + cfg_temp_moves], 4
    jmp     .Lalloc
.Lset_c4:
    mov     dword ptr [rip + cfg_in_dim], 84
    mov     dword ptr [rip + cfg_act_size], 7
    mov     dword ptr [rip + cfg_temp_moves], 10

    # --- Allocate Heap Structures ---
.Lalloc:
    mov     ecx, 1
    mov     edx, NN_SIZE
    call    calloc
    mov     [rip + ptr_net], rax

    mov     ecx, MAX_BUFFER
    mov     edx, SMP_SIZE
    call    calloc
    mov     [rip + ptr_buf], rax

    mov     ecx, MAX_BUFFER
    mov     edx, 4
    call    calloc
    mov     [rip + ptr_indices], rax

    mov     ecx, 48
    mov     edx, SMP_SIZE
    call    calloc
    mov     [rip + ptr_hist], rax

    mov     eax, [rip + cfg_sims]
    cmp     eax, [rip + cfg_eval_sims]
    cmovl   eax, [rip + cfg_eval_sims]
    add     eax, 64
    mov     ecx, eax
    mov     edx, MN_SIZE
    call    calloc
    mov     [rip + ptr_nodes], rax

    # Init PRNG & Neural Network
    lea     rcx, [rip + rng_state]
    mov     rdx, [rip + cfg_seed]
    call    rng_init

    mov     rcx, [rip + ptr_net]
    mov     edx, [rip + cfg_in_dim]
    mov     r8d, [rip + cfg_act_size]
    lea     r9,  [rip + rng_state]
    call    nn_init

    # Start total timer
    call    now_ms
    movsd   [rsp + 224], xmm0           # t_total_start

    # --- AlphaZero Iterations Loop ---
    mov     dword ptr [rsp + 256], 0    # it = 0
.Liter_loop:
    mov     eax, [rsp + 256]
    cmp     eax, [rip + cfg_iters]
    jge     .Leval_start

    # === 1. Self-Play ===
    call    now_ms
    movsd   [rsp + 232], xmm0           # t0
    mov     qword ptr [rip + iter_sims_cur], 0

    mov     dword ptr [rsp + 260], 0    # g = 0
.Lsp_game_loop:
    mov     eax, [rsp + 260]
    cmp     eax, [rip + cfg_games]
    jge     .Lsp_done

    lea     rcx, [rsp + 64]             # &state
    mov     edx, [rip + cfg_game_id]
    call    game_reset

    mov     dword ptr [rsp + 272], 0    # hlen = 0
    mov     dword ptr [rsp + 276], 0    # move_idx = 0

.Lsp_move_loop:
    cmp     byte ptr [rsp + 64 + GS_TERMINAL], 0
    jne     .Lsp_game_end

    # mcts_search(nodes, &state, net, &rng, sims, cpuct, add_noise=1, pi)
    mov     eax, [rip + cfg_sims]
    mov     [rsp + 32], eax             # arg5: num_sims
    movss   xmm0, [rip + cfg_cpuct]
    movss   [rsp + 40], xmm0            # arg6: c_puct
    mov     dword ptr [rsp + 48], 1     # arg7: add_noise = 1
    lea     rax, [rsp + 112]            # pi
    mov     [rsp + 56], rax             # arg8: out_pi

    mov     rcx, [rip + ptr_nodes]
    lea     rdx, [rsp + 64]
    mov     r8,  [rip + ptr_net]
    lea     r9,  [rip + rng_state]
    call    mcts_search

    movsxd  rax, dword ptr [rip + cfg_sims]
    add     [rip + stat_total_sims], rax
    add     [rip + iter_sims_cur], rax

    # Record history[hlen]
    mov     eax, [rsp + 272]            # hlen
    imul    rbx, rax, SMP_SIZE
    add     rbx, [rip + ptr_hist]       # &history[hlen]

    lea     rcx, [rsp + 64]
    mov     rdx, rbx                    # enc at offset 0
    call    game_encode

    # Copy pi (36 bytes = 9 floats)
    xor     eax, eax
.Lcopy_pi_hist:
    cmp     eax, MAX_ACTIONS
    jge     .Lcopy_pi_done
    mov     ecx, [rsp + 112 + rax*4]
    mov     [rbx + SMP_PI + rax*4], ecx
    inc     eax
    jmp     .Lcopy_pi_hist
.Lcopy_pi_done:
    mov     al, [rsp + 64 + GS_PLAYER]
    mov     [rbx + SMP_PLAYER], al
    inc     dword ptr [rsp + 272]       # hlen++

    # Legal mask + select_action
    lea     rcx, [rsp + 64]
    lea     rdx, [rsp + 160]
    call    game_legal_mask

    lea     rax, [rip + rng_state]
    mov     [rsp + 32], rax             # arg5: rng
    lea     rcx, [rsp + 112]            # pi
    lea     rdx, [rsp + 160]            # legal
    mov     r8d, [rip + cfg_act_size]
    mov     eax, [rsp + 276]            # move_idx
    cmp     eax, [rip + cfg_temp_moves]
    setl    r9b
    movzx   r9d, r9b                    # temp_sample = (move_idx < temp_moves)
    call    select_action               # eax = action

    lea     rcx, [rsp + 64]
    mov     edx, eax
    call    game_apply_move

    inc     dword ptr [rsp + 276]       # move_idx++
    jmp     .Lsp_move_loop

.Lsp_game_end:
    # Store history items into replay_buffer with final outcome z
    movsx   r12d, byte ptr [rsp + 64 + GS_WINNER]
    xor     r13d, r13d                  # h = 0
.Lstore_hist:
    cmp     r13d, [rsp + 272]
    jge     .Lsp_next_game

    imul    rsi, r13, SMP_SIZE
    add     rsi, [rip + ptr_hist]       # src = &history[h]

    # Compute slot
    mov     eax, [rip + buf_len]
    cmp     eax, MAX_BUFFER
    jge     .Lbuf_wrap
    mov     edx, eax
    inc     eax
    mov     [rip + buf_len], eax
    jmp     .Lbuf_copy
.Lbuf_wrap:
    mov     edx, [rip + buf_pos]
    lea     eax, [edx + 1]
    cmp     eax, MAX_BUFFER
    jl      .Lbuf_pos_ok
    xor     eax, eax
.Lbuf_pos_ok:
    mov     [rip + buf_pos], eax

.Lbuf_copy:
    imul    rdi, rdx, SMP_SIZE
    add     rdi, [rip + ptr_buf]        # dst = &replay_buffer[slot]

    mov     rcx, rdi
    mov     rdx, rsi
    mov     r8d, SMP_SIZE
    call    memcpy

    # Compute z
    test    r12d, r12d
    jz      .Lz_draw
    movsx   eax, byte ptr [rsi + SMP_PLAYER]
    cmp     r12d, eax
    je      .Lz_win
    movss   xmm0, [rip + const_neg_one_f]
    jmp     .Lz_store
.Lz_win:
    movss   xmm0, [rip + const_one_f]
    jmp     .Lz_store
.Lz_draw:
    xorps   xmm0, xmm0
.Lz_store:
    movss   [rdi + SMP_Z], xmm0
    inc     qword ptr [rip + stat_total_samples]

    inc     r13d
    jmp     .Lstore_hist

.Lsp_next_game:
    inc     dword ptr [rsp + 260]
    jmp     .Lsp_game_loop

.Lsp_done:
    call    now_ms
    subsd   xmm0, [rsp + 232]
    movsd   [rip + iter_sp_ms_cur], xmm0
    addsd   xmm0, [rip + stat_sp_ms]
    movsd   [rip + stat_sp_ms], xmm0

    # === 2. Training ===
    call    now_ms
    movsd   [rsp + 232], xmm0           # t1

    mov     r12d, [rip + buf_len]
    mov     rdi, [rip + ptr_indices]
    xor     eax, eax
.Lidx_init:
    cmp     eax, r12d
    jge     .Ltrain_epochs
    mov     [rdi + rax*4], eax
    inc     eax
    jmp     .Lidx_init

.Ltrain_epochs:
    mov     dword ptr [rsp + 264], 0    # ep = 0
.Lep_loop:
    mov     eax, [rsp + 264]
    cmp     eax, [rip + cfg_epochs]
    jge     .Ltrain_done

    # Fisher-Yates shuffle
    mov     ebx, r12d
    dec     ebx                         # i = buf_len - 1
.Lshuf_loop:
    cmp     ebx, 0
    jle     .Lbatches_start
    lea     rcx, [rip + rng_state]
    lea     edx, [ebx + 1]
    call    rng_next_int                # eax = j
    mov     ecx, [rdi + rbx*4]
    mov     edx, [rdi + rax*4]
    mov     [rdi + rbx*4], edx
    mov     [rdi + rax*4], ecx
    dec     ebx
    jmp     .Lshuf_loop

.Lbatches_start:
    mov     dword ptr [rsp + 248], 0    # ep_p = 0.0f
    mov     dword ptr [rsp + 252], 0    # ep_v = 0.0f
    mov     dword ptr [rsp + 268], 0    # n_batches = 0
    mov     dword ptr [rsp + 284], 0    # start_b = 0

.Lbatch_loop:
    mov     r9d, [rsp + 284]            # start_b
    cmp     r9d, r12d
    jge     .Lep_avg

    mov     eax, r12d
    sub     eax, r9d                    # remaining
    mov     ecx, [rip + cfg_batch]
    cmp     eax, ecx
    cmovg   eax, ecx                    # cnt = min(batch, remaining)

    mov     [rsp + 32], eax             # arg5: count
    movss   xmm0, [rip + cfg_lr]
    movss   [rsp + 40], xmm0            # arg6: lr
    lea     rax, [rsp + 240]            # &pl
    mov     [rsp + 48], rax             # arg7: out_p_loss
    lea     rax, [rsp + 244]            # &vl
    mov     [rsp + 56], rax             # arg8: out_v_loss

    mov     rcx, [rip + ptr_net]
    mov     rdx, [rip + ptr_buf]
    mov     r8,  rdi                    # indices
    # r9d is start_b
    call    nn_train_batch

    movss   xmm0, [rsp + 248]
    addss   xmm0, [rsp + 240]
    movss   [rsp + 248], xmm0
    movss   xmm0, [rsp + 252]
    addss   xmm0, [rsp + 244]
    movss   [rsp + 252], xmm0
    inc     dword ptr [rsp + 268]

    mov     eax, [rip + cfg_batch]
    add     [rsp + 284], eax
    jmp     .Lbatch_loop

.Lep_avg:
    mov     eax, [rsp + 268]            # n_batches
    test    eax, eax
    jle     .Lep_next
    cvtsi2ss xmm1, eax
    movss   xmm0, [rsp + 248]
    divss   xmm0, xmm1
    movss   [rip + stat_p_loss], xmm0
    movss   xmm0, [rsp + 252]
    divss   xmm0, xmm1
    movss   [rip + stat_v_loss], xmm0

.Lep_next:
    inc     dword ptr [rsp + 264]
    jmp     .Lep_loop

.Ltrain_done:
    call    now_ms
    subsd   xmm0, [rsp + 232]
    movsd   [rip + iter_tr_ms_cur], xmm0
    addsd   xmm0, [rip + stat_tr_ms]
    movsd   [rip + stat_tr_ms], xmm0

    cmp     dword ptr [rip + cfg_trace], 0
    je      .Liter_next

    lea     rcx, [rip + fmt_t_iter]
    mov     edx, [rsp + 256]
    inc     edx
    call    printf

    lea     rcx, [rip + fmt_t_sp]
    movsd   xmm1, [rip + iter_sp_ms_cur]
    call    print_double

    lea     rcx, [rip + fmt_t_tr]
    movsd   xmm1, [rip + iter_tr_ms_cur]
    call    print_double

    lea     rcx, [rip + fmt_t_itms]
    movsd   xmm1, [rip + iter_sp_ms_cur]
    addsd   xmm1, [rip + iter_tr_ms_cur]
    call    print_double

    lea     rcx, [rip + fmt_t_sims]
    mov     rdx, [rip + iter_sims_cur]
    call    printf

    movsd   xmm2, [rip + iter_sp_ms_cur]
    xorpd   xmm1, xmm1
    ucomisd xmm2, [rip + const_zero_d]
    jbe     .Ltrace_sps_print
    mov     rax, [rip + iter_sims_cur]
    cvtsi2sd xmm1, rax
    mulsd   xmm1, [rip + const_1000_d]
    divsd   xmm1, xmm2
.Ltrace_sps_print:
    lea     rcx, [rip + fmt_t_sps]
    call    print_double

    lea     rcx, [rip + fmt_t_buf]
    mov     edx, [rip + buf_len]
    call    printf

    lea     rcx, [rip + fmt_t_pl]
    cvtss2sd xmm1, [rip + stat_p_loss]
    call    print_double

    lea     rcx, [rip + fmt_t_vl]
    cvtss2sd xmm1, [rip + stat_v_loss]
    call    print_double

.Liter_next:
    inc     dword ptr [rsp + 256]
    jmp     .Liter_loop

    # === 3. Evaluation Arena vs Random Opponent ===
.Leval_start:
    call    now_ms
    movsd   [rsp + 232], xmm0           # t2

    mov     dword ptr [rsp + 260], 0    # g = 0
.Leval_game_loop:
    mov     eax, [rsp + 260]
    cmp     eax, [rip + cfg_eval_games]
    jge     .Leval_done

    test    eax, 1
    jz      .Laz_p1
    mov     dword ptr [rsp + 280], -1   # az_player = -1
    jmp     .Leval_reset
.Laz_p1:
    mov     dword ptr [rsp + 280], 1    # az_player = +1

.Leval_reset:
    lea     rcx, [rsp + 64]
    mov     edx, [rip + cfg_game_id]
    call    game_reset

.Leval_move_loop:
    cmp     byte ptr [rsp + 64 + GS_TERMINAL], 0
    jne     .Leval_game_end

    lea     rcx, [rsp + 64]
    lea     rdx, [rsp + 160]
    call    game_legal_mask

    movsx   eax, byte ptr [rsp + 64 + GS_PLAYER]
    cmp     eax, [rsp + 280]            # state.player == az_player
    jne     .Leval_random_move

    # AlphaZero greedy move
    mov     eax, [rip + cfg_eval_sims]
    mov     [rsp + 32], eax
    movss   xmm0, [rip + cfg_cpuct]
    movss   [rsp + 40], xmm0
    mov     dword ptr [rsp + 48], 0     # add_noise = 0
    lea     rax, [rsp + 112]
    mov     [rsp + 56], rax

    mov     rcx, [rip + ptr_nodes]
    lea     rdx, [rsp + 64]
    mov     r8,  [rip + ptr_net]
    lea     r9,  [rip + rng_state]
    call    mcts_search

    movsxd  rax, dword ptr [rip + cfg_eval_sims]
    add     [rip + stat_eval_sims], rax

    lea     rax, [rip + rng_state]
    mov     [rsp + 32], rax
    lea     rcx, [rsp + 112]
    lea     rdx, [rsp + 160]
    mov     r8d, [rip + cfg_act_size]
    xor     r9d, r9d                    # greedy
    call    select_action
    jmp     .Leval_apply

.Leval_random_move:
    xor     ecx, ecx                    # nl = 0
    xor     eax, eax                    # a = 0
    mov     r8d, [rip + cfg_act_size]
.Leval_collect:
    cmp     eax, r8d
    jge     .Leval_pick
    cmp     byte ptr [rsp + 160 + rax], 0
    je      .Leval_col_next
    mov     [rsp + 176 + rcx*4], eax
    inc     ecx
.Leval_col_next:
    inc     eax
    jmp     .Leval_collect
.Leval_pick:
    mov     edx, ecx                    # nl
    lea     rcx, [rip + rng_state]
    call    rng_next_int
    mov     eax, [rsp + 176 + rax*4]

.Leval_apply:
    lea     rcx, [rsp + 64]
    mov     edx, eax
    call    game_apply_move
    jmp     .Leval_move_loop

.Leval_game_end:
    movsx   eax, byte ptr [rsp + 64 + GS_WINNER]
    cmp     eax, [rsp + 280]
    je      .Leval_win
    test    eax, eax
    jz      .Leval_draw
    inc     dword ptr [rip + stat_losses]
    jmp     .Leval_next_game
.Leval_win:
    inc     dword ptr [rip + stat_wins]
    jmp     .Leval_next_game
.Leval_draw:
    inc     dword ptr [rip + stat_draws]

.Leval_next_game:
    inc     dword ptr [rsp + 260]
    jmp     .Leval_game_loop

.Leval_done:
    call    now_ms
    movaps  xmm1, xmm0
    subsd   xmm1, [rsp + 232]
    movsd   [rip + stat_ev_ms], xmm1
    subsd   xmm0, [rsp + 224]
    movsd   [rip + stat_tot_ms], xmm0

    # Compute sims_per_sec -> [rsp+224] and score_pct -> [rsp+232]
    movsd   xmm1, [rip + stat_sp_ms]
    ucomisd xmm1, [rip + const_zero_d]
    jbe     .Lsps_zero
    mov     rax, [rip + stat_total_sims]
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rip + const_1000_d]
    divsd   xmm0, xmm1
    movsd   [rsp + 224], xmm0
    jmp     .Lpct_calc
.Lsps_zero:
    xorpd   xmm0, xmm0
    movsd   [rsp + 224], xmm0

.Lpct_calc:
    mov     eax, [rip + cfg_eval_games]
    test    eax, eax
    jle     .Lpct_zero
    cvtsi2sd xmm0, dword ptr [rip + stat_wins]
    cvtsi2sd xmm1, dword ptr [rip + stat_draws]
    mulsd   xmm1, [rip + const_half_d]
    addsd   xmm0, xmm1
    cvtsi2sd xmm2, eax
    divsd   xmm0, xmm2
    mulsd   xmm0, [rip + const_100_d]
    movsd   [rsp + 232], xmm0
    jmp     .Lprint_res
.Lpct_zero:
    xorpd   xmm0, xmm0
    movsd   [rsp + 232], xmm0

    # --- Print Results ---
.Lprint_res:
    lea     rbx, [rip + str_ttt]
    cmp     dword ptr [rip + cfg_game_id], 0
    je      .Lchk_json_fmt
    lea     rbx, [rip + str_c4]

.Lchk_json_fmt:
    cmp     dword ptr [rip + cfg_json], 0
    je      .Lprint_human

    # JSON output
    lea     rcx, [rip + fmt_j_head]
    mov     rdx, rbx
    call    printf
    lea     rcx, [rip + fmt_j_iters]
    mov     edx, [rip + cfg_iters]
    call    printf
    lea     rcx, [rip + fmt_j_games]
    mov     edx, [rip + cfg_games]
    call    printf
    lea     rcx, [rip + fmt_j_sims]
    mov     edx, [rip + cfg_sims]
    call    printf
    lea     rcx, [rip + fmt_j_epochs]
    mov     edx, [rip + cfg_epochs]
    call    printf
    lea     rcx, [rip + fmt_j_batch]
    mov     edx, [rip + cfg_batch]
    call    printf
    lea     rcx, [rip + fmt_j_egames]
    mov     edx, [rip + cfg_eval_games]
    call    printf
    lea     rcx, [rip + fmt_j_esims]
    mov     edx, [rip + cfg_eval_sims]
    call    printf

    lea     rcx, [rip + fmt_j_sp]
    movsd   xmm1, [rip + stat_sp_ms]
    call    print_double
    lea     rcx, [rip + fmt_j_tr]
    movsd   xmm1, [rip + stat_tr_ms]
    call    print_double
    lea     rcx, [rip + fmt_j_ev]
    movsd   xmm1, [rip + stat_ev_ms]
    call    print_double
    lea     rcx, [rip + fmt_j_tot]
    movsd   xmm1, [rip + stat_tot_ms]
    call    print_double

    lea     rcx, [rip + fmt_j_tsims]
    mov     rdx, [rip + stat_total_sims]
    call    printf
    lea     rcx, [rip + fmt_j_esimst]
    mov     rdx, [rip + stat_eval_sims]
    call    printf
    lea     rcx, [rip + fmt_j_tsamp]
    mov     rdx, [rip + stat_total_samples]
    call    printf

    lea     rcx, [rip + fmt_j_sps]
    movsd   xmm1, [rsp + 224]
    call    print_double
    lea     rcx, [rip + fmt_j_pl]
    cvtss2sd xmm1, [rip + stat_p_loss]
    call    print_double
    lea     rcx, [rip + fmt_j_vl]
    cvtss2sd xmm1, [rip + stat_v_loss]
    call    print_double

    lea     rcx, [rip + fmt_j_w]
    mov     edx, [rip + stat_wins]
    call    printf
    lea     rcx, [rip + fmt_j_d]
    mov     edx, [rip + stat_draws]
    call    printf
    lea     rcx, [rip + fmt_j_l]
    mov     edx, [rip + stat_losses]
    call    printf
    lea     rcx, [rip + fmt_j_pct]
    movsd   xmm1, [rsp + 232]
    call    print_double
    jmp     .Lcleanup

.Lprint_human:
    lea     rcx, [rip + fmt_h_head]
    mov     rdx, rbx
    call    printf
    lea     rcx, [rip + fmt_h_tot]
    movsd   xmm1, [rip + stat_tot_ms]
    call    print_double
    lea     rcx, [rip + fmt_h_sp]
    movsd   xmm1, [rip + stat_sp_ms]
    call    print_double
    lea     rcx, [rip + fmt_h_tr]
    movsd   xmm1, [rip + stat_tr_ms]
    call    print_double
    lea     rcx, [rip + fmt_h_ev]
    movsd   xmm1, [rip + stat_ev_ms]
    call    print_double
    lea     rcx, [rip + fmt_h_sps]
    movsd   xmm1, [rsp + 224]
    call    print_double
    lea     rcx, [rip + fmt_h_pl]
    cvtss2sd xmm1, [rip + stat_p_loss]
    call    print_double
    lea     rcx, [rip + fmt_h_vl]
    cvtss2sd xmm1, [rip + stat_v_loss]
    call    print_double
    lea     rcx, [rip + fmt_h_wdl]
    mov     edx, [rip + stat_wins]
    call    printf
    lea     rcx, [rip + fmt_h_d]
    mov     edx, [rip + stat_draws]
    call    printf
    lea     rcx, [rip + fmt_h_l]
    mov     edx, [rip + stat_losses]
    call    printf
    lea     rcx, [rip + fmt_h_pct]
    movsd   xmm1, [rsp + 232]
    call    print_double

.Lcleanup:
    mov     rcx, [rip + ptr_nodes]
    call    free
    mov     rcx, [rip + ptr_hist]
    call    free
    mov     rcx, [rip + ptr_indices]
    call    free
    mov     rcx, [rip + ptr_buf]
    call    free
    mov     rcx, [rip + ptr_net]
    call    free

    xor     eax, eax
    add     rsp, 360
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rdi
    pop     rsi
    pop     rbx
    pop     rbp
    ret
