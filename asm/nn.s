# AlphaZeroBasic - Pure x86-64 Assembly + SSE2 SIMD Dual-Head Neural Network
# Windows x64 ABI, GAS Intel syntax
#
# Kernels:
#   - dot_f32_sse2:    8-wide unrolled SSE2 4-float SIMD dot product
#   - axpy_f32_sse2:   8-wide unrolled SSE2 dst[i] += alpha * src[i]
#   - sgd_update_sse2: 4-wide SSE2 SGD + Momentum (0.9) + L2 weight decay
#   - nn_init:         He/Xavier initialization (identical to Python/C++/Rust)
#   - nn_forward_infer: Forward pass + masked softmax + tanh value head
#   - nn_train_batch:  Full mini-batch forward + backprop + SGD momentum update

.intel_syntax noprefix
.include "defs.inc"

.section .rodata
.align 16
nn_zero:        .float 0.0, 0.0, 0.0, 0.0
nn_one:         .float 1.0, 1.0, 1.0, 1.0
nn_two:         .float 2.0, 2.0, 2.0, 2.0
nn_neg_inf:     .float -1.0e30
nn_eps7:        .float 1.0e-7
.align 16
nn_mom_vec:     .float 0.9, 0.9, 0.9, 0.9
nn_wd_val:      .float 1.0e-4

.section .text
.globl dot_f32_sse2
.globl axpy_f32_sse2
.globl nn_init
.globl nn_forward_infer
.globl nn_train_batch

# =============================================================================
# float dot_f32_sse2(const float* a [rcx], const float* b [rdx], int32_t n [r8d]) -> xmm0
# n must be a multiple of 4 (28, 64, 84)
# =============================================================================
dot_f32_sse2:
    xorps   xmm0, xmm0
    xorps   xmm1, xmm1
    xor     eax, eax
    mov     r9d, r8d
    and     r9d, -8
.Ldot8:
    cmp     eax, r9d
    jge     .Ldot4
    movups  xmm2, [rcx + rax*4]
    mulps   xmm2, [rdx + rax*4]
    addps   xmm0, xmm2
    movups  xmm3, [rcx + rax*4 + 16]
    mulps   xmm3, [rdx + rax*4 + 16]
    addps   xmm1, xmm3
    add     eax, 8
    jmp     .Ldot8
.Ldot4:
    cmp     eax, r8d
    jge     .Ldot_hsum
    movups  xmm2, [rcx + rax*4]
    mulps   xmm2, [rdx + rax*4]
    addps   xmm0, xmm2
.Ldot_hsum:
    addps   xmm0, xmm1
    movhlps xmm1, xmm0
    addps   xmm0, xmm1
    movaps  xmm1, xmm0
    shufps  xmm1, xmm1, 1
    addss   xmm0, xmm1
    ret

# =============================================================================
# void axpy_f32_sse2(float* dst [rcx], const float* src [rdx], float alpha [xmm2], int32_t n [r9d])
# dst[i] += alpha * src[i] for i=0..n-1 (n multiple of 4)
# =============================================================================
axpy_f32_sse2:
    shufps  xmm2, xmm2, 0               # broadcast alpha across 4 lanes
    xor     eax, eax
    mov     r10d, r9d
    and     r10d, -8
.Laxpy8:
    cmp     eax, r10d
    jge     .Laxpy4
    movups  xmm0, [rdx + rax*4]
    mulps   xmm0, xmm2
    movups  xmm1, [rcx + rax*4]
    addps   xmm1, xmm0
    movups  [rcx + rax*4], xmm1

    movups  xmm0, [rdx + rax*4 + 16]
    mulps   xmm0, xmm2
    movups  xmm1, [rcx + rax*4 + 16]
    addps   xmm1, xmm0
    movups  [rcx + rax*4 + 16], xmm1

    add     eax, 8
    jmp     .Laxpy8
.Laxpy4:
    cmp     eax, r9d
    jge     .Laxpy_done
    movups  xmm0, [rdx + rax*4]
    mulps   xmm0, xmm2
    movups  xmm1, [rcx + rax*4]
    addps   xmm1, xmm0
    movups  [rcx + rax*4], xmm1
.Laxpy_done:
    ret

# =============================================================================
# Internal helper: sgd_update_sse2
#   rcx = W, rdx = V, r8 = G, r9d = n (multiple of 4), xmm0 = lr, xmm1 = wd
# =============================================================================
sgd_update_sse2:
    shufps  xmm0, xmm0, 0               # lr_vec
    shufps  xmm1, xmm1, 0               # wd_vec
    movaps  xmm2, [rip + nn_mom_vec]    # mom_vec = 0.9
    xor     eax, eax
.Lsgd_loop:
    cmp     eax, r9d
    jge     .Lsgd_done
    movups  xmm3, [rcx + rax*4]         # w
    movups  xmm4, [rdx + rax*4]         # v
    movups  xmm5, [r8 + rax*4]          # g
    mulps   xmm4, xmm2                  # mom * v
    addps   xmm4, xmm5                  # mom * v + g
    movaps  xmm5, xmm3                  # w
    mulps   xmm5, xmm1                  # wd * w
    addps   xmm4, xmm5                  # vel = mom * v + g + wd * w
    movups  [rdx + rax*4], xmm4         # V = vel
    mulps   xmm4, xmm0                  # lr * vel
    subps   xmm3, xmm4                  # w - lr * vel
    movups  [rcx + rax*4], xmm3         # W = w - lr * vel
    add     eax, 4
    jmp     .Lsgd_loop
.Lsgd_done:
    ret

# =============================================================================
# void nn_init(DualHeadNet* net [rcx], int32_t in_dim [edx], int32_t act_size [r8d], uint64_t* rng [r9])
# =============================================================================
nn_init:
    push    rbx
    push    rsi
    push    rdi
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 64                     # 7 pushes (odd) -> aligned; 64 = 32 shadow + 32 locals

    mov     rbx, rcx                    # net
    mov     r12d, edx                   # in_dim
    mov     r13d, r8d                   # act_size
    mov     r14, r9                     # rng

    # Zero entire struct (NN_SIZE bytes)
    mov     rcx, rbx
    xor     edx, edx
    mov     r8d, NN_SIZE
    call    memset

    mov     [rbx + NN_IN_DIM], r12d
    lea     eax, [r12d + 3]
    and     eax, -4
    mov     [rbx + NN_IN_PAD], eax      # in_pad
    mov     r15d, eax                   # r15d = in_pad
    mov     [rbx + NN_ACT_SIZE], r13d

    # Compute scale s1 = sqrt(2.0f / in_dim)
    cvtsi2ss xmm0, r12d
    movss   xmm1, [rip + nn_two]
    divss   xmm1, xmm0
    sqrtss  xmm1, xmm1
    movss   [rsp + 32], xmm1            # s1

    # s2 = sqrt(2.0f / 64.0f)
    mov     eax, HIDDEN_DIM
    cvtsi2ss xmm0, eax
    movss   xmm1, [rip + nn_two]
    divss   xmm1, xmm0
    sqrtss  xmm1, xmm1
    movss   [rsp + 36], xmm1            # s2

    # sp = sv = sqrt(1.0f / 64.0f) = 0.125f
    movss   xmm1, [rip + nn_one]
    divss   xmm1, xmm0
    sqrtss  xmm1, xmm1
    movss   [rsp + 40], xmm1            # sp/sv

    # Init W1[64][in_pad] (active cols 0..in_dim-1)
    xor     esi, esi                    # j = 0
.Linit_w1_j:
    cmp     esi, HIDDEN_DIM
    jge     .Linit_w2
    xor     edi, edi                    # i = 0
.Linit_w1_i:
    cmp     edi, r12d
    jge     .Linit_w1_j_next
    mov     rcx, r14
    call    rng_next_normal
    mulss   xmm0, [rsp + 32]            # * s1
    mov     eax, esi
    imul    eax, r15d
    add     eax, edi
    movss   [rbx + NN_W1 + rax*4], xmm0
    inc     edi
    jmp     .Linit_w1_i
.Linit_w1_j_next:
    inc     esi
    jmp     .Linit_w1_j

    # Init W2[64][64]
.Linit_w2:
    xor     esi, esi
.Linit_w2_loop:
    cmp     esi, HIDDEN_DIM * HIDDEN_DIM
    jge     .Linit_wp
    mov     rcx, r14
    call    rng_next_normal
    mulss   xmm0, [rsp + 36]            # * s2
    movss   [rbx + NN_W2 + rsi*4], xmm0
    inc     esi
    jmp     .Linit_w2_loop

    # Init Wp[act_size][64]
.Linit_wp:
    mov     eax, r13d
    shl     eax, 6                      # act_size * 64
    mov     [rsp + 44], eax
    xor     esi, esi
.Linit_wp_loop:
    cmp     esi, [rsp + 44]
    jge     .Linit_wv
    mov     rcx, r14
    call    rng_next_normal
    mulss   xmm0, [rsp + 40]            # * sp
    movss   [rbx + NN_WP + rsi*4], xmm0
    inc     esi
    jmp     .Linit_wp_loop

    # Init Wv[64]
.Linit_wv:
    xor     esi, esi
.Linit_wv_loop:
    cmp     esi, HIDDEN_DIM
    jge     .Linit_done
    mov     rcx, r14
    call    rng_next_normal
    mulss   xmm0, [rsp + 40]            # * sv
    movss   [rbx + NN_WV + rsi*4], xmm0
    inc     esi
    jmp     .Linit_wv_loop

.Linit_done:
    add     rsp, 64
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rdi
    pop     rsi
    pop     rbx
    ret

# =============================================================================
# float nn_forward_infer(const DualHeadNet* net [rcx], const float* x [rdx],
#                        const uint8_t* legal [r8], float* priors [r9]) -> xmm0 (value)
# =============================================================================
nn_forward_infer:
    push    rbx
    push    rsi
    push    rdi
    push    r12
    push    r13
    push    r14
    push    r15
    # Stack frame: 7 pushes (odd -> 16B aligned).
    # Need: 32 shadow + h1[64](256) + h2[64](256) + logits[12](48) + scalars(32) = 624 (multiple of 16!)
    sub     rsp, 624
    # Locals layout:
    #   [rsp + 32]  : h1[64]     (256 bytes -> 32..287)
    #   [rsp + 288] : h2[64]     (256 bytes -> 288..543)
    #   [rsp + 544] : logits[12] (48 bytes  -> 544..591)
    #   [rsp + 592] : max_l (4)
    #   [rsp + 596] : sum_e (4)
    #   [rsp + 600] : val (4)

    mov     rbx, rcx                    # net
    mov     r12, rdx                    # x
    mov     r13, r8                     # legal
    mov     r14, r9                     # priors
    mov     r15d, [rbx + NN_IN_PAD]     # in_pad

    # --- Layer 1: h1[j] = ReLU(dot(W1[j], x) + b1[j]) ---
    xor     esi, esi                    # j = 0
    lea     rdi, [rbx + NN_W1]          # row ptr
    mov     eax, r15d
    shl     eax, 2                      # row_bytes = in_pad * 4
    mov     [rsp + 604], eax
.Lfwd_l1:
    cmp     esi, HIDDEN_DIM
    jge     .Lfwd_l2
    mov     rcx, rdi
    mov     rdx, r12
    mov     r8d, r15d
    call    dot_f32_sse2
    addss   xmm0, [rbx + NN_B1 + rsi*4]
    maxss   xmm0, [rip + nn_zero]
    movss   [rsp + 32 + rsi*4], xmm0
    mov     eax, [rsp + 604]
    add     rdi, rax
    inc     esi
    jmp     .Lfwd_l1

    # --- Layer 2: h2[j] = ReLU(dot(W2[j], h1) + b2[j]) ---
.Lfwd_l2:
    xor     esi, esi
    lea     rdi, [rbx + NN_W2]
.Lfwd_l2_loop:
    cmp     esi, HIDDEN_DIM
    jge     .Lfwd_pol
    mov     rcx, rdi
    lea     rdx, [rsp + 32]             # h1
    mov     r8d, HIDDEN_DIM
    call    dot_f32_sse2
    addss   xmm0, [rbx + NN_B2 + rsi*4]
    maxss   xmm0, [rip + nn_zero]
    movss   [rsp + 288 + rsi*4], xmm0
    add     rdi, HIDDEN_DIM * 4
    inc     esi
    jmp     .Lfwd_l2_loop

    # --- Policy Head: masked logits + max_l ---
.Lfwd_pol:
    mov     r15d, [rbx + NN_ACT_SIZE]   # action_size
    movss   xmm0, [rip + nn_neg_inf]
    movss   [rsp + 592], xmm0           # max_l = -1e30
    xor     esi, esi
    lea     rdi, [rbx + NN_WP]
.Lfwd_pol_loop:
    cmp     esi, r15d
    jge     .Lfwd_softmax
    cmp     byte ptr [r13 + rsi], 0
    je      .Lfwd_pol_illegal
    mov     rcx, rdi
    lea     rdx, [rsp + 288]            # h2
    mov     r8d, HIDDEN_DIM
    call    dot_f32_sse2
    addss   xmm0, [rbx + NN_BP + rsi*4]
    movss   [rsp + 544 + rsi*4], xmm0
    movss   xmm1, [rsp + 592]
    ucomiss xmm0, xmm1
    jbe     .Lfwd_pol_next
    movss   [rsp + 592], xmm0
    jmp     .Lfwd_pol_next
.Lfwd_pol_illegal:
    movss   xmm0, [rip + nn_neg_inf]
    movss   [rsp + 544 + rsi*4], xmm0
.Lfwd_pol_next:
    add     rdi, HIDDEN_DIM * 4
    inc     esi
    jmp     .Lfwd_pol_loop

    # --- Masked Softmax ---
.Lfwd_softmax:
    mov     dword ptr [rsp + 596], 0    # sum_e = 0.0f
    xor     esi, esi
.Lfwd_exp_loop:
    cmp     esi, r15d
    jge     .Lfwd_norm
    cmp     byte ptr [r13 + rsi], 0
    je      .Lfwd_exp_zero
    movss   xmm0, [rsp + 544 + rsi*4]
    subss   xmm0, [rsp + 592]           # logits[k] - max_l
    call    expf
    movss   [r14 + rsi*4], xmm0
    addss   xmm0, [rsp + 596]
    movss   [rsp + 596], xmm0
    jmp     .Lfwd_exp_next
.Lfwd_exp_zero:
    mov     dword ptr [r14 + rsi*4], 0
.Lfwd_exp_next:
    inc     esi
    jmp     .Lfwd_exp_loop

.Lfwd_norm:
    movss   xmm1, [rsp + 596]           # sum_e
    ucomiss xmm1, [rip + nn_zero]
    jbe     .Lfwd_val
    movss   xmm0, [rip + nn_one]
    divss   xmm0, xmm1                  # inv = 1 / sum_e
    xor     esi, esi
.Lfwd_norm_loop:
    cmp     esi, r15d
    jge     .Lfwd_val
    movss   xmm1, [r14 + rsi*4]
    mulss   xmm1, xmm0
    movss   [r14 + rsi*4], xmm1
    inc     esi
    jmp     .Lfwd_norm_loop

    # --- Value Head: tanh(dot(Wv, h2) + bv) ---
.Lfwd_val:
    lea     rcx, [rbx + NN_WV]
    lea     rdx, [rsp + 288]            # h2
    mov     r8d, HIDDEN_DIM
    call    dot_f32_sse2
    addss   xmm0, [rbx + NN_BV]
    call    tanhf

    add     rsp, 624
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rdi
    pop     rsi
    pop     rbx
    ret

# =============================================================================
# void nn_train_batch(DualHeadNet* net [rcx], const Sample* buffer [rdx],
#                     const int32_t* indices [r8], int32_t start [r9d],
#                     int32_t count [rsp+40], float lr [rsp+48],
#                     float* out_p_loss [rsp+56], float* out_v_loss [rsp+64])
# =============================================================================
nn_train_batch:
    push    rbp
    mov     rbp, rsp
    push    rbx
    push    rsi
    push    rdi
    push    r12
    push    r13
    push    r14
    push    r15
    # 8 pushes (even -> rsp % 16 == 8). Need sub rsp = 16*k + 8.
    # Let's reserve 1272 bytes (16 * 79 + 8 = 1272 -> rsp is 16-byte aligned!)
    # Locals:
    #   [rsp + 32]   : h1[64]        (256B -> 32..287)
    #   [rsp + 288]  : h2[64]        (256B -> 288..543)
    #   [rsp + 544]  : dh2[64]       (256B -> 544..799)
    #   [rsp + 800]  : dh1[64]       (256B -> 800..1055)
    #   [rsp + 1056] : logits[12]    (48B  -> 1056..1103)
    #   [rsp + 1104] : probs[12]     (48B  -> 1104..1151)
    #   [rsp + 1152] : d_logits[12]  (48B  -> 1152..1199)
    #   [rsp + 1200] : buffer ptr    (8B)
    #   [rsp + 1208] : indices ptr   (8B)
    #   [rsp + 1216] : start (4), count (4)
    #   [rsp + 1224] : inv_B (4), p_loss_sum (4), v_loss_sum (4), max_l (4)
    #   [rsp + 1240] : sum_e (4), d_vraw (4), b_idx (4), row_bytes_w1 (4)
    #   [rsp + 1256] : smp ptr (8B)
    sub     rsp, 1272

    mov     rbx, rcx                    # net
    mov     [rsp + 1200], rdx           # buffer
    mov     [rsp + 1208], r8            # indices
    mov     [rsp + 1216], r9d           # start
    mov     eax, [rbp + 48]             # arg5: count (rbp+0=old_rbp, +8=ret, +16..47=shadow, +48=arg5)
    mov     [rsp + 1220], eax           # count

    # inv_B = 1.0f / count
    cvtsi2ss xmm0, eax
    movss   xmm1, [rip + nn_one]
    divss   xmm1, xmm0
    movss   [rsp + 1224], xmm1          # inv_B
    mov     dword ptr [rsp + 1228], 0   # p_loss_sum = 0
    mov     dword ptr [rsp + 1232], 0   # v_loss_sum = 0

    # Zero all gradients in one memset (NN_GRAD_BYTES starting at NN_GW1)
    lea     rcx, [rbx + NN_GW1]
    xor     edx, edx
    mov     r8d, NN_GRAD_BYTES
    call    memset

    mov     eax, [rbx + NN_IN_PAD]
    shl     eax, 2
    mov     [rsp + 1252], eax           # row_bytes_w1 = in_pad * 4

    mov     dword ptr [rsp + 1248], 0   # b = 0

.Ltr_sample_loop:
    mov     eax, [rsp + 1248]
    cmp     eax, [rsp + 1220]           # b < count
    jge     .Ltr_sgd

    # smp = &buffer[indices[start + b]]
    add     eax, [rsp + 1216]           # start + b
    mov     rcx, [rsp + 1208]           # indices
    movsxd  rax, dword ptr [rcx + rax*4]
    imul    rax, rax, SMP_SIZE
    add     rax, [rsp + 1200]           # smp ptr
    mov     [rsp + 1256], rax
    mov     r12, rax                    # r12 = smp (smp->x is at offset 0!)

    # --- Forward L1 ---
    mov     r15d, [rbx + NN_IN_PAD]
    xor     esi, esi
    lea     rdi, [rbx + NN_W1]
.Ltr_f1:
    cmp     esi, HIDDEN_DIM
    jge     .Ltr_f2
    mov     rcx, rdi
    mov     rdx, r12                    # smp->x
    mov     r8d, r15d
    call    dot_f32_sse2
    addss   xmm0, [rbx + NN_B1 + rsi*4]
    maxss   xmm0, [rip + nn_zero]
    movss   [rsp + 32 + rsi*4], xmm0
    mov     eax, [rsp + 1252]
    add     rdi, rax
    inc     esi
    jmp     .Ltr_f1

    # --- Forward L2 ---
.Ltr_f2:
    xor     esi, esi
    lea     rdi, [rbx + NN_W2]
.Ltr_f2_loop:
    cmp     esi, HIDDEN_DIM
    jge     .Ltr_fpol
    mov     rcx, rdi
    lea     rdx, [rsp + 32]             # h1
    mov     r8d, HIDDEN_DIM
    call    dot_f32_sse2
    addss   xmm0, [rbx + NN_B2 + rsi*4]
    maxss   xmm0, [rip + nn_zero]
    movss   [rsp + 288 + rsi*4], xmm0
    add     rdi, HIDDEN_DIM * 4
    inc     esi
    jmp     .Ltr_f2_loop

    # --- Forward Policy ---
.Ltr_fpol:
    mov     r14d, [rbx + NN_ACT_SIZE]
    movss   xmm0, [rip + nn_neg_inf]
    movss   [rsp + 1236], xmm0          # max_l
    xor     esi, esi
    lea     rdi, [rbx + NN_WP]
.Ltr_fpol_loop:
    cmp     esi, r14d
    jge     .Ltr_softmax
    mov     rcx, rdi
    lea     rdx, [rsp + 288]            # h2
    mov     r8d, HIDDEN_DIM
    call    dot_f32_sse2
    addss   xmm0, [rbx + NN_BP + rsi*4]
    movss   [rsp + 1056 + rsi*4], xmm0
    movss   xmm1, [rsp + 1236]
    ucomiss xmm0, xmm1
    jbe     .Ltr_fpol_next
    movss   [rsp + 1236], xmm0
.Ltr_fpol_next:
    add     rdi, HIDDEN_DIM * 4
    inc     esi
    jmp     .Ltr_fpol_loop

    # --- Full Softmax + Policy Loss + d_logits ---
.Ltr_softmax:
    mov     dword ptr [rsp + 1240], 0   # sum_e = 0
    xor     esi, esi
.Ltr_exp_loop:
    cmp     esi, r14d
    jge     .Ltr_prob_loop_init
    movss   xmm0, [rsp + 1056 + rsi*4]
    subss   xmm0, [rsp + 1236]
    call    expf
    movss   [rsp + 1104 + rsi*4], xmm0
    addss   xmm0, [rsp + 1240]
    movss   [rsp + 1240], xmm0
    inc     esi
    jmp     .Ltr_exp_loop

.Ltr_prob_loop_init:
    movss   xmm0, [rip + nn_one]
    divss   xmm0, [rsp + 1240]
    movss   [rsp + 1240], xmm0          # inv_e
    xor     esi, esi
.Ltr_prob_loop:
    cmp     esi, r14d
    jge     .Ltr_fval
    movss   xmm0, [rsp + 1104 + rsi*4]
    mulss   xmm0, [rsp + 1240]
    movss   [rsp + 1104 + rsi*4], xmm0  # probs[k]

    movss   xmm1, [r12 + SMP_PI + rsi*4] # pi[k]
    ucomiss xmm1, [rip + nn_zero]
    jbe     .Ltr_dlogit
    addss   xmm0, [rip + nn_eps7]
    call    logf
    mulss   xmm0, [r12 + SMP_PI + rsi*4]
    movss   xmm1, [rsp + 1228]          # p_loss_sum
    subss   xmm1, xmm0
    movss   [rsp + 1228], xmm1

.Ltr_dlogit:
    movss   xmm0, [rsp + 1104 + rsi*4]
    subss   xmm0, [r12 + SMP_PI + rsi*4]
    mulss   xmm0, [rsp + 1224]          # * inv_B
    movss   [rsp + 1152 + rsi*4], xmm0  # d_logits[k]
    inc     esi
    jmp     .Ltr_prob_loop

    # --- Forward Value + Value Loss + d_vraw ---
.Ltr_fval:
    lea     rcx, [rbx + NN_WV]
    lea     rdx, [rsp + 288]            # h2
    mov     r8d, HIDDEN_DIM
    call    dot_f32_sse2
    addss   xmm0, [rbx + NN_BV]
    call    tanhf                       # xmm0 = v
    movaps  xmm1, xmm0
    subss   xmm1, [r12 + SMP_Z]         # diff = v - z
    movaps  xmm2, xmm1
    mulss   xmm2, xmm2                  # diff^2
    addss   xmm2, [rsp + 1232]
    movss   [rsp + 1232], xmm2          # v_loss_sum += diff^2

    mulss   xmm0, xmm0                  # v^2
    movss   xmm2, [rip + nn_one]
    subss   xmm2, xmm0                  # 1 - v^2
    mulss   xmm1, [rip + nn_two]        # 2 * diff
    mulss   xmm1, xmm2                  # 2 * diff * (1 - v^2)
    mulss   xmm1, [rsp + 1224]          # * inv_B
    movss   [rsp + 1244], xmm1          # d_vraw

    # --- Backward Value Head ---
    movss   xmm0, [rbx + NN_GBV]
    addss   xmm0, xmm1
    movss   [rbx + NN_GBV], xmm0

    # gWv += d_vraw * h2
    lea     rcx, [rbx + NN_GWV]
    lea     rdx, [rsp + 288]            # h2
    movss   xmm2, [rsp + 1244]
    mov     r9d, HIDDEN_DIM
    call    axpy_f32_sse2

    # dh2 = d_vraw * Wv (SSE2 4-wide)
    movss   xmm2, [rsp + 1244]
    shufps  xmm2, xmm2, 0
    xor     eax, eax
.Ltr_dh2_init:
    cmp     eax, HIDDEN_DIM
    jge     .Ltr_bpol
    movups  xmm0, [rbx + NN_WV + rax*4]
    mulps   xmm0, xmm2
    movups  [rsp + 544 + rax*4], xmm0
    add     eax, 4
    jmp     .Ltr_dh2_init

    # --- Backward Policy Head ---
.Ltr_bpol:
    xor     esi, esi
.Ltr_bpol_loop:
    cmp     esi, r14d
    jge     .Ltr_bl2
    movss   xmm2, [rsp + 1152 + rsi*4]  # dl = d_logits[k]
    movss   xmm0, [rbx + NN_GBP + rsi*4]
    addss   xmm0, xmm2
    movss   [rbx + NN_GBP + rsi*4], xmm0

    mov     eax, esi
    shl     eax, 8                      # k * 64 * 4 = k * 256
    lea     rcx, [rbx + NN_GWP + rax]
    lea     rdx, [rsp + 288]            # h2
    mov     r9d, HIDDEN_DIM
    call    axpy_f32_sse2               # gWp[k] += dl * h2

    mov     eax, esi
    shl     eax, 8
    lea     rcx, [rsp + 544]            # dh2
    lea     rdx, [rbx + NN_WP + rax]
    movss   xmm2, [rsp + 1152 + rsi*4]
    mov     r9d, HIDDEN_DIM
    call    axpy_f32_sse2               # dh2 += dl * Wp[k]

    inc     esi
    jmp     .Ltr_bpol_loop

    # --- Backward Layer 2 ---
.Ltr_bl2:
    # Zero dh1[64] (16 x 16B)
    pxor    xmm0, xmm0
    xor     eax, eax
.Ltr_zero_dh1:
    cmp     eax, 256
    jge     .Ltr_bl2_start
    movups  [rsp + 800 + rax], xmm0
    add     eax, 16
    jmp     .Ltr_zero_dh1

.Ltr_bl2_start:
    xor     esi, esi
.Ltr_bl2_loop:
    cmp     esi, HIDDEN_DIM
    jge     .Ltr_bl1
    movss   xmm0, [rsp + 288 + rsi*4]   # h2[j]
    ucomiss xmm0, [rip + nn_zero]
    jbe     .Ltr_bl2_next

    movss   xmm2, [rsp + 544 + rsi*4]   # dj = dh2[j]
    movss   xmm0, [rbx + NN_GB2 + rsi*4]
    addss   xmm0, xmm2
    movss   [rbx + NN_GB2 + rsi*4], xmm0

    mov     eax, esi
    shl     eax, 8                      # j * 256
    lea     rcx, [rbx + NN_GW2 + rax]
    lea     rdx, [rsp + 32]             # h1
    mov     r9d, HIDDEN_DIM
    call    axpy_f32_sse2               # gW2[j] += dj * h1

    mov     eax, esi
    shl     eax, 8
    lea     rcx, [rsp + 800]            # dh1
    lea     rdx, [rbx + NN_W2 + rax]
    movss   xmm2, [rsp + 544 + rsi*4]
    mov     r9d, HIDDEN_DIM
    call    axpy_f32_sse2               # dh1 += dj * W2[j]

.Ltr_bl2_next:
    inc     esi
    jmp     .Ltr_bl2_loop

    # --- Backward Layer 1 ---
.Ltr_bl1:
    mov     r15d, [rbx + NN_IN_PAD]
    xor     esi, esi
    lea     rdi, [rbx + NN_GW1]
.Ltr_bl1_loop:
    cmp     esi, HIDDEN_DIM
    jge     .Ltr_sample_next
    movss   xmm0, [rsp + 32 + rsi*4]    # h1[j]
    ucomiss xmm0, [rip + nn_zero]
    jbe     .Ltr_bl1_skip

    movss   xmm2, [rsp + 800 + rsi*4]   # dj = dh1[j]
    movss   xmm0, [rbx + NN_GB1 + rsi*4]
    addss   xmm0, xmm2
    movss   [rbx + NN_GB1 + rsi*4], xmm0

    mov     rcx, rdi                    # gW1[j]
    mov     rdx, r12                    # smp->x
    mov     r9d, r15d
    call    axpy_f32_sse2               # gW1[j] += dj * x

.Ltr_bl1_skip:
    mov     eax, [rsp + 1252]
    add     rdi, rax
    inc     esi
    jmp     .Ltr_bl1_loop

.Ltr_sample_next:
    inc     dword ptr [rsp + 1248]
    jmp     .Ltr_sample_loop

    # --- SGD + Momentum + L2 Weight Decay (SSE2) ---
.Ltr_sgd:
    # lr is arg6 at [rbp + 56]
    # W1: 64 * in_pad floats
    lea     rcx, [rbx + NN_W1]
    lea     rdx, [rbx + NN_VW1]
    lea     r8,  [rbx + NN_GW1]
    mov     r9d, [rbx + NN_IN_PAD]
    shl     r9d, 6                      # * 64
    movss   xmm0, [rbp + 56]            # lr
    movss   xmm1, [rip + nn_wd_val]
    call    sgd_update_sse2

    # b1: 64 floats (wd=0)
    lea     rcx, [rbx + NN_B1]
    lea     rdx, [rbx + NN_VB1]
    lea     r8,  [rbx + NN_GB1]
    mov     r9d, HIDDEN_DIM
    movss   xmm0, [rbp + 56]
    xorps   xmm1, xmm1
    call    sgd_update_sse2

    # W2: 4096 floats
    lea     rcx, [rbx + NN_W2]
    lea     rdx, [rbx + NN_VW2]
    lea     r8,  [rbx + NN_GW2]
    mov     r9d, HIDDEN_DIM * HIDDEN_DIM
    movss   xmm0, [rbp + 56]
    movss   xmm1, [rip + nn_wd_val]
    call    sgd_update_sse2

    # b2: 64 floats (wd=0)
    lea     rcx, [rbx + NN_B2]
    lea     rdx, [rbx + NN_VB2]
    lea     r8,  [rbx + NN_GB2]
    mov     r9d, HIDDEN_DIM
    movss   xmm0, [rbp + 56]
    xorps   xmm1, xmm1
    call    sgd_update_sse2

    # Wp: action_size * 64 floats
    lea     rcx, [rbx + NN_WP]
    lea     rdx, [rbx + NN_VWP]
    lea     r8,  [rbx + NN_GWP]
    mov     r9d, [rbx + NN_ACT_SIZE]
    shl     r9d, 6
    movss   xmm0, [rbp + 56]
    movss   xmm1, [rip + nn_wd_val]
    call    sgd_update_sse2

    # bp: 12 floats (9 active + 3 zero-pad, wd=0)
    lea     rcx, [rbx + NN_BP]
    lea     rdx, [rbx + NN_VBP]
    lea     r8,  [rbx + NN_GBP]
    mov     r9d, 12
    movss   xmm0, [rbp + 56]
    xorps   xmm1, xmm1
    call    sgd_update_sse2

    # Wv: 64 floats
    lea     rcx, [rbx + NN_WV]
    lea     rdx, [rbx + NN_VWV]
    lea     r8,  [rbx + NN_GWV]
    mov     r9d, HIDDEN_DIM
    movss   xmm0, [rbp + 56]
    movss   xmm1, [rip + nn_wd_val]
    call    sgd_update_sse2

    # bv: scalar
    movss   xmm0, [rbx + NN_VBV]
    mulss   xmm0, [rip + nn_mom_vec]
    addss   xmm0, [rbx + NN_GBV]
    movss   [rbx + NN_VBV], xmm0
    mulss   xmm0, [rbp + 56]            # * lr
    movss   xmm1, [rbx + NN_BV]
    subss   xmm1, xmm0
    movss   [rbx + NN_BV], xmm1

    # Write out_p_loss ([rbp+64]) and out_v_loss ([rbp+72])
    mov     rax, [rbp + 64]
    movss   xmm0, [rsp + 1228]
    mulss   xmm0, [rsp + 1224]
    movss   [rax], xmm0

    mov     rax, [rbp + 72]
    movss   xmm0, [rsp + 1232]
    mulss   xmm0, [rsp + 1224]
    movss   [rax], xmm0

    add     rsp, 1272
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rdi
    pop     rsi
    pop     rbx
    pop     rbp
    ret
