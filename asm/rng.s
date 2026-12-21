# AlphaZeroBasic - Pure x86-64 Assembly PRNG (xorshift64* + Box-Muller + Dirichlet(0.5))
# Windows x64 ABI, GAS Intel syntax

.intel_syntax noprefix
.include "defs.inc"

.section .rodata
.align 16
const_half:     .float 0.5
const_inv24:    .float 5.9604644775390625e-8    # 1.0 / 16777216.0
const_neg2:     .float -2.0
const_twopi:    .float 6.283185307179586
const_eps6:     .float 1.0e-6
const_one:      .float 1.0
const_zero:     .float 0.0

.section .text
.globl rng_init
.globl rng_next_u64
.globl rng_next_f32
.globl rng_next_normal
.globl rng_next_int
.globl rng_dirichlet_half

# void rng_init(uint64_t* state [rcx], uint64_t seed [rdx])
rng_init:
    test    rdx, rdx
    jnz     .Lrng_store
    movabs  rdx, 0x9E3779B97F4A7C15
.Lrng_store:
    mov     [rcx], rdx
    ret

# uint64_t rng_next_u64(uint64_t* state [rcx]) -> rax
rng_next_u64:
    mov     rax, [rcx]
    mov     rdx, rax
    shr     rdx, 12
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 25
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    mov     [rcx], rax
    movabs  rdx, 0x2545F4914F6CDD1D
    imul    rax, rdx
    ret

# float rng_next_f32(uint64_t* state [rcx]) -> xmm0
rng_next_f32:
    # Inline xorshift64* for speed (leaf function!)
    mov     rax, [rcx]
    mov     rdx, rax
    shr     rdx, 12
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 25
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    mov     [rcx], rax
    movabs  rdx, 0x2545F4914F6CDD1D
    imul    rax, rdx
    shr     rax, 40                 # 24-bit unsigned int in [0, 2^24 - 1]
    cvtsi2ss xmm0, eax
    addss   xmm0, [rip + const_half]
    mulss   xmm0, [rip + const_inv24]
    ret

# int32_t rng_next_int(uint64_t* state [rcx], int32_t n [edx]) -> eax
rng_next_int:
    mov     r8d, edx                # save n
    mov     rax, [rcx]
    mov     rdx, rax
    shr     rdx, 12
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 25
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    mov     [rcx], rax
    movabs  rdx, 0x2545F4914F6CDD1D
    imul    rax, rdx
    xor     edx, edx
    mov     r8d, r8d                # zero-extend n to 64-bit r8
    div     r8                      # rdx = rax % r8
    mov     eax, edx
    ret

# float rng_next_normal(uint64_t* state [rcx]) -> xmm0
# Uses Box-Muller: sqrtf(-2.0f * logf(u1)) * cosf(2*pi * u2)
rng_next_normal:
    push    rbx
    sub     rsp, 48                 # 1 push (odd) -> aligned, 48 = 16*3 (32 shadow + 16 locals)
    mov     rbx, rcx                # save rng ptr

    call    rng_next_f32            # xmm0 = u1
    movss   [rsp + 32], xmm0        # save u1
    mov     rcx, rbx
    call    rng_next_f32            # xmm0 = u2
    movss   [rsp + 36], xmm0        # save u2

    movss   xmm0, [rsp + 32]        # u1
    call    logf                    # xmm0 = logf(u1)
    mulss   xmm0, [rip + const_neg2]
    sqrtss  xmm0, xmm0              # SSE2 hardware sqrt!
    movss   [rsp + 32], xmm0        # save radius

    movss   xmm0, [rsp + 36]        # u2
    mulss   xmm0, [rip + const_twopi]
    call    cosf                    # xmm0 = cosf(2*pi*u2)
    mulss   xmm0, [rsp + 32]        # radius * cos(...)

    add     rsp, 48
    pop     rbx
    ret

# void rng_dirichlet_half(uint64_t* rng [rcx], const uint8_t* legal [rdx],
#                         int32_t action_size [r8d], float* out [r9])
rng_dirichlet_half:
    push    rbx
    push    rsi
    push    rdi
    push    r12
    push    r13
    sub     rsp, 48                 # 5 pushes (odd) -> aligned, 48 = 32 shadow + 16 locals

    mov     rbx, rcx                # rng
    mov     rsi, rdx                # legal
    mov     r12d, r8d               # action_size
    mov     rdi, r9                 # out
    xor     r13d, r13d              # i = 0
    movss   xmm0, [rip + const_zero]
    movss   [rsp + 32], xmm0        # total = 0.0f

.Ldir_loop:
    cmp     r13d, r12d
    jge     .Ldir_norm
    movzx   eax, byte ptr [rsi + r13]
    test    eax, eax
    jz      .Ldir_illegal

    mov     rcx, rbx
    call    rng_next_normal         # xmm0 = z
    mulss   xmm0, xmm0              # z*z
    mulss   xmm0, [rip + const_half]
    addss   xmm0, [rip + const_eps6]
    movss   [rdi + r13*4], xmm0
    addss   xmm0, [rsp + 32]
    movss   [rsp + 32], xmm0
    jmp     .Ldir_next

.Ldir_illegal:
    mov     dword ptr [rdi + r13*4], 0

.Ldir_next:
    inc     r13d
    jmp     .Ldir_loop

.Ldir_norm:
    movss   xmm1, [rsp + 32]        # total
    ucomiss xmm1, [rip + const_zero]
    jbe     .Ldir_done
    movss   xmm0, [rip + const_one]
    divss   xmm0, xmm1              # inv = 1.0f / total
    xor     eax, eax
.Ldir_norm_loop:
    cmp     eax, r12d
    jge     .Ldir_done
    movss   xmm1, [rdi + rax*4]
    mulss   xmm1, xmm0
    movss   [rdi + rax*4], xmm1
    inc     eax
    jmp     .Ldir_norm_loop

.Ldir_done:
    add     rsp, 48
    pop     r13
    pop     r12
    pop     rdi
    pop     rsi
    pop     rbx
    ret
