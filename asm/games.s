# AlphaZeroBasic - Pure x86-64 Assembly Game Engines (Tic-Tac-Toe & Connect-4)
# Windows x64 ABI, GAS Intel syntax

.intel_syntax noprefix
.include "defs.inc"

.section .rodata
.align 16
ttt_win_lines:
    .byte 0, 1, 2
    .byte 3, 4, 5
    .byte 6, 7, 8
    .byte 0, 3, 6
    .byte 1, 4, 7
    .byte 2, 5, 8
    .byte 0, 4, 8
    .byte 2, 4, 6

c4_dirs:
    .byte  0,  1
    .byte  1,  0
    .byte  1,  1
    .byte  1, -1

.align 4
const_one_f: .float 1.0

.section .text
.globl game_reset
.globl game_legal_mask
.globl game_apply_move
.globl game_encode

# void game_reset(GameState* st [rcx], int32_t game_id [edx])
game_reset:
    pxor    xmm0, xmm0
    movdqu  [rcx], xmm0
    movdqu  [rcx + 16], xmm0
    movdqu  [rcx + 32], xmm0
    mov     byte ptr [rcx + GS_GAME_ID], dl
    mov     byte ptr [rcx + GS_PLAYER], 1
    ret

# void game_legal_mask(const GameState* st [rcx], uint8_t* out [rdx])
# Works for both TTT (cells[0..8]) and C4 (top row cells[0..6])
game_legal_mask:
    mov     r8d, 9
    cmp     byte ptr [rcx + GS_GAME_ID], 0
    je      .Lglm_start
    mov     r8d, 7
.Lglm_start:
    xor     eax, eax
.Lglm_loop:
    cmp     eax, r8d
    jge     .Lglm_done
    cmp     byte ptr [rcx + rax], 0
    sete    r9b
    mov     [rdx + rax], r9b
    inc     eax
    jmp     .Lglm_loop
.Lglm_done:
    ret

# void game_apply_move(GameState* st [rcx], int32_t action [edx])
game_apply_move:
    push    rbx
    push    rsi
    push    rdi
    push    r12
    push    r13

    movsx   r8d, byte ptr [rcx + GS_PLAYER]     # r8d = player (+1 or -1)
    mov     eax, r8d
    neg     eax                                 # al = -player
    mov     r13d, eax                           # r13b = -player

    cmp     byte ptr [rcx + GS_GAME_ID], 0
    jne     .Lc4_apply

    # --- Tic-Tac-Toe ---
    movsxd  rax, edx
    mov     byte ptr [rcx + rax], r8b
    movzx   eax, byte ptr [rcx + GS_MOVES]
    inc     eax
    mov     byte ptr [rcx + GS_MOVES], al

    lea     rsi, [rip + ttt_win_lines]
    xor     r9d, r9d                            # line index 0..7
.Lttt_win_loop:
    cmp     r9d, 8
    jge     .Lttt_check_draw
    movzx   r10d, byte ptr [rsi]
    movsx   r11d, byte ptr [rcx + r10]
    cmp     r11d, r8d
    jne     .Lttt_next_line
    movzx   r10d, byte ptr [rsi + 1]
    movsx   r11d, byte ptr [rcx + r10]
    cmp     r11d, r8d
    jne     .Lttt_next_line
    movzx   r10d, byte ptr [rsi + 2]
    movsx   r11d, byte ptr [rcx + r10]
    cmp     r11d, r8d
    jne     .Lttt_next_line

    # Winner found!
    mov     byte ptr [rcx + GS_TERMINAL], 1
    mov     byte ptr [rcx + GS_WINNER], r8b
    mov     byte ptr [rcx + GS_PLAYER], r13b
    jmp     .Lapply_done

.Lttt_next_line:
    add     rsi, 3
    inc     r9d
    jmp     .Lttt_win_loop

.Lttt_check_draw:
    cmp     byte ptr [rcx + GS_MOVES], 9
    jne     .Lttt_flip
    mov     byte ptr [rcx + GS_TERMINAL], 1
    mov     byte ptr [rcx + GS_WINNER], 0
.Lttt_flip:
    mov     byte ptr [rcx + GS_PLAYER], r13b
    jmp     .Lapply_done

    # --- Connect-4 / Four-in-Line ---
.Lc4_apply:
    # Find lowest empty row r = 5 down to 0 in column edx
    mov     ebx, 5                              # row = 5
.Lc4_find_row:
    imul    eax, ebx, 7
    add     eax, edx
    cmp     byte ptr [rcx + rax], 0
    je      .Lc4_place
    dec     ebx
    jns     .Lc4_find_row
    # Should never happen for legal move, fallback row=0
    xor     ebx, ebx
    mov     eax, edx

.Lc4_place:
    mov     byte ptr [rcx + rax], r8b
    movzx   eax, byte ptr [rcx + GS_MOVES]
    inc     eax
    mov     byte ptr [rcx + GS_MOVES], al

    # Check 4 directions around (row=ebx, col=edx)
    lea     rsi, [rip + c4_dirs]
    xor     r9d, r9d                            # d = 0..3
.Lc4_dir_loop:
    cmp     r9d, 4
    jge     .Lc4_check_draw

    movsx   r10d, byte ptr [rsi]                # dr
    movsx   r11d, byte ptr [rsi + 1]            # dc
    mov     r12d, 1                             # cnt = 1

    # Forward direction: +(dr, dc)
    mov     eax, ebx
    add     eax, r10d                           # rr = row + dr
    mov     edi, edx
    add     edi, r11d                           # cc = col + dc
.Lc4_fwd:
    cmp     eax, 0
    jl      .Lc4_bwd_init
    cmp     eax, 6
    jge     .Lc4_bwd_init
    cmp     edi, 0
    jl      .Lc4_bwd_init
    cmp     edi, 7
    jge     .Lc4_bwd_init
    push    rax
    imul    eax, eax, 7
    add     eax, edi
    movsx   eax, byte ptr [rcx + rax]
    cmp     eax, r8d
    pop     rax
    jne     .Lc4_bwd_init
    inc     r12d
    add     eax, r10d
    add     edi, r11d
    jmp     .Lc4_fwd

.Lc4_bwd_init:
    mov     eax, ebx
    sub     eax, r10d                           # rr = row - dr
    mov     edi, edx
    sub     edi, r11d                           # cc = col - dc
.Lc4_bwd:
    cmp     eax, 0
    jl      .Lc4_dir_check
    cmp     eax, 6
    jge     .Lc4_dir_check
    cmp     edi, 0
    jl      .Lc4_dir_check
    cmp     edi, 7
    jge     .Lc4_dir_check
    push    rax
    imul    eax, eax, 7
    add     eax, edi
    movsx   eax, byte ptr [rcx + rax]
    cmp     eax, r8d
    pop     rax
    jne     .Lc4_dir_check
    inc     r12d
    sub     eax, r10d
    sub     edi, r11d
    jmp     .Lc4_bwd

.Lc4_dir_check:
    cmp     r12d, 4
    jl      .Lc4_next_dir
    mov     byte ptr [rcx + GS_TERMINAL], 1
    mov     byte ptr [rcx + GS_WINNER], r8b
    mov     byte ptr [rcx + GS_PLAYER], r13b
    jmp     .Lapply_done

.Lc4_next_dir:
    add     rsi, 2
    inc     r9d
    jmp     .Lc4_dir_loop

.Lc4_check_draw:
    cmp     byte ptr [rcx + GS_MOVES], 42
    jne     .Lc4_flip
    mov     byte ptr [rcx + GS_TERMINAL], 1
    mov     byte ptr [rcx + GS_WINNER], 0
.Lc4_flip:
    mov     byte ptr [rcx + GS_PLAYER], r13b

.Lapply_done:
    pop     r13
    pop     r12
    pop     rdi
    pop     rsi
    pop     rbx
    ret

# void game_encode(const GameState* st [rcx], float* out [rdx])
game_encode:
    movsx   r8d, byte ptr [rcx + GS_PLAYER]     # r8d = p
    mov     r9d, r8d
    neg     r9d                                 # r9d = opp = -p
    movss   xmm1, [rip + const_one_f]
    pxor    xmm0, xmm0

    cmp     byte ptr [rcx + GS_GAME_ID], 0
    jne     .Lenc_c4

    # Zero 28 floats (7 x 16 bytes)
    movups  [rdx], xmm0
    movups  [rdx + 16], xmm0
    movups  [rdx + 32], xmm0
    movups  [rdx + 48], xmm0
    movups  [rdx + 64], xmm0
    movups  [rdx + 80], xmm0
    movups  [rdx + 96], xmm0

    xor     eax, eax
.Lenc_ttt_loop:
    cmp     eax, 9
    jge     .Lenc_done
    movsx   r10d, byte ptr [rcx + rax]
    cmp     r10d, r8d
    je      .Lenc_ttt_me
    cmp     r10d, r9d
    je      .Lenc_ttt_opp
    movss   [rdx + rax*4 + 72], xmm1            # out[18 + i] = 1.0f
    jmp     .Lenc_ttt_next
.Lenc_ttt_me:
    movss   [rdx + rax*4], xmm1                 # out[i] = 1.0f
    jmp     .Lenc_ttt_next
.Lenc_ttt_opp:
    movss   [rdx + rax*4 + 36], xmm1            # out[9 + i] = 1.0f
.Lenc_ttt_next:
    inc     eax
    jmp     .Lenc_ttt_loop

.Lenc_c4:
    # Zero 84 floats (21 x 16 bytes = 336 bytes)
    xor     eax, eax
.Lenc_c4_zero:
    cmp     eax, 336
    jge     .Lenc_c4_fill
    movups  [rdx + rax], xmm0
    add     eax, 16
    jmp     .Lenc_c4_zero

.Lenc_c4_fill:
    xor     eax, eax
.Lenc_c4_loop:
    cmp     eax, 42
    jge     .Lenc_done
    movsx   r10d, byte ptr [rcx + rax]
    cmp     r10d, r8d
    je      .Lenc_c4_me
    cmp     r10d, r9d
    je      .Lenc_c4_opp
    jmp     .Lenc_c4_next
.Lenc_c4_me:
    movss   [rdx + rax*4], xmm1                 # out[i] = 1.0f
    jmp     .Lenc_c4_next
.Lenc_c4_opp:
    movss   [rdx + rax*4 + 168], xmm1           # out[42 + i] = 1.0f
.Lenc_c4_next:
    inc     eax
    jmp     .Lenc_c4_loop

.Lenc_done:
    ret
