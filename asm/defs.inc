# AlphaZeroBasic - Shared x86-64 Assembly Constants & Struct Offsets
# Target: Windows x64 (Microsoft x64 ABI), x86-64 + SSE2

.equ HIDDEN_DIM,    64
.equ MAX_ACTIONS,   9
.equ MAX_IN_PAD,    84
.equ MAX_CELLS,     42
.equ MAX_BUFFER,    4096
.equ C4_ROWS,       6
.equ C4_COLS,       7

# GameState layout (48 bytes = 0x30)
.equ GS_CELLS,      0       # int8_t[42]
.equ GS_GAME_ID,    42      # int8_t (0=TTT, 1=C4)
.equ GS_PLAYER,     43      # int8_t (+1 or -1)
.equ GS_MOVES,      44      # int8_t (0..42)
.equ GS_TERMINAL,   45      # int8_t (0 or 1)
.equ GS_WINNER,     46      # int8_t (0, +1, -1)
.equ GS_SIZE,       48

# MCTSNode layout (208 bytes = 0xD0)
.equ MN_STATE,      0       # GameState (48 bytes)
.equ MN_CHILDREN,   48      # int32_t[9] (36 bytes)
.equ MN_EDGE_P,     84      # float[9]   (36 bytes)
.equ MN_EDGE_N,     120     # int32_t[9] (36 bytes)
.equ MN_EDGE_W,     156     # float[9]   (36 bytes)
.equ MN_TOTAL_N,    192     # int32_t    (4 bytes)
.equ MN_LEGAL,      196     # uint8_t[9] (9 bytes)
.equ MN_EXPANDED,   205     # uint8_t    (1 byte)
.equ MN_SIZE,       208

# Sample / HistItem layout (384 bytes = 0x180)
.equ SMP_X,         0       # float[84] (336 bytes)
.equ SMP_PI,        336     # float[9]  (36 bytes)
.equ SMP_Z,         372     # float     (4 bytes)
.equ SMP_PLAYER,    376     # int8_t    (used in HistItem)
.equ SMP_SIZE,      384

# DualHeadNet layout (123088 bytes, 16-byte aligned sub-arrays)
.equ NN_IN_DIM,     0
.equ NN_IN_PAD,     4
.equ NN_ACT_SIZE,   8

# Weights block (base = 16, block size = 41024)
.equ NN_W1,         16      # float[64 * 84] = 21504 bytes
.equ NN_B1,         21520   # float[64]      = 256 bytes
.equ NN_W2,         21776   # float[64 * 64] = 16384 bytes
.equ NN_B2,         38160   # float[64]      = 256 bytes
.equ NN_WP,         38416   # float[9 * 64]  = 2304 bytes
.equ NN_BP,         40720   # float[12]      = 48 bytes
.equ NN_WV,         40768   # float[64]      = 256 bytes
.equ NN_BV,         41024   # float (+12pad) = 16 bytes

# Momentum Velocities block (+41024 from Weights)
.equ NN_VW1,        41040
.equ NN_VB1,        62544
.equ NN_VW2,        62800
.equ NN_VB2,        79184
.equ NN_VWP,        79440
.equ NN_VBP,        81744
.equ NN_VWV,        81792
.equ NN_VBV,        82048

# Gradients block (+82048 from Weights)
.equ NN_GW1,        82064
.equ NN_GB1,        103568
.equ NN_GW2,        103824
.equ NN_GB2,        120208
.equ NN_GWP,        120464
.equ NN_GBP,        122768
.equ NN_GWV,        122816
.equ NN_GBV,        123072

.equ NN_SIZE,       123088
.equ NN_GRAD_BYTES, 41024
