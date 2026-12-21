// AlphaZeroBasic - C++20 Implementation
// Supports Tic-Tac-Toe (3x3) and Four-in-Line / Connect-4 (6x7).
//
// Identical architecture across Python, C++, Rust, and x86-64 ASM:
//   - Input: canonical board planes (27 floats padded to 28 for TTT, 84 for C4)
//   - Shared trunk: Linear(D_in -> 64) + ReLU -> Linear(64 -> 64) + ReLU
//   - Policy head:  Linear(64 -> A) + Masked Softmax
//   - Value head:   Linear(64 -> 1) + tanh
//   - Search:       MCTS with PUCT + Dirichlet(0.5) root noise
//   - Optimizer:    Mini-batch SGD with Momentum (0.9) + L2 weight decay (1e-4)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <memory>
#include <string>
#include <vector>

static constexpr int HIDDEN_DIM = 64;
static constexpr int MAX_ACTIONS = 9;
static constexpr int MAX_IN_PAD = 84;
static constexpr int MAX_CELLS = 42;
static constexpr int MAX_BUFFER = 4096;
static constexpr float MOMENTUM = 0.9f;
static constexpr float WEIGHT_DECAY = 1e-4f;
static constexpr float DIRICHLET_EPS = 0.25f;

static constexpr int TTT_WIN_LINES[8][3] = {
    {0, 1, 2}, {3, 4, 5}, {6, 7, 8},
    {0, 3, 6}, {1, 4, 7}, {2, 5, 8},
    {0, 4, 8}, {2, 4, 6}
};
static constexpr int C4_ROWS = 6;
static constexpr int C4_COLS = 7;
static constexpr int C4_DIRS[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};

// =============================================================================
// Deterministic PRNG (xorshift64*) - identical across all 4 languages
// =============================================================================
struct XorShift64 {
    uint64_t state;

    explicit XorShift64(uint64_t seed = 42)
        : state(seed != 0 ? seed : 0x9E3779B97F4A7C15ULL) {}

    inline uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }

    inline float next_f32() {
        return (static_cast<float>(next_u64() >> 40) + 0.5f) * (1.0f / 16777216.0f);
    }

    inline float next_normal() {
        float u1 = next_f32();
        float u2 = next_f32();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }

    inline int next_int(int n) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }

    void dirichlet_half(const uint8_t* legal, int action_size, float* out) {
        float total = 0.0f;
        for (int i = 0; i < action_size; ++i) {
            if (legal[i]) {
                float z = next_normal();
                float g = 0.5f * z * z + 1e-6f;
                out[i] = g;
                total += g;
            } else {
                out[i] = 0.0f;
            }
        }
        if (total > 0.0f) {
            float inv = 1.0f / total;
            for (int i = 0; i < action_size; ++i) {
                out[i] *= inv;
            }
        }
    }
};

// =============================================================================
// GameState: Tic-Tac-Toe (game_id=0) & Four-in-Line / Connect-4 (game_id=1)
// =============================================================================
struct GameState {
    int8_t cells[MAX_CELLS];
    int8_t game_id;
    int8_t player;
    int8_t moves;
    int8_t terminal;
    int8_t winner;

    void reset(int gid) {
        std::memset(cells, 0, sizeof(cells));
        game_id = static_cast<int8_t>(gid);
        player = 1;
        moves = 0;
        terminal = 0;
        winner = 0;
    }

    inline int action_size() const { return game_id == 0 ? 9 : 7; }
    inline int input_dim() const { return game_id == 0 ? 27 : 84; }

    inline void legal_mask(uint8_t* out) const {
        if (game_id == 0) {
            for (int i = 0; i < 9; ++i) out[i] = (cells[i] == 0) ? 1 : 0;
        } else {
            for (int c = 0; c < 7; ++c) out[c] = (cells[c] == 0) ? 1 : 0;
        }
    }

    void apply_move(int action) {
        int8_t p = player;
        if (game_id == 0) {
            cells[action] = p;
            ++moves;
            for (int l = 0; l < 8; ++l) {
                if (cells[TTT_WIN_LINES[l][0]] == p &&
                    cells[TTT_WIN_LINES[l][1]] == p &&
                    cells[TTT_WIN_LINES[l][2]] == p) {
                    terminal = 1;
                    winner = p;
                    player = static_cast<int8_t>(-p);
                    return;
                }
            }
            if (moves == 9) {
                terminal = 1;
                winner = 0;
            }
            player = static_cast<int8_t>(-p);
        } else {
            int row = -1;
            for (int r = C4_ROWS - 1; r >= 0; --r) {
                if (cells[r * C4_COLS + action] == 0) {
                    row = r;
                    break;
                }
            }
            cells[row * C4_COLS + action] = p;
            ++moves;
            for (int d = 0; d < 4; ++d) {
                int dr = C4_DIRS[d][0];
                int dc = C4_DIRS[d][1];
                int cnt = 1;
                int rr = row + dr, cc = action + dc;
                while (rr >= 0 && rr < C4_ROWS && cc >= 0 && cc < C4_COLS &&
                       cells[rr * C4_COLS + cc] == p) {
                    ++cnt;
                    rr += dr;
                    cc += dc;
                }
                rr = row - dr;
                cc = action - dc;
                while (rr >= 0 && rr < C4_ROWS && cc >= 0 && cc < C4_COLS &&
                       cells[rr * C4_COLS + cc] == p) {
                    ++cnt;
                    rr -= dr;
                    cc -= dc;
                }
                if (cnt >= 4) {
                    terminal = 1;
                    winner = p;
                    player = static_cast<int8_t>(-p);
                    return;
                }
            }
            if (moves == 42) {
                terminal = 1;
                winner = 0;
            }
            player = static_cast<int8_t>(-p);
        }
    }

    void encode(float* out) const {
        int8_t p = player;
        int8_t opp = static_cast<int8_t>(-p);
        if (game_id == 0) {
            std::memset(out, 0, 28 * sizeof(float));
            for (int i = 0; i < 9; ++i) {
                int8_t v = cells[i];
                if (v == p) out[i] = 1.0f;
                else if (v == opp) out[9 + i] = 1.0f;
                else out[18 + i] = 1.0f;
            }
        } else {
            std::memset(out, 0, 84 * sizeof(float));
            for (int i = 0; i < 42; ++i) {
                int8_t v = cells[i];
                if (v == p) out[i] = 1.0f;
                else if (v == opp) out[42 + i] = 1.0f;
            }
        }
    }
};

// =============================================================================
// Dual-Head AlphaZero Neural Network
// =============================================================================
struct Sample {
    float x[MAX_IN_PAD];
    float pi[MAX_ACTIONS];
    float z;
};

struct DualHeadNet {
    int in_dim;
    int in_pad;
    int action_size;

    // Weights
    alignas(16) float W1[HIDDEN_DIM * MAX_IN_PAD];
    alignas(16) float b1[HIDDEN_DIM];
    alignas(16) float W2[HIDDEN_DIM * HIDDEN_DIM];
    alignas(16) float b2[HIDDEN_DIM];
    alignas(16) float Wp[MAX_ACTIONS * HIDDEN_DIM];
    alignas(16) float bp[MAX_ACTIONS];
    alignas(16) float Wv[HIDDEN_DIM];
    float bv;

    // Momentum velocities
    alignas(16) float vW1[HIDDEN_DIM * MAX_IN_PAD];
    alignas(16) float vb1[HIDDEN_DIM];
    alignas(16) float vW2[HIDDEN_DIM * HIDDEN_DIM];
    alignas(16) float vb2[HIDDEN_DIM];
    alignas(16) float vWp[MAX_ACTIONS * HIDDEN_DIM];
    alignas(16) float vbp[MAX_ACTIONS];
    alignas(16) float vWv[HIDDEN_DIM];
    float vbv;

    // Gradient buffers (reused across batches)
    alignas(16) float gW1[HIDDEN_DIM * MAX_IN_PAD];
    alignas(16) float gb1[HIDDEN_DIM];
    alignas(16) float gW2[HIDDEN_DIM * HIDDEN_DIM];
    alignas(16) float gb2[HIDDEN_DIM];
    alignas(16) float gWp[MAX_ACTIONS * HIDDEN_DIM];
    alignas(16) float gbp[MAX_ACTIONS];
    alignas(16) float gWv[HIDDEN_DIM];
    float gbv;

    void init(int dim_in, int act_size, XorShift64& rng) {
        in_dim = dim_in;
        in_pad = (dim_in + 3) & ~3;
        action_size = act_size;

        std::memset(W1, 0, sizeof(W1));
        std::memset(b1, 0, sizeof(b1));
        std::memset(W2, 0, sizeof(W2));
        std::memset(b2, 0, sizeof(b2));
        std::memset(Wp, 0, sizeof(Wp));
        std::memset(bp, 0, sizeof(bp));
        std::memset(Wv, 0, sizeof(Wv));
        bv = 0.0f;

        std::memset(vW1, 0, sizeof(vW1));
        std::memset(vb1, 0, sizeof(vb1));
        std::memset(vW2, 0, sizeof(vW2));
        std::memset(vb2, 0, sizeof(vb2));
        std::memset(vWp, 0, sizeof(vWp));
        std::memset(vbp, 0, sizeof(vbp));
        std::memset(vWv, 0, sizeof(vWv));
        vbv = 0.0f;

        float s1 = std::sqrt(2.0f / static_cast<float>(in_dim));
        float s2 = std::sqrt(2.0f / static_cast<float>(HIDDEN_DIM));
        float sp = std::sqrt(1.0f / static_cast<float>(HIDDEN_DIM));
        float sv = std::sqrt(1.0f / static_cast<float>(HIDDEN_DIM));

        for (int j = 0; j < HIDDEN_DIM; ++j) {
            float* row = W1 + j * in_pad;
            for (int i = 0; i < in_dim; ++i) {
                row[i] = rng.next_normal() * s1;
            }
        }
        for (int j = 0; j < HIDDEN_DIM; ++j) {
            float* row = W2 + j * HIDDEN_DIM;
            for (int i = 0; i < HIDDEN_DIM; ++i) {
                row[i] = rng.next_normal() * s2;
            }
        }
        for (int k = 0; k < action_size; ++k) {
            float* row = Wp + k * HIDDEN_DIM;
            for (int i = 0; i < HIDDEN_DIM; ++i) {
                row[i] = rng.next_normal() * sp;
            }
        }
        for (int i = 0; i < HIDDEN_DIM; ++i) {
            Wv[i] = rng.next_normal() * sv;
        }
    }

    float forward_infer(const float* __restrict__ x,
                        const uint8_t* __restrict__ legal,
                        float* __restrict__ priors) const {
        alignas(16) float h1[HIDDEN_DIM];
        alignas(16) float h2[HIDDEN_DIM];
        float logits[MAX_ACTIONS];

        for (int j = 0; j < HIDDEN_DIM; ++j) {
            const float* row = W1 + j * in_pad;
            float s = b1[j];
            for (int i = 0; i < in_pad; ++i) {
                s += row[i] * x[i];
            }
            h1[j] = s > 0.0f ? s : 0.0f;
        }

        for (int j = 0; j < HIDDEN_DIM; ++j) {
            const float* row = W2 + j * HIDDEN_DIM;
            float s = b2[j];
            for (int i = 0; i < HIDDEN_DIM; ++i) {
                s += row[i] * h1[i];
            }
            h2[j] = s > 0.0f ? s : 0.0f;
        }

        float max_l = -1e30f;
        for (int k = 0; k < action_size; ++k) {
            if (legal[k]) {
                const float* row = Wp + k * HIDDEN_DIM;
                float s = bp[k];
                for (int i = 0; i < HIDDEN_DIM; ++i) {
                    s += row[i] * h2[i];
                }
                logits[k] = s;
                if (s > max_l) max_l = s;
            } else {
                logits[k] = -1e30f;
            }
        }

        float sum_e = 0.0f;
        for (int k = 0; k < action_size; ++k) {
            if (legal[k]) {
                float e = std::exp(logits[k] - max_l);
                priors[k] = e;
                sum_e += e;
            } else {
                priors[k] = 0.0f;
            }
        }
        if (sum_e > 0.0f) {
            float inv = 1.0f / sum_e;
            for (int k = 0; k < action_size; ++k) priors[k] *= inv;
        }

        float vs = bv;
        for (int i = 0; i < HIDDEN_DIM; ++i) {
            vs += Wv[i] * h2[i];
        }
        return std::tanh(vs);
    }

    void train_batch(const Sample* buffer, const int* indices, int start, int count,
                     float lr, float& out_p_loss, float& out_v_loss) {
        float inv_B = 1.0f / static_cast<float>(count);
        std::memset(gW1, 0, HIDDEN_DIM * in_pad * sizeof(float));
        std::memset(gb1, 0, sizeof(gb1));
        std::memset(gW2, 0, sizeof(gW2));
        std::memset(gb2, 0, sizeof(gb2));
        std::memset(gWp, 0, action_size * HIDDEN_DIM * sizeof(float));
        std::memset(gbp, 0, sizeof(gbp));
        std::memset(gWv, 0, sizeof(gWv));
        gbv = 0.0f;

        float p_loss_sum = 0.0f;
        float v_loss_sum = 0.0f;

        alignas(16) float h1[HIDDEN_DIM];
        alignas(16) float h2[HIDDEN_DIM];
        alignas(16) float dh2[HIDDEN_DIM];
        alignas(16) float dh1[HIDDEN_DIM];
        float logits[MAX_ACTIONS];
        float probs[MAX_ACTIONS];
        float d_logits[MAX_ACTIONS];

        for (int b = 0; b < count; ++b) {
            const Sample& smp = buffer[indices[start + b]];
            const float* x = smp.x;

            // Forward
            for (int j = 0; j < HIDDEN_DIM; ++j) {
                const float* row = W1 + j * in_pad;
                float s = b1[j];
                for (int i = 0; i < in_pad; ++i) s += row[i] * x[i];
                h1[j] = s > 0.0f ? s : 0.0f;
            }
            for (int j = 0; j < HIDDEN_DIM; ++j) {
                const float* row = W2 + j * HIDDEN_DIM;
                float s = b2[j];
                for (int i = 0; i < HIDDEN_DIM; ++i) s += row[i] * h1[i];
                h2[j] = s > 0.0f ? s : 0.0f;
            }

            float max_l = -1e30f;
            for (int k = 0; k < action_size; ++k) {
                const float* row = Wp + k * HIDDEN_DIM;
                float s = bp[k];
                for (int i = 0; i < HIDDEN_DIM; ++i) s += row[i] * h2[i];
                logits[k] = s;
                if (s > max_l) max_l = s;
            }
            float sum_e = 0.0f;
            for (int k = 0; k < action_size; ++k) {
                float e = std::exp(logits[k] - max_l);
                probs[k] = e;
                sum_e += e;
            }
            float inv_e = 1.0f / sum_e;
            for (int k = 0; k < action_size; ++k) {
                probs[k] *= inv_e;
                if (smp.pi[k] > 0.0f) {
                    p_loss_sum -= smp.pi[k] * std::log(probs[k] + 1e-7f);
                }
                d_logits[k] = (probs[k] - smp.pi[k]) * inv_B;
            }

            float vs = bv;
            for (int i = 0; i < HIDDEN_DIM; ++i) vs += Wv[i] * h2[i];
            float v = std::tanh(vs);
            float diff = v - smp.z;
            v_loss_sum += diff * diff;
            float d_vraw = 2.0f * diff * (1.0f - v * v) * inv_B;

            // Backward
            gbv += d_vraw;
            for (int i = 0; i < HIDDEN_DIM; ++i) {
                gWv[i] += d_vraw * h2[i];
                dh2[i] = d_vraw * Wv[i];
            }
            for (int k = 0; k < action_size; ++k) {
                float dl = d_logits[k];
                gbp[k] += dl;
                float* g_row = gWp + k * HIDDEN_DIM;
                const float* w_row = Wp + k * HIDDEN_DIM;
                for (int i = 0; i < HIDDEN_DIM; ++i) {
                    g_row[i] += dl * h2[i];
                    dh2[i] += dl * w_row[i];
                }
            }

            std::memset(dh1, 0, sizeof(dh1));
            for (int j = 0; j < HIDDEN_DIM; ++j) {
                if (h2[j] <= 0.0f) continue;
                float dj = dh2[j];
                gb2[j] += dj;
                float* g_row = gW2 + j * HIDDEN_DIM;
                const float* w_row = W2 + j * HIDDEN_DIM;
                for (int i = 0; i < HIDDEN_DIM; ++i) {
                    g_row[i] += dj * h1[i];
                    dh1[i] += dj * w_row[i];
                }
            }

            for (int j = 0; j < HIDDEN_DIM; ++j) {
                if (h1[j] <= 0.0f) continue;
                float dj = dh1[j];
                gb1[j] += dj;
                float* g_row = gW1 + j * in_pad;
                for (int i = 0; i < in_pad; ++i) {
                    g_row[i] += dj * x[i];
                }
            }
        }

        // SGD + Momentum + L2 weight decay
        int nW1 = HIDDEN_DIM * in_pad;
        for (int i = 0; i < nW1; ++i) {
            float vel = MOMENTUM * vW1[i] + gW1[i] + WEIGHT_DECAY * W1[i];
            vW1[i] = vel;
            W1[i] -= lr * vel;
        }
        for (int i = 0; i < HIDDEN_DIM; ++i) {
            float vel = MOMENTUM * vb1[i] + gb1[i];
            vb1[i] = vel;
            b1[i] -= lr * vel;
        }
        int nW2 = HIDDEN_DIM * HIDDEN_DIM;
        for (int i = 0; i < nW2; ++i) {
            float vel = MOMENTUM * vW2[i] + gW2[i] + WEIGHT_DECAY * W2[i];
            vW2[i] = vel;
            W2[i] -= lr * vel;
        }
        for (int i = 0; i < HIDDEN_DIM; ++i) {
            float vel = MOMENTUM * vb2[i] + gb2[i];
            vb2[i] = vel;
            b2[i] -= lr * vel;
        }
        int nWp = action_size * HIDDEN_DIM;
        for (int i = 0; i < nWp; ++i) {
            float vel = MOMENTUM * vWp[i] + gWp[i] + WEIGHT_DECAY * Wp[i];
            vWp[i] = vel;
            Wp[i] -= lr * vel;
        }
        for (int i = 0; i < action_size; ++i) {
            float vel = MOMENTUM * vbp[i] + gbp[i];
            vbp[i] = vel;
            bp[i] -= lr * vel;
        }
        for (int i = 0; i < HIDDEN_DIM; ++i) {
            float vel = MOMENTUM * vWv[i] + gWv[i] + WEIGHT_DECAY * Wv[i];
            vWv[i] = vel;
            Wv[i] -= lr * vel;
        }
        vbv = MOMENTUM * vbv + gbv;
        bv -= lr * vbv;

        out_p_loss = p_loss_sum * inv_B;
        out_v_loss = v_loss_sum * inv_B;
    }
};

// =============================================================================
// MCTS with PUCT + Dirichlet(0.5) root noise (pre-allocated node arena)
// =============================================================================
struct MCTSNode {
    GameState state;
    int32_t children[MAX_ACTIONS];
    float edge_P[MAX_ACTIONS];
    int32_t edge_N[MAX_ACTIONS];
    float edge_W[MAX_ACTIONS];
    int32_t total_N;
    uint8_t legal[MAX_ACTIONS];
    uint8_t expanded;

    void init(const GameState& st) {
        state = st;
        int A = st.action_size();
        for (int i = 0; i < A; ++i) {
            children[i] = -1;
            edge_P[i] = 0.0f;
            edge_N[i] = 0;
            edge_W[i] = 0.0f;
        }
        total_N = 0;
        st.legal_mask(legal);
        expanded = 0;
    }
};

struct MCTSArena {
    std::vector<MCTSNode> nodes;
    int count = 0;

    explicit MCTSArena(int capacity) : nodes(capacity), count(0) {}

    void search(const GameState& root_state, const DualHeadNet& net, XorShift64& rng,
                int num_sims, float c_puct, bool add_noise, float* out_pi) {
        int A = root_state.action_size();
        if (static_cast<int>(nodes.size()) < num_sims + 16) {
            nodes.resize(num_sims + 16);
        }
        count = 1;
        nodes[0].init(root_state);

        alignas(16) float enc[MAX_IN_PAD];

        if (!nodes[0].state.terminal) {
            nodes[0].state.encode(enc);
            net.forward_infer(enc, nodes[0].legal, nodes[0].edge_P);
            if (add_noise) {
                float noise[MAX_ACTIONS];
                rng.dirichlet_half(nodes[0].legal, A, noise);
                for (int a = 0; a < A; ++a) {
                    if (nodes[0].legal[a]) {
                        nodes[0].edge_P[a] = (1.0f - DIRICHLET_EPS) * nodes[0].edge_P[a] +
                                             DIRICHLET_EPS * noise[a];
                    }
                }
            }
            nodes[0].expanded = 1;
        }

        int path_node[64];
        int path_act[64];

        for (int sim = 0; sim < num_sims; ++sim) {
            int curr = 0;
            int plen = 0;

            while (nodes[curr].expanded && !nodes[curr].state.terminal) {
                MCTSNode& nd = nodes[curr];
                float sqrt_n = std::sqrt(nd.total_N > 0 ? static_cast<float>(nd.total_N) : 1.0f);
                int best_a = -1;
                float best_score = -1e30f;
                for (int a = 0; a < A; ++a) {
                    if (!nd.legal[a]) continue;
                    int na = nd.edge_N[a];
                    float q = na > 0 ? (nd.edge_W[a] / static_cast<float>(na)) : 0.0f;
                    float u = c_puct * nd.edge_P[a] * sqrt_n / static_cast<float>(1 + na);
                    float score = q + u;
                    if (score > best_score) {
                        best_score = score;
                        best_a = a;
                    }
                }
                path_node[plen] = curr;
                path_act[plen] = best_a;
                ++plen;

                int child = nd.children[best_a];
                if (child == -1) {
                    child = count++;
                    GameState cst = nd.state;
                    cst.apply_move(best_a);
                    nodes[child].init(cst);
                    nd.children[best_a] = child;
                }
                curr = child;
            }

            MCTSNode& leaf = nodes[curr];
            float val = 0.0f;
            if (leaf.state.terminal) {
                if (leaf.state.winner == 0) val = 0.0f;
                else if (leaf.state.winner == leaf.state.player) val = 1.0f;
                else val = -1.0f;
            } else {
                leaf.state.encode(enc);
                val = net.forward_infer(enc, leaf.legal, leaf.edge_P);
                leaf.expanded = 1;
            }

            for (int k = plen - 1; k >= 0; --k) {
                val = -val;
                MCTSNode& pn = nodes[path_node[k]];
                int act = path_act[k];
                pn.edge_N[act] += 1;
                pn.edge_W[act] += val;
                pn.total_N += 1;
            }
        }

        int total = 0;
        for (int a = 0; a < A; ++a) total += nodes[0].edge_N[a];
        if (total > 0) {
            float inv = 1.0f / static_cast<float>(total);
            for (int a = 0; a < A; ++a) out_pi[a] = static_cast<float>(nodes[0].edge_N[a]) * inv;
        } else {
            int cnt = 0;
            for (int a = 0; a < A; ++a) cnt += nodes[0].legal[a];
            float u = cnt > 0 ? (1.0f / static_cast<float>(cnt)) : 0.0f;
            for (int a = 0; a < A; ++a) out_pi[a] = nodes[0].legal[a] ? u : 0.0f;
        }
    }
};

static int select_action(const float* pi, const uint8_t* legal, int A,
                         bool temp_sample, XorShift64& rng) {
    if (temp_sample) {
        float r = rng.next_f32();
        float acc = 0.0f;
        int last_legal = 0;
        for (int a = 0; a < A; ++a) {
            if (legal[a]) {
                last_legal = a;
                acc += pi[a];
                if (r <= acc) return a;
            }
        }
        return last_legal;
    } else {
        int best_a = -1;
        float best_p = -1.0f;
        for (int a = 0; a < A; ++a) {
            if (legal[a] && pi[a] > best_p) {
                best_p = pi[a];
                best_a = a;
            }
        }
        return best_a;
    }
}

struct HistItem {
    float enc[MAX_IN_PAD];
    float pi[MAX_ACTIONS];
    int8_t player;
};

static double now_ms() {
    using clock = std::chrono::steady_clock;
    static const auto t0 = clock::now();
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

int main(int argc, char** argv) {
    std::string game = "ttt";
    int iters = 4;
    int games = 10;
    int sims = 40;
    int epochs = 5;
    int batch_size = 32;
    int eval_games = 20;
    int eval_sims = 25;
    float lr = 0.01f;
    float cpuct = 1.5f;
    uint64_t seed = 42;
    bool json_out = false;
    bool trace_out = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_str = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : ""; };
        if (arg == "--game") game = next_str();
        else if (arg == "--iters") iters = std::atoi(next_str());
        else if (arg == "--games") games = std::atoi(next_str());
        else if (arg == "--sims") sims = std::atoi(next_str());
        else if (arg == "--epochs") epochs = std::atoi(next_str());
        else if (arg == "--batch") batch_size = std::atoi(next_str());
        else if (arg == "--eval-games") eval_games = std::atoi(next_str());
        else if (arg == "--eval-sims") eval_sims = std::atoi(next_str());
        else if (arg == "--lr") lr = static_cast<float>(std::atof(next_str()));
        else if (arg == "--cpuct") cpuct = static_cast<float>(std::atof(next_str()));
        else if (arg == "--seed") seed = static_cast<uint64_t>(std::strtoull(next_str(), nullptr, 10));
        else if (arg == "--json") json_out = true;
        else if (arg == "--trace") trace_out = true;
    }

    int game_id = (game == "ttt") ? 0 : 1;
    int in_dim = (game_id == 0) ? 27 : 84;
    int action_size = (game_id == 0) ? 9 : 7;
    int temp_moves = (game_id == 0) ? 4 : 10;

    XorShift64 rng(seed);
    auto net = std::make_unique<DualHeadNet>();
    net->init(in_dim, action_size, rng);

    std::vector<Sample> replay_buffer(MAX_BUFFER);
    int buf_len = 0;
    int buf_pos = 0;
    std::vector<int> indices(MAX_BUFFER);
    std::vector<HistItem> history(48);
    MCTSArena arena(std::max(sims, eval_sims) + 32);

    double selfplay_ms = 0.0;
    double train_ms = 0.0;
    int64_t total_sims = 0;
    int64_t total_samples = 0;
    float final_p_loss = 0.0f;
    float final_v_loss = 0.0f;

    double t_total_start = now_ms();

    for (int it = 0; it < iters; ++it) {
        // 1. Self-Play
        double t0 = now_ms();
        int64_t iter_sims = 0;
        for (int g = 0; g < games; ++g) {
            GameState state;
            state.reset(game_id);
            int hlen = 0;
            int move_idx = 0;

            while (!state.terminal) {
                float pi[MAX_ACTIONS] = {};
                arena.search(state, *net, rng, sims, cpuct, true, pi);
                total_sims += sims;
                iter_sims += sims;

                state.encode(history[hlen].enc);
                std::memcpy(history[hlen].pi, pi, sizeof(pi));
                history[hlen].player = state.player;
                ++hlen;

                uint8_t legal[MAX_ACTIONS];
                state.legal_mask(legal);
                int action = select_action(pi, legal, action_size, move_idx < temp_moves, rng);
                state.apply_move(action);
                ++move_idx;
            }

            int8_t w = state.winner;
            for (int h = 0; h < hlen; ++h) {
                float z = (w == 0) ? 0.0f : (w == history[h].player ? 1.0f : -1.0f);
                int slot = (buf_len < MAX_BUFFER) ? buf_len++ : buf_pos;
                if (buf_len == MAX_BUFFER && slot == buf_pos) {
                    buf_pos = (buf_pos + 1) % MAX_BUFFER;
                }
                std::memcpy(replay_buffer[slot].x, history[h].enc, sizeof(replay_buffer[slot].x));
                std::memcpy(replay_buffer[slot].pi, history[h].pi, sizeof(replay_buffer[slot].pi));
                replay_buffer[slot].z = z;
                ++total_samples;
            }
        }
        double iter_sp_ms = now_ms() - t0;
        selfplay_ms += iter_sp_ms;

        // 2. Training
        double t1 = now_ms();
        for (int i = 0; i < buf_len; ++i) indices[i] = i;
        for (int ep = 0; ep < epochs; ++ep) {
            for (int i = buf_len - 1; i > 0; --i) {
                int j = rng.next_int(i + 1);
                std::swap(indices[i], indices[j]);
            }
            float ep_p = 0.0f, ep_v = 0.0f;
            int n_batches = 0;
            for (int start = 0; start < buf_len; start += batch_size) {
                int cnt = std::min(batch_size, buf_len - start);
                float pl = 0.0f, vl = 0.0f;
                net->train_batch(replay_buffer.data(), indices.data(), start, cnt, lr, pl, vl);
                ep_p += pl;
                ep_v += vl;
                ++n_batches;
            }
            if (n_batches > 0) {
                final_p_loss = ep_p / static_cast<float>(n_batches);
                final_v_loss = ep_v / static_cast<float>(n_batches);
            }
        }
        double iter_tr_ms = now_ms() - t1;
        train_ms += iter_tr_ms;
        if (trace_out) {
            double iter_sps = iter_sp_ms > 0.0 ? (static_cast<double>(iter_sims) / (iter_sp_ms / 1000.0)) : 0.0;
            std::printf(
                "TRACE {\"iter\":%d,\"sp_ms\":%.3f,\"tr_ms\":%.3f,\"iter_ms\":%.3f,"
                "\"sims\":%lld,\"sims_per_sec\":%.1f,\"buffer\":%d,"
                "\"policy_loss\":%.4f,\"value_loss\":%.4f}\n",
                it + 1, iter_sp_ms, iter_tr_ms, iter_sp_ms + iter_tr_ms,
                static_cast<long long>(iter_sims), iter_sps, buf_len,
                final_p_loss, final_v_loss);
        }
    }

    // 3. Evaluation Arena vs Random Opponent
    double t2 = now_ms();
    int wins = 0, draws = 0, losses = 0;
    int64_t eval_sims_total = 0;
    for (int g = 0; g < eval_games; ++g) {
        int8_t az_player = (g % 2 == 0) ? 1 : -1;
        GameState state;
        state.reset(game_id);
        while (!state.terminal) {
            uint8_t legal[MAX_ACTIONS];
            state.legal_mask(legal);
            int action = 0;
            if (state.player == az_player) {
                float pi[MAX_ACTIONS] = {};
                arena.search(state, *net, rng, eval_sims, cpuct, false, pi);
                eval_sims_total += eval_sims;
                action = select_action(pi, legal, action_size, false, rng);
            } else {
                int legal_acts[MAX_ACTIONS];
                int nl = 0;
                for (int a = 0; a < action_size; ++a) {
                    if (legal[a]) legal_acts[nl++] = a;
                }
                action = legal_acts[rng.next_int(nl)];
            }
            state.apply_move(action);
        }
        if (state.winner == az_player) ++wins;
        else if (state.winner == 0) ++draws;
        else ++losses;
    }
    double eval_ms = now_ms() - t2;
    double total_ms = now_ms() - t_total_start;

    double score_pct = eval_games > 0 ? ((wins + 0.5 * draws) / eval_games * 100.0) : 0.0;
    double sims_per_sec = selfplay_ms > 0.0 ? (static_cast<double>(total_sims) / (selfplay_ms / 1000.0)) : 0.0;

    if (json_out) {
        std::printf(
            "{\"lang\":\"cpp\",\"game\":\"%s\",\"iters\":%d,\"games_per_iter\":%d,"
            "\"mcts_sims\":%d,\"train_epochs\":%d,\"batch_size\":%d,"
            "\"eval_games\":%d,\"eval_sims\":%d,"
            "\"selfplay_ms\":%.3f,\"train_ms\":%.3f,\"eval_ms\":%.3f,\"total_ms\":%.3f,"
            "\"total_sims\":%lld,\"eval_sims_total\":%lld,\"total_samples\":%lld,"
            "\"sims_per_sec\":%.1f,\"final_policy_loss\":%.4f,\"final_value_loss\":%.4f,"
            "\"eval_wins\":%d,\"eval_draws\":%d,\"eval_losses\":%d,\"eval_score_pct\":%.1f}\n",
            game.c_str(), iters, games, sims, epochs, batch_size, eval_games, eval_sims,
            selfplay_ms, train_ms, eval_ms, total_ms,
            static_cast<long long>(total_sims), static_cast<long long>(eval_sims_total),
            static_cast<long long>(total_samples), sims_per_sec,
            final_p_loss, final_v_loss, wins, draws, losses, score_pct);
    } else {
        std::printf(
            "[cpp] game=%s total=%.2fms (selfplay=%.2fms, train=%.2fms, eval=%.2fms) | "
            "sims/s=%.1f | loss=(p:%.4f, v:%.4f) | vs_random=%dW/%dD/%dL (%.1f%%)\n",
            game.c_str(), total_ms, selfplay_ms, train_ms, eval_ms,
            sims_per_sec, final_p_loss, final_v_loss, wins, draws, losses, score_pct);
    }
    return 0;
}
