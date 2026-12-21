//! AlphaZeroBasic - Rust Implementation (zero external dependencies)
//! Supports Tic-Tac-Toe (3x3) and Four-in-Line / Connect-4 (6x7).
//!
//! Identical architecture across Python, C++, Rust, and x86-64 ASM:
//!   - Input: canonical board planes (27 floats padded to 28 for TTT, 84 for C4)
//!   - Shared trunk: Linear(D_in -> 64) + ReLU -> Linear(64 -> 64) + ReLU
//!   - Policy head:  Linear(64 -> A) + Masked Softmax
//!   - Value head:   Linear(64 -> 1) + tanh
//!   - Search:       MCTS with PUCT + Dirichlet(0.5) root noise
//!   - Optimizer:    Mini-batch SGD with Momentum (0.9) + L2 weight decay (1e-4)

use std::env;
use std::time::Instant;

const HIDDEN_DIM: usize = 64;
const MAX_ACTIONS: usize = 9;
const MAX_IN_PAD: usize = 84;
const MAX_CELLS: usize = 42;
const MAX_BUFFER: usize = 4096;
const MOMENTUM: f32 = 0.9;
const WEIGHT_DECAY: f32 = 1e-4;
const DIRICHLET_EPS: f32 = 0.25;

const TTT_WIN_LINES: [[usize; 3]; 8] = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
];
const C4_ROWS: i32 = 6;
const C4_COLS: i32 = 7;
const C4_DIRS: [(i32, i32); 4] = [(0, 1), (1, 0), (1, 1), (1, -1)];

// =============================================================================
// Deterministic PRNG (xorshift64*) - identical across all 4 languages
// =============================================================================
struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed != 0 {
                seed
            } else {
                0x9E37_79B9_7F4A_7C15
            },
        }
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline(always)]
    fn next_f32(&mut self) -> f32 {
        (((self.next_u64() >> 40) as f32) + 0.5) * (1.0 / 16_777_216.0)
    }

    #[inline(always)]
    fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32();
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (6.283_185_307_179_586_f32 * u2).cos()
    }

    #[inline(always)]
    fn next_usize(&mut self, n: usize) -> usize {
        (self.next_u64() % (n as u64)) as usize
    }

    fn dirichlet_half(&mut self, legal: &[u8; MAX_ACTIONS], action_size: usize, out: &mut [f32; MAX_ACTIONS]) {
        let mut total = 0.0_f32;
        for i in 0..action_size {
            if legal[i] != 0 {
                let z = self.next_normal();
                let g = 0.5 * z * z + 1e-6;
                out[i] = g;
                total += g;
            } else {
                out[i] = 0.0;
            }
        }
        if total > 0.0 {
            let inv = 1.0 / total;
            for i in 0..action_size {
                out[i] *= inv;
            }
        }
    }
}

// =============================================================================
// GameState: Tic-Tac-Toe (game_id=0) & Four-in-Line / Connect-4 (game_id=1)
// =============================================================================
#[derive(Clone, Copy)]
struct GameState {
    cells: [i8; MAX_CELLS],
    game_id: u8,
    player: i8,
    moves: u8,
    terminal: bool,
    winner: i8,
}

impl GameState {
    fn new(game_id: u8) -> Self {
        Self {
            cells: [0; MAX_CELLS],
            game_id,
            player: 1,
            moves: 0,
            terminal: false,
            winner: 0,
        }
    }

    #[inline(always)]
    fn action_size(&self) -> usize {
        if self.game_id == 0 { 9 } else { 7 }
    }

    #[inline(always)]
    fn legal_mask(&self, out: &mut [u8; MAX_ACTIONS]) {
        if self.game_id == 0 {
            for i in 0..9 {
                out[i] = if self.cells[i] == 0 { 1 } else { 0 };
            }
        } else {
            for c in 0..7 {
                out[c] = if self.cells[c] == 0 { 1 } else { 0 };
            }
        }
    }

    fn apply_move(&mut self, action: usize) {
        let p = self.player;
        if self.game_id == 0 {
            self.cells[action] = p;
            self.moves += 1;
            for line in &TTT_WIN_LINES {
                if self.cells[line[0]] == p && self.cells[line[1]] == p && self.cells[line[2]] == p {
                    self.terminal = true;
                    self.winner = p;
                    self.player = -p;
                    return;
                }
            }
            if self.moves == 9 {
                self.terminal = true;
                self.winner = 0;
            }
            self.player = -p;
        } else {
            let mut row: i32 = -1;
            for r in (0..C4_ROWS).rev() {
                if self.cells[(r * C4_COLS + action as i32) as usize] == 0 {
                    row = r;
                    break;
                }
            }
            self.cells[(row * C4_COLS + action as i32) as usize] = p;
            self.moves += 1;
            for &(dr, dc) in &C4_DIRS {
                let mut cnt = 1;
                let (mut rr, mut cc) = (row + dr, action as i32 + dc);
                while rr >= 0
                    && rr < C4_ROWS
                    && cc >= 0
                    && cc < C4_COLS
                    && self.cells[(rr * C4_COLS + cc) as usize] == p
                {
                    cnt += 1;
                    rr += dr;
                    cc += dc;
                }
                rr = row - dr;
                cc = action as i32 - dc;
                while rr >= 0
                    && rr < C4_ROWS
                    && cc >= 0
                    && cc < C4_COLS
                    && self.cells[(rr * C4_COLS + cc) as usize] == p
                {
                    cnt += 1;
                    rr -= dr;
                    cc -= dc;
                }
                if cnt >= 4 {
                    self.terminal = true;
                    self.winner = p;
                    self.player = -p;
                    return;
                }
            }
            if self.moves == 42 {
                self.terminal = true;
                self.winner = 0;
            }
            self.player = -p;
        }
    }

    fn encode(&self, out: &mut [f32; MAX_IN_PAD]) {
        let p = self.player;
        let opp = -p;
        if self.game_id == 0 {
            out[..28].fill(0.0);
            for i in 0..9 {
                let v = self.cells[i];
                if v == p {
                    out[i] = 1.0;
                } else if v == opp {
                    out[9 + i] = 1.0;
                } else {
                    out[18 + i] = 1.0;
                }
            }
        } else {
            out[..84].fill(0.0);
            for i in 0..42 {
                let v = self.cells[i];
                if v == p {
                    out[i] = 1.0;
                } else if v == opp {
                    out[42 + i] = 1.0;
                }
            }
        }
    }
}

// =============================================================================
// Dual-Head AlphaZero Neural Network
// =============================================================================
#[derive(Clone, Copy)]
struct Sample {
    x: [f32; MAX_IN_PAD],
    pi: [f32; MAX_ACTIONS],
    z: f32,
}

impl Default for Sample {
    fn default() -> Self {
        Self {
            x: [0.0; MAX_IN_PAD],
            pi: [0.0; MAX_ACTIONS],
            z: 0.0,
        }
    }
}

struct DualHeadNet {
    in_pad: usize,
    action_size: usize,

    w1: Vec<f32>,
    b1: [f32; HIDDEN_DIM],
    w2: Vec<f32>,
    b2: [f32; HIDDEN_DIM],
    wp: Vec<f32>,
    bp: [f32; MAX_ACTIONS],
    wv: [f32; HIDDEN_DIM],
    bv: f32,

    vw1: Vec<f32>,
    vb1: [f32; HIDDEN_DIM],
    vw2: Vec<f32>,
    vb2: [f32; HIDDEN_DIM],
    vwp: Vec<f32>,
    vbp: [f32; MAX_ACTIONS],
    vwv: [f32; HIDDEN_DIM],
    vbv: f32,

    gw1: Vec<f32>,
    gb1: [f32; HIDDEN_DIM],
    gw2: Vec<f32>,
    gb2: [f32; HIDDEN_DIM],
    gwp: Vec<f32>,
    gbp: [f32; MAX_ACTIONS],
    gwv: [f32; HIDDEN_DIM],
    gbv: f32,
}

impl DualHeadNet {
    fn new(in_dim: usize, action_size: usize, rng: &mut XorShift64) -> Self {
        let in_pad = (in_dim + 3) & !3;
        let mut net = Self {
            in_pad,
            action_size,
            w1: vec![0.0; HIDDEN_DIM * in_pad],
            b1: [0.0; HIDDEN_DIM],
            w2: vec![0.0; HIDDEN_DIM * HIDDEN_DIM],
            b2: [0.0; HIDDEN_DIM],
            wp: vec![0.0; action_size * HIDDEN_DIM],
            bp: [0.0; MAX_ACTIONS],
            wv: [0.0; HIDDEN_DIM],
            bv: 0.0,

            vw1: vec![0.0; HIDDEN_DIM * in_pad],
            vb1: [0.0; HIDDEN_DIM],
            vw2: vec![0.0; HIDDEN_DIM * HIDDEN_DIM],
            vb2: [0.0; HIDDEN_DIM],
            vwp: vec![0.0; action_size * HIDDEN_DIM],
            vbp: [0.0; MAX_ACTIONS],
            vwv: [0.0; HIDDEN_DIM],
            vbv: 0.0,

            gw1: vec![0.0; HIDDEN_DIM * in_pad],
            gb1: [0.0; HIDDEN_DIM],
            gw2: vec![0.0; HIDDEN_DIM * HIDDEN_DIM],
            gb2: [0.0; HIDDEN_DIM],
            gwp: vec![0.0; action_size * HIDDEN_DIM],
            gbp: [0.0; MAX_ACTIONS],
            gwv: [0.0; HIDDEN_DIM],
            gbv: 0.0,
        };

        let s1 = (2.0_f32 / in_dim as f32).sqrt();
        let s2 = (2.0_f32 / HIDDEN_DIM as f32).sqrt();
        let sp = (1.0_f32 / HIDDEN_DIM as f32).sqrt();
        let sv = (1.0_f32 / HIDDEN_DIM as f32).sqrt();

        for j in 0..HIDDEN_DIM {
            let base = j * in_pad;
            for i in 0..in_dim {
                net.w1[base + i] = rng.next_normal() * s1;
            }
        }
        for j in 0..HIDDEN_DIM {
            let base = j * HIDDEN_DIM;
            for i in 0..HIDDEN_DIM {
                net.w2[base + i] = rng.next_normal() * s2;
            }
        }
        for k in 0..action_size {
            let base = k * HIDDEN_DIM;
            for i in 0..HIDDEN_DIM {
                net.wp[base + i] = rng.next_normal() * sp;
            }
        }
        for i in 0..HIDDEN_DIM {
            net.wv[i] = rng.next_normal() * sv;
        }
        net
    }

    #[inline(always)]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b.iter()).fold(0.0_f32, |acc, (&x, &y)| acc + x * y)
    }

    fn forward_infer(
        &self,
        x: &[f32; MAX_IN_PAD],
        legal: &[u8; MAX_ACTIONS],
        priors: &mut [f32; MAX_ACTIONS],
    ) -> f32 {
        let in_pad = self.in_pad;
        let x_slice = &x[..in_pad];
        let mut h1 = [0.0_f32; HIDDEN_DIM];
        let mut h2 = [0.0_f32; HIDDEN_DIM];
        let mut logits = [0.0_f32; MAX_ACTIONS];

        for j in 0..HIDDEN_DIM {
            let row = &self.w1[j * in_pad..(j + 1) * in_pad];
            let s = self.b1[j] + Self::dot(row, x_slice);
            h1[j] = if s > 0.0 { s } else { 0.0 };
        }

        for j in 0..HIDDEN_DIM {
            let row = &self.w2[j * HIDDEN_DIM..(j + 1) * HIDDEN_DIM];
            let s = self.b2[j] + Self::dot(row, &h1);
            h2[j] = if s > 0.0 { s } else { 0.0 };
        }

        let mut max_l = -1e30_f32;
        for k in 0..self.action_size {
            if legal[k] != 0 {
                let row = &self.wp[k * HIDDEN_DIM..(k + 1) * HIDDEN_DIM];
                let s = self.bp[k] + Self::dot(row, &h2);
                logits[k] = s;
                if s > max_l {
                    max_l = s;
                }
            } else {
                logits[k] = -1e30;
            }
        }

        let mut sum_e = 0.0_f32;
        for k in 0..self.action_size {
            if legal[k] != 0 {
                let e = (logits[k] - max_l).exp();
                priors[k] = e;
                sum_e += e;
            } else {
                priors[k] = 0.0;
            }
        }
        if sum_e > 0.0 {
            let inv = 1.0 / sum_e;
            for k in 0..self.action_size {
                priors[k] *= inv;
            }
        }

        let vs = self.bv + Self::dot(&self.wv, &h2);
        vs.tanh()
    }

    fn train_batch(
        &mut self,
        buffer: &[Sample],
        indices: &[usize],
        start: usize,
        count: usize,
        lr: f32,
    ) -> (f32, f32) {
        let inv_b = 1.0 / (count as f32);
        let in_pad = self.in_pad;
        let a_size = self.action_size;

        self.gw1.fill(0.0);
        self.gb1.fill(0.0);
        self.gw2.fill(0.0);
        self.gb2.fill(0.0);
        self.gwp.fill(0.0);
        self.gbp.fill(0.0);
        self.gwv.fill(0.0);
        self.gbv = 0.0;

        let mut p_loss_sum = 0.0_f32;
        let mut v_loss_sum = 0.0_f32;

        let mut h1 = [0.0_f32; HIDDEN_DIM];
        let mut h2 = [0.0_f32; HIDDEN_DIM];
        let mut dh2 = [0.0_f32; HIDDEN_DIM];
        let mut dh1 = [0.0_f32; HIDDEN_DIM];
        let mut logits = [0.0_f32; MAX_ACTIONS];
        let mut probs = [0.0_f32; MAX_ACTIONS];
        let mut d_logits = [0.0_f32; MAX_ACTIONS];

        for b in 0..count {
            let smp = &buffer[indices[start + b]];
            let x_slice = &smp.x[..in_pad];

            for j in 0..HIDDEN_DIM {
                let row = &self.w1[j * in_pad..(j + 1) * in_pad];
                let s = self.b1[j] + Self::dot(row, x_slice);
                h1[j] = if s > 0.0 { s } else { 0.0 };
            }
            for j in 0..HIDDEN_DIM {
                let row = &self.w2[j * HIDDEN_DIM..(j + 1) * HIDDEN_DIM];
                let s = self.b2[j] + Self::dot(row, &h1);
                h2[j] = if s > 0.0 { s } else { 0.0 };
            }

            let mut max_l = -1e30_f32;
            for k in 0..a_size {
                let row = &self.wp[k * HIDDEN_DIM..(k + 1) * HIDDEN_DIM];
                let s = self.bp[k] + Self::dot(row, &h2);
                logits[k] = s;
                if s > max_l {
                    max_l = s;
                }
            }
            let mut sum_e = 0.0_f32;
            for k in 0..a_size {
                let e = (logits[k] - max_l).exp();
                probs[k] = e;
                sum_e += e;
            }
            let inv_e = 1.0 / sum_e;
            for k in 0..a_size {
                probs[k] *= inv_e;
                if smp.pi[k] > 0.0 {
                    p_loss_sum -= smp.pi[k] * (probs[k] + 1e-7).ln();
                }
                d_logits[k] = (probs[k] - smp.pi[k]) * inv_b;
            }

            let vs = self.bv + Self::dot(&self.wv, &h2);
            let v = vs.tanh();
            let diff = v - smp.z;
            v_loss_sum += diff * diff;
            let d_vraw = 2.0 * diff * (1.0 - v * v) * inv_b;

            self.gbv += d_vraw;
            for i in 0..HIDDEN_DIM {
                self.gwv[i] += d_vraw * h2[i];
                dh2[i] = d_vraw * self.wv[i];
            }
            for k in 0..a_size {
                let dl = d_logits[k];
                self.gbp[k] += dl;
                let base = k * HIDDEN_DIM;
                let g_row = &mut self.gwp[base..base + HIDDEN_DIM];
                let w_row = &self.wp[base..base + HIDDEN_DIM];
                for i in 0..HIDDEN_DIM {
                    g_row[i] += dl * h2[i];
                    dh2[i] += dl * w_row[i];
                }
            }

            dh1.fill(0.0);
            for j in 0..HIDDEN_DIM {
                if h2[j] <= 0.0 {
                    continue;
                }
                let dj = dh2[j];
                self.gb2[j] += dj;
                let base = j * HIDDEN_DIM;
                let g_row = &mut self.gw2[base..base + HIDDEN_DIM];
                let w_row = &self.w2[base..base + HIDDEN_DIM];
                for i in 0..HIDDEN_DIM {
                    g_row[i] += dj * h1[i];
                    dh1[i] += dj * w_row[i];
                }
            }

            for j in 0..HIDDEN_DIM {
                if h1[j] <= 0.0 {
                    continue;
                }
                let dj = dh1[j];
                self.gb1[j] += dj;
                let base = j * in_pad;
                let g_row = &mut self.gw1[base..base + in_pad];
                for i in 0..in_pad {
                    g_row[i] += dj * x_slice[i];
                }
            }
        }

        // SGD + Momentum + L2 weight decay
        for i in 0..self.w1.len() {
            let vel = MOMENTUM * self.vw1[i] + self.gw1[i] + WEIGHT_DECAY * self.w1[i];
            self.vw1[i] = vel;
            self.w1[i] -= lr * vel;
        }
        for i in 0..HIDDEN_DIM {
            let vel = MOMENTUM * self.vb1[i] + self.gb1[i];
            self.vb1[i] = vel;
            self.b1[i] -= lr * vel;
        }
        for i in 0..self.w2.len() {
            let vel = MOMENTUM * self.vw2[i] + self.gw2[i] + WEIGHT_DECAY * self.w2[i];
            self.vw2[i] = vel;
            self.w2[i] -= lr * vel;
        }
        for i in 0..HIDDEN_DIM {
            let vel = MOMENTUM * self.vb2[i] + self.gb2[i];
            self.vb2[i] = vel;
            self.b2[i] -= lr * vel;
        }
        for i in 0..self.wp.len() {
            let vel = MOMENTUM * self.vwp[i] + self.gwp[i] + WEIGHT_DECAY * self.wp[i];
            self.vwp[i] = vel;
            self.wp[i] -= lr * vel;
        }
        for i in 0..a_size {
            let vel = MOMENTUM * self.vbp[i] + self.gbp[i];
            self.vbp[i] = vel;
            self.bp[i] -= lr * vel;
        }
        for i in 0..HIDDEN_DIM {
            let vel = MOMENTUM * self.vwv[i] + self.gwv[i] + WEIGHT_DECAY * self.wv[i];
            self.vwv[i] = vel;
            self.wv[i] -= lr * vel;
        }
        self.vbv = MOMENTUM * self.vbv + self.gbv;
        self.bv -= lr * self.vbv;

        (p_loss_sum * inv_b, v_loss_sum * inv_b)
    }
}

// =============================================================================
// MCTS with PUCT + Dirichlet(0.5) root noise
// =============================================================================
#[derive(Clone, Copy)]
struct MCTSNode {
    state: GameState,
    children: [i32; MAX_ACTIONS],
    edge_p: [f32; MAX_ACTIONS],
    edge_n: [i32; MAX_ACTIONS],
    edge_w: [f32; MAX_ACTIONS],
    total_n: i32,
    legal: [u8; MAX_ACTIONS],
    expanded: bool,
}

impl MCTSNode {
    fn empty() -> Self {
        Self {
            state: GameState::new(0),
            children: [-1; MAX_ACTIONS],
            edge_p: [0.0; MAX_ACTIONS],
            edge_n: [0; MAX_ACTIONS],
            edge_w: [0.0; MAX_ACTIONS],
            total_n: 0,
            legal: [0; MAX_ACTIONS],
            expanded: false,
        }
    }

    fn init(&mut self, st: GameState) {
        self.state = st;
        let a_size = st.action_size();
        for i in 0..a_size {
            self.children[i] = -1;
            self.edge_p[i] = 0.0;
            self.edge_n[i] = 0;
            self.edge_w[i] = 0.0;
        }
        self.total_n = 0;
        st.legal_mask(&mut self.legal);
        self.expanded = false;
    }
}

struct MCTSArena {
    nodes: Vec<MCTSNode>,
    count: usize,
}

impl MCTSArena {
    fn new(capacity: usize) -> Self {
        Self {
            nodes: vec![MCTSNode::empty(); capacity],
            count: 0,
        }
    }

    fn search(
        &mut self,
        root_state: GameState,
        net: &DualHeadNet,
        rng: &mut XorShift64,
        num_sims: usize,
        c_puct: f32,
        add_noise: bool,
        out_pi: &mut [f32; MAX_ACTIONS],
    ) {
        let a_size = root_state.action_size();
        if self.nodes.len() < num_sims + 16 {
            self.nodes.resize(num_sims + 16, MCTSNode::empty());
        }
        self.count = 1;
        self.nodes[0].init(root_state);

        let mut enc = [0.0_f32; MAX_IN_PAD];

        if !self.nodes[0].state.terminal {
            self.nodes[0].state.encode(&mut enc);
            let legal = self.nodes[0].legal;
            net.forward_infer(&enc, &legal, &mut self.nodes[0].edge_p);
            if add_noise {
                let mut noise = [0.0_f32; MAX_ACTIONS];
                rng.dirichlet_half(&legal, a_size, &mut noise);
                for a in 0..a_size {
                    if legal[a] != 0 {
                        self.nodes[0].edge_p[a] =
                            (1.0 - DIRICHLET_EPS) * self.nodes[0].edge_p[a] + DIRICHLET_EPS * noise[a];
                    }
                }
            }
            self.nodes[0].expanded = true;
        }

        let mut path_node = [0usize; 64];
        let mut path_act = [0usize; 64];

        for _ in 0..num_sims {
            let mut curr = 0usize;
            let mut plen = 0usize;

            while self.nodes[curr].expanded && !self.nodes[curr].state.terminal {
                let best_a = {
                    let nd = &self.nodes[curr];
                    let sqrt_n = if nd.total_n > 0 {
                        (nd.total_n as f32).sqrt()
                    } else {
                        1.0
                    };
                    let mut ba = 0usize;
                    let mut best_score = -1e30_f32;
                    for a in 0..a_size {
                        if nd.legal[a] == 0 {
                            continue;
                        }
                        let na = nd.edge_n[a];
                        let q = if na > 0 {
                            nd.edge_w[a] / (na as f32)
                        } else {
                            0.0
                        };
                        let u = c_puct * nd.edge_p[a] * sqrt_n / ((1 + na) as f32);
                        let score = q + u;
                        if score > best_score {
                            best_score = score;
                            ba = a;
                        }
                    }
                    ba
                };

                path_node[plen] = curr;
                path_act[plen] = best_a;
                plen += 1;

                let child = self.nodes[curr].children[best_a];
                if child == -1 {
                    let new_idx = self.count;
                    self.count += 1;
                    let mut cst = self.nodes[curr].state;
                    cst.apply_move(best_a);
                    self.nodes[new_idx].init(cst);
                    self.nodes[curr].children[best_a] = new_idx as i32;
                    curr = new_idx;
                } else {
                    curr = child as usize;
                }
            }

            let mut val: f32;
            if self.nodes[curr].state.terminal {
                let w = self.nodes[curr].state.winner;
                if w == 0 {
                    val = 0.0;
                } else if w == self.nodes[curr].state.player {
                    val = 1.0;
                } else {
                    val = -1.0;
                }
            } else {
                self.nodes[curr].state.encode(&mut enc);
                let legal = self.nodes[curr].legal;
                val = net.forward_infer(&enc, &legal, &mut self.nodes[curr].edge_p);
                self.nodes[curr].expanded = true;
            }

            for k in (0..plen).rev() {
                val = -val;
                let pn = &mut self.nodes[path_node[k]];
                let act = path_act[k];
                pn.edge_n[act] += 1;
                pn.edge_w[act] += val;
                pn.total_n += 1;
            }
        }

        let mut total = 0i32;
        for a in 0..a_size {
            total += self.nodes[0].edge_n[a];
        }
        if total > 0 {
            let inv = 1.0 / (total as f32);
            for a in 0..a_size {
                out_pi[a] = (self.nodes[0].edge_n[a] as f32) * inv;
            }
        } else {
            let mut cnt = 0;
            for a in 0..a_size {
                cnt += self.nodes[0].legal[a] as usize;
            }
            let u = if cnt > 0 { 1.0 / (cnt as f32) } else { 0.0 };
            for a in 0..a_size {
                out_pi[a] = if self.nodes[0].legal[a] != 0 { u } else { 0.0 };
            }
        }
    }
}

fn select_action(
    pi: &[f32; MAX_ACTIONS],
    legal: &[u8; MAX_ACTIONS],
    a_size: usize,
    temp_sample: bool,
    rng: &mut XorShift64,
) -> usize {
    if temp_sample {
        let r = rng.next_f32();
        let mut acc = 0.0_f32;
        let mut last_legal = 0usize;
        for a in 0..a_size {
            if legal[a] != 0 {
                last_legal = a;
                acc += pi[a];
                if r <= acc {
                    return a;
                }
            }
        }
        last_legal
    } else {
        let mut best_a = 0usize;
        let mut best_p = -1.0_f32;
        for a in 0..a_size {
            if legal[a] != 0 && pi[a] > best_p {
                best_p = pi[a];
                best_a = a;
            }
        }
        best_a
    }
}

#[derive(Clone, Copy)]
struct HistItem {
    enc: [f32; MAX_IN_PAD],
    pi: [f32; MAX_ACTIONS],
    player: i8,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut game = String::from("ttt");
    let mut iters: usize = 4;
    let mut games: usize = 10;
    let mut sims: usize = 40;
    let mut epochs: usize = 5;
    let mut batch_size: usize = 32;
    let mut eval_games: usize = 20;
    let mut eval_sims: usize = 25;
    let mut lr: f32 = 0.01;
    let mut cpuct: f32 = 1.5;
    let mut seed: u64 = 42;
    let mut json_out = false;
    let mut trace_out = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--game" => { i += 1; game = args[i].clone(); }
            "--iters" => { i += 1; iters = args[i].parse().unwrap(); }
            "--games" => { i += 1; games = args[i].parse().unwrap(); }
            "--sims" => { i += 1; sims = args[i].parse().unwrap(); }
            "--epochs" => { i += 1; epochs = args[i].parse().unwrap(); }
            "--batch" => { i += 1; batch_size = args[i].parse().unwrap(); }
            "--eval-games" => { i += 1; eval_games = args[i].parse().unwrap(); }
            "--eval-sims" => { i += 1; eval_sims = args[i].parse().unwrap(); }
            "--lr" => { i += 1; lr = args[i].parse().unwrap(); }
            "--cpuct" => { i += 1; cpuct = args[i].parse().unwrap(); }
            "--seed" => { i += 1; seed = args[i].parse().unwrap(); }
            "--json" => { json_out = true; }
            "--trace" => { trace_out = true; }
            _ => {}
        }
        i += 1;
    }

    let game_id: u8 = if game == "ttt" { 0 } else { 1 };
    let in_dim: usize = if game_id == 0 { 27 } else { 84 };
    let action_size: usize = if game_id == 0 { 9 } else { 7 };
    let temp_moves: usize = if game_id == 0 { 4 } else { 10 };

    let mut rng = XorShift64::new(seed);
    let mut net = DualHeadNet::new(in_dim, action_size, &mut rng);

    let mut replay_buffer = vec![Sample::default(); MAX_BUFFER];
    let mut buf_len: usize = 0;
    let mut buf_pos: usize = 0;
    let mut indices = vec![0usize; MAX_BUFFER];
    let mut history = vec![
        HistItem {
            enc: [0.0; MAX_IN_PAD],
            pi: [0.0; MAX_ACTIONS],
            player: 0,
        };
        48
    ];
    let mut arena = MCTSArena::new(sims.max(eval_sims) + 32);

    let mut selfplay_ms = 0.0_f64;
    let mut train_ms = 0.0_f64;
    let mut total_sims: u64 = 0;
    let mut total_samples: u64 = 0;
    let mut final_p_loss = 0.0_f32;
    let mut final_v_loss = 0.0_f32;

    let t_total_start = Instant::now();

    for it in 0..iters {
        // 1. Self-Play
        let t0 = Instant::now();
        let mut iter_sims: u64 = 0;
        for _ in 0..games {
            let mut state = GameState::new(game_id);
            let mut hlen = 0usize;
            let mut move_idx = 0usize;

            while !state.terminal {
                let mut pi = [0.0_f32; MAX_ACTIONS];
                arena.search(state, &net, &mut rng, sims, cpuct, true, &mut pi);
                total_sims += sims as u64;
                iter_sims += sims as u64;

                state.encode(&mut history[hlen].enc);
                history[hlen].pi = pi;
                history[hlen].player = state.player;
                hlen += 1;

                let mut legal = [0u8; MAX_ACTIONS];
                state.legal_mask(&mut legal);
                let action = select_action(&pi, &legal, action_size, move_idx < temp_moves, &mut rng);
                state.apply_move(action);
                move_idx += 1;
            }

            let w = state.winner;
            for h in 0..hlen {
                let z = if w == 0 {
                    0.0
                } else if w == history[h].player {
                    1.0
                } else {
                    -1.0
                };
                let slot = if buf_len < MAX_BUFFER {
                    let s = buf_len;
                    buf_len += 1;
                    s
                } else {
                    let s = buf_pos;
                    buf_pos = (buf_pos + 1) % MAX_BUFFER;
                    s
                };
                replay_buffer[slot].x = history[h].enc;
                replay_buffer[slot].pi = history[h].pi;
                replay_buffer[slot].z = z;
                total_samples += 1;
            }
        }
        let iter_sp_ms = t0.elapsed().as_secs_f64() * 1000.0;
        selfplay_ms += iter_sp_ms;

        // 2. Training
        let t1 = Instant::now();
        for idx in 0..buf_len {
            indices[idx] = idx;
        }
        for _ in 0..epochs {
            for k in (1..buf_len).rev() {
                let j = rng.next_usize(k + 1);
                indices.swap(k, j);
            }
            let mut ep_p = 0.0_f32;
            let mut ep_v = 0.0_f32;
            let mut n_batches = 0usize;
            let mut start = 0usize;
            while start < buf_len {
                let cnt = batch_size.min(buf_len - start);
                let (pl, vl) = net.train_batch(&replay_buffer, &indices, start, cnt, lr);
                ep_p += pl;
                ep_v += vl;
                n_batches += 1;
                start += batch_size;
            }
            if n_batches > 0 {
                final_p_loss = ep_p / (n_batches as f32);
                final_v_loss = ep_v / (n_batches as f32);
            }
        }
        let iter_tr_ms = t1.elapsed().as_secs_f64() * 1000.0;
        train_ms += iter_tr_ms;
        if trace_out {
            let iter_sps = if iter_sp_ms > 0.0 {
                (iter_sims as f64) / (iter_sp_ms / 1000.0)
            } else {
                0.0
            };
            println!(
                "TRACE {{\"iter\":{},\"sp_ms\":{:.3},\"tr_ms\":{:.3},\"iter_ms\":{:.3},\
                 \"sims\":{},\"sims_per_sec\":{:.1},\"buffer\":{},\
                 \"policy_loss\":{:.4},\"value_loss\":{:.4}}}",
                it + 1, iter_sp_ms, iter_tr_ms, iter_sp_ms + iter_tr_ms,
                iter_sims, iter_sps, buf_len, final_p_loss, final_v_loss
            );
        }
    }

    // 3. Evaluation Arena vs Random Opponent
    let t2 = Instant::now();
    let mut wins = 0usize;
    let mut draws = 0usize;
    let mut losses = 0usize;
    let mut eval_sims_total: u64 = 0;

    for g in 0..eval_games {
        let az_player: i8 = if g % 2 == 0 { 1 } else { -1 };
        let mut state = GameState::new(game_id);
        while !state.terminal {
            let mut legal = [0u8; MAX_ACTIONS];
            state.legal_mask(&mut legal);
            let action = if state.player == az_player {
                let mut pi = [0.0_f32; MAX_ACTIONS];
                arena.search(state, &net, &mut rng, eval_sims, cpuct, false, &mut pi);
                eval_sims_total += eval_sims as u64;
                select_action(&pi, &legal, action_size, false, &mut rng)
            } else {
                let mut legal_acts = [0usize; MAX_ACTIONS];
                let mut nl = 0usize;
                for a in 0..action_size {
                    if legal[a] != 0 {
                        legal_acts[nl] = a;
                        nl += 1;
                    }
                }
                legal_acts[rng.next_usize(nl)]
            };
            state.apply_move(action);
        }
        if state.winner == az_player {
            wins += 1;
        } else if state.winner == 0 {
            draws += 1;
        } else {
            losses += 1;
        }
    }
    let eval_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;

    let score_pct = if eval_games > 0 {
        ((wins as f64) + 0.5 * (draws as f64)) / (eval_games as f64) * 100.0
    } else {
        0.0
    };
    let sims_per_sec = if selfplay_ms > 0.0 {
        (total_sims as f64) / (selfplay_ms / 1000.0)
    } else {
        0.0
    };

    if json_out {
        println!(
            "{{\"lang\":\"rust\",\"game\":\"{}\",\"iters\":{},\"games_per_iter\":{},\
             \"mcts_sims\":{},\"train_epochs\":{},\"batch_size\":{},\
             \"eval_games\":{},\"eval_sims\":{},\
             \"selfplay_ms\":{:.3},\"train_ms\":{:.3},\"eval_ms\":{:.3},\"total_ms\":{:.3},\
             \"total_sims\":{},\"eval_sims_total\":{},\"total_samples\":{},\
             \"sims_per_sec\":{:.1},\"final_policy_loss\":{:.4},\"final_value_loss\":{:.4},\
             \"eval_wins\":{},\"eval_draws\":{},\"eval_losses\":{},\"eval_score_pct\":{:.1}}}",
            game, iters, games, sims, epochs, batch_size, eval_games, eval_sims,
            selfplay_ms, train_ms, eval_ms, total_ms,
            total_sims, eval_sims_total, total_samples, sims_per_sec,
            final_p_loss, final_v_loss, wins, draws, losses, score_pct
        );
    } else {
        println!(
            "[rust] game={} total={:.2}ms (selfplay={:.2}ms, train={:.2}ms, eval={:.2}ms) | \
             sims/s={:.1} | loss=(p:{:.4}, v:{:.4}) | vs_random={}W/{}D/{}L ({:.1}%)",
            game, total_ms, selfplay_ms, train_ms, eval_ms,
            sims_per_sec, final_p_loss, final_v_loss, wins, draws, losses, score_pct
        );
    }
}
