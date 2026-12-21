#!/usr/bin/env python3
"""
AlphaZeroBasic - Python implementation (Pure Python & NumPy backends)
Supports Tic-Tac-Toe (3x3) and Four-in-Line / Connect-4 (6x7).

Architecture (identical across Python, C++, Rust, and x86-64 ASM):
  - Input: canonical board planes (27 floats for TTT, 84 floats for C4)
  - Shared trunk: Linear(D_in -> 64) + ReLU -> Linear(64 -> 64) + ReLU
  - Policy head:  Linear(64 -> A) + Masked Softmax
  - Value head:   Linear(64 -> 1) + tanh
  - Search:       MCTS with PUCT + Dirichlet(0.5) root noise
  - Optimizer:    Mini-batch SGD with Momentum (0.9) + L2 weight decay (1e-4)
"""

import argparse
import json
import math
import time
from typing import List, Tuple, Optional

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

HIDDEN_DIM = 64
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
DIRICHLET_EPS = 0.25
MAX_BUFFER = 4096

TTT_WIN_LINES = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),
    (0, 3, 6), (1, 4, 7), (2, 5, 8),
    (0, 4, 8), (2, 4, 6),
)

C4_ROWS = 6
C4_COLS = 7
C4_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


# =============================================================================
# Deterministic PRNG (xorshift64*) - identical across all 4 languages
# =============================================================================
class XorShift64:
    MASK64 = 0xFFFFFFFFFFFFFFFF
    MULT = 0x2545F4914F6CDD1D

    def __init__(self, seed: int = 42):
        self.state = (seed & self.MASK64) if seed != 0 else 0x9E3779B97F4A7C15

    def next_u64(self) -> int:
        x = self.state
        x ^= (x >> 12) & self.MASK64
        x ^= (x << 25) & self.MASK64
        x ^= (x >> 27) & self.MASK64
        self.state = x
        return (x * self.MULT) & self.MASK64

    def next_f32(self) -> float:
        # Uniform in (0, 1) with 24-bit mantissa, never exactly 0.0 or 1.0
        return ((self.next_u64() >> 40) + 0.5) * (1.0 / 16777216.0)

    def next_normal(self) -> float:
        u1 = self.next_f32()
        u2 = self.next_f32()
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(6.283185307179586 * u2)

    def next_int(self, n: int) -> int:
        return self.next_u64() % n

    def dirichlet_half(self, legal: List[int]) -> List[float]:
        """Exact Dirichlet(alpha=0.5) via Gamma(0.5, 1) = 0.5 * Z^2."""
        out = [0.0] * len(legal)
        total = 0.0
        for i, is_leg in enumerate(legal):
            if is_leg:
                z = self.next_normal()
                g = 0.5 * z * z + 1e-6
                out[i] = g
                total += g
        if total > 0.0:
            inv = 1.0 / total
            for i in range(len(legal)):
                out[i] *= inv
        return out


# =============================================================================
# Games: Tic-Tac-Toe (game_id=0) and Four-in-Line / Connect-4 (game_id=1)
# =============================================================================
class GameState:
    __slots__ = ("game_id", "cells", "player", "moves", "terminal", "winner")

    def __init__(self, game_id: int, cells: Optional[List[int]] = None,
                 player: int = 1, moves: int = 0, terminal: bool = False, winner: int = 0):
        self.game_id = game_id
        if cells is None:
            self.cells = [0] * (9 if game_id == 0 else 42)
        else:
            self.cells = cells
        self.player = player
        self.moves = moves
        self.terminal = terminal
        self.winner = winner

    def clone(self) -> "GameState":
        return GameState(self.game_id, self.cells[:], self.player,
                         self.moves, self.terminal, self.winner)

    @property
    def action_size(self) -> int:
        return 9 if self.game_id == 0 else 7

    @property
    def input_dim(self) -> int:
        return 27 if self.game_id == 0 else 84

    def legal_mask(self) -> List[int]:
        c = self.cells
        if self.game_id == 0:
            return [1 if c[i] == 0 else 0 for i in range(9)]
        else:
            return [1 if c[col] == 0 else 0 for col in range(7)]

    def apply_move(self, action: int) -> None:
        p = self.player
        c = self.cells
        if self.game_id == 0:
            c[action] = p
            self.moves += 1
            for a, b, d in TTT_WIN_LINES:
                if c[a] == p and c[b] == p and c[d] == p:
                    self.terminal = True
                    self.winner = p
                    self.player = -p
                    return
            if self.moves == 9:
                self.terminal = True
                self.winner = 0
            self.player = -p
        else:
            # Drop piece into lowest empty row in column `action`
            row = -1
            for r in range(C4_ROWS - 1, -1, -1):
                if c[r * C4_COLS + action] == 0:
                    row = r
                    break
            c[row * C4_COLS + action] = p
            self.moves += 1
            for dr, dc in C4_DIRS:
                cnt = 1
                rr, cc = row + dr, action + dc
                while 0 <= rr < C4_ROWS and 0 <= cc < C4_COLS and c[rr * C4_COLS + cc] == p:
                    cnt += 1
                    rr += dr
                    cc += dc
                rr, cc = row - dr, action - dc
                while 0 <= rr < C4_ROWS and 0 <= cc < C4_COLS and c[rr * C4_COLS + cc] == p:
                    cnt += 1
                    rr -= dr
                    cc -= dc
                if cnt >= 4:
                    self.terminal = True
                    self.winner = p
                    self.player = -p
                    return
            if self.moves == 42:
                self.terminal = True
                self.winner = 0
            self.player = -p

    def encode(self) -> List[float]:
        p = self.player
        opp = -p
        c = self.cells
        if self.game_id == 0:
            out = [0.0] * 28  # padded to multiple of 4 (27 active + 1 pad zero)
            for i in range(9):
                v = c[i]
                if v == p:
                    out[i] = 1.0
                elif v == opp:
                    out[9 + i] = 1.0
                else:
                    out[18 + i] = 1.0
            return out
        else:
            out = [0.0] * 84
            for i in range(42):
                v = c[i]
                if v == p:
                    out[i] = 1.0
                elif v == opp:
                    out[42 + i] = 1.0
            return out


# =============================================================================
# Dual-Head Neural Network - Pure Python Backend
# =============================================================================
class DualHeadNetPure:
    def __init__(self, in_dim: int, action_size: int, rng: XorShift64):
        self.in_dim = in_dim
        self.in_pad = (in_dim + 3) & ~3
        self.h = HIDDEN_DIM
        self.a = action_size

        s1 = math.sqrt(2.0 / in_dim)
        s2 = math.sqrt(2.0 / self.h)
        sp = math.sqrt(1.0 / self.h)
        sv = math.sqrt(1.0 / self.h)

        # Row-major weights: W1[H][in_pad], W2[H][H], Wp[A][H], Wv[H]
        self.W1 = [[rng.next_normal() * s1 if i < in_dim else 0.0 for i in range(self.in_pad)] for _ in range(self.h)]
        self.b1 = [0.0] * self.h
        self.W2 = [[rng.next_normal() * s2 for _ in range(self.h)] for _ in range(self.h)]
        self.b2 = [0.0] * self.h
        self.Wp = [[rng.next_normal() * sp for _ in range(self.h)] for _ in range(self.a)]
        self.bp = [0.0] * self.a
        self.Wv = [rng.next_normal() * sv for _ in range(self.h)]
        self.bv = 0.0

        # Momentum velocities
        self.vW1 = [[0.0] * self.in_pad for _ in range(self.h)]
        self.vb1 = [0.0] * self.h
        self.vW2 = [[0.0] * self.h for _ in range(self.h)]
        self.vb2 = [0.0] * self.h
        self.vWp = [[0.0] * self.h for _ in range(self.a)]
        self.vbp = [0.0] * self.a
        self.vWv = [0.0] * self.h
        self.vbv = 0.0

    def forward_infer(self, x: List[float], legal: List[int]) -> Tuple[List[float], float]:
        H = self.h
        in_dim = self.in_dim
        W1 = self.W1
        b1 = self.b1
        h1 = [0.0] * H
        for j in range(H):
            row = W1[j]
            s = b1[j]
            for i in range(in_dim):
                xi = x[i]
                if xi != 0.0:
                    s += row[i] * xi
            h1[j] = s if s > 0.0 else 0.0

        W2 = self.W2
        b2 = self.b2
        h2 = [0.0] * H
        for j in range(H):
            row = W2[j]
            s = b2[j]
            for i in range(H):
                s += row[i] * h1[i]
            h2[j] = s if s > 0.0 else 0.0

        A = self.a
        Wp = self.Wp
        bp = self.bp
        logits = [0.0] * A
        max_l = -1e30
        for k in range(A):
            if legal[k]:
                row = Wp[k]
                s = bp[k]
                for i in range(H):
                    s += row[i] * h2[i]
                logits[k] = s
                if s > max_l:
                    max_l = s

        priors = [0.0] * A
        sum_e = 0.0
        for k in range(A):
            if legal[k]:
                e = math.exp(logits[k] - max_l)
                priors[k] = e
                sum_e += e
        if sum_e > 0.0:
            inv = 1.0 / sum_e
            for k in range(A):
                priors[k] *= inv

        Wv = self.Wv
        vs = self.bv
        for i in range(H):
            vs += Wv[i] * h2[i]
        val = math.tanh(vs)
        return priors, val

    def train_batch(self, batch: List[Tuple[List[float], List[float], float]], lr: float) -> Tuple[float, float]:
        B = len(batch)
        inv_B = 1.0 / B
        H = self.h
        in_dim = self.in_dim
        A = self.a

        gW1 = [[0.0] * self.in_pad for _ in range(H)]
        gb1 = [0.0] * H
        gW2 = [[0.0] * H for _ in range(H)]
        gb2 = [0.0] * H
        gWp = [[0.0] * H for _ in range(A)]
        gbp = [0.0] * A
        gWv = [0.0] * H
        gbv = 0.0

        W1, b1 = self.W1, self.b1
        W2, b2 = self.W2, self.b2
        Wp, bp = self.Wp, self.bp
        Wv, bv = self.Wv, self.bv

        p_loss_sum = 0.0
        v_loss_sum = 0.0

        for x, pi, z in batch:
            # Forward
            h1 = [0.0] * H
            for j in range(H):
                row = W1[j]
                s = b1[j]
                for i in range(in_dim):
                    xi = x[i]
                    if xi != 0.0:
                        s += row[i] * xi
                h1[j] = s if s > 0.0 else 0.0

            h2 = [0.0] * H
            for j in range(H):
                row = W2[j]
                s = b2[j]
                for i in range(H):
                    s += row[i] * h1[i]
                h2[j] = s if s > 0.0 else 0.0

            logits = [0.0] * A
            max_l = -1e30
            for k in range(A):
                row = Wp[k]
                s = bp[k]
                for i in range(H):
                    s += row[i] * h2[i]
                logits[k] = s
                if s > max_l:
                    max_l = s

            probs = [0.0] * A
            sum_e = 0.0
            for k in range(A):
                e = math.exp(logits[k] - max_l)
                probs[k] = e
                sum_e += e
            inv_e = 1.0 / sum_e
            for k in range(A):
                probs[k] *= inv_e
                if pi[k] > 0.0:
                    p_loss_sum -= pi[k] * math.log(probs[k] + 1e-7)

            vs = bv
            for i in range(H):
                vs += Wv[i] * h2[i]
            v = math.tanh(vs)
            diff = v - z
            v_loss_sum += diff * diff

            # Backward
            d_logits = [(probs[k] - pi[k]) * inv_B for k in range(A)]
            d_vraw = 2.0 * diff * (1.0 - v * v) * inv_B

            gbv += d_vraw
            dh2 = [0.0] * H
            for i in range(H):
                gWv[i] += d_vraw * h2[i]
                dh2[i] = d_vraw * Wv[i]

            for k in range(A):
                dl = d_logits[k]
                gbp[k] += dl
                g_row = gWp[k]
                w_row = Wp[k]
                for i in range(H):
                    g_row[i] += dl * h2[i]
                    dh2[i] += dl * w_row[i]

            dz2 = [dh2[j] if h2[j] > 0.0 else 0.0 for j in range(H)]
            dh1 = [0.0] * H
            for j in range(H):
                dj = dz2[j]
                if dj == 0.0:
                    continue
                gb2[j] += dj
                g_row = gW2[j]
                w_row = W2[j]
                for i in range(H):
                    g_row[i] += dj * h1[i]
                    dh1[i] += dj * w_row[i]

            for j in range(H):
                if h1[j] <= 0.0:
                    continue
                dj = dh1[j]
                gb1[j] += dj
                g_row = gW1[j]
                for i in range(in_dim):
                    xi = x[i]
                    if xi != 0.0:
                        g_row[i] += dj * xi

        # SGD with momentum + L2 weight decay
        m = MOMENTUM
        wd = WEIGHT_DECAY
        for j in range(H):
            w_row, v_row, g_row = W1[j], self.vW1[j], gW1[j]
            for i in range(in_dim):
                vel = m * v_row[i] + g_row[i] + wd * w_row[i]
                v_row[i] = vel
                w_row[i] -= lr * vel
            vel = m * self.vb1[j] + gb1[j]
            self.vb1[j] = vel
            b1[j] -= lr * vel

        for j in range(H):
            w_row, v_row, g_row = W2[j], self.vW2[j], gW2[j]
            for i in range(H):
                vel = m * v_row[i] + g_row[i] + wd * w_row[i]
                v_row[i] = vel
                w_row[i] -= lr * vel
            vel = m * self.vb2[j] + gb2[j]
            self.vb2[j] = vel
            b2[j] -= lr * vel

        for k in range(A):
            w_row, v_row, g_row = Wp[k], self.vWp[k], gWp[k]
            for i in range(H):
                vel = m * v_row[i] + g_row[i] + wd * w_row[i]
                v_row[i] = vel
                w_row[i] -= lr * vel
            vel = m * self.vbp[k] + gbp[k]
            self.vbp[k] = vel
            bp[k] -= lr * vel

        for i in range(H):
            vel = m * self.vWv[i] + gWv[i] + wd * Wv[i]
            self.vWv[i] = vel
            Wv[i] -= lr * vel
        vel = m * self.vbv + gbv
        self.vbv = vel
        self.bv -= lr * vel

        return p_loss_sum * inv_B, v_loss_sum * inv_B


# =============================================================================
# Dual-Head Neural Network - NumPy Backend (f32)
# =============================================================================
class DualHeadNetNumpy:
    def __init__(self, in_dim: int, action_size: int, rng: XorShift64):
        if not HAS_NUMPY:
            raise RuntimeError("NumPy is not installed")
        self.in_dim = in_dim
        self.in_pad = (in_dim + 3) & ~3
        self.h = HIDDEN_DIM
        self.a = action_size

        s1 = math.sqrt(2.0 / in_dim)
        s2 = math.sqrt(2.0 / self.h)
        sp = math.sqrt(1.0 / self.h)
        sv = math.sqrt(1.0 / self.h)

        # Identical weight init order as Pure Python, C++, Rust, ASM
        W1 = np.zeros((self.h, self.in_pad), dtype=np.float32)
        for j in range(self.h):
            for i in range(in_dim):
                W1[j, i] = rng.next_normal() * s1
        self.W1 = W1
        self.b1 = np.zeros(self.h, dtype=np.float32)

        W2 = np.empty((self.h, self.h), dtype=np.float32)
        for j in range(self.h):
            for i in range(self.h):
                W2[j, i] = rng.next_normal() * s2
        self.W2 = W2
        self.b2 = np.zeros(self.h, dtype=np.float32)

        Wp = np.empty((self.a, self.h), dtype=np.float32)
        for k in range(self.a):
            for i in range(self.h):
                Wp[k, i] = rng.next_normal() * sp
        self.Wp = Wp
        self.bp = np.zeros(self.a, dtype=np.float32)

        Wv = np.empty(self.h, dtype=np.float32)
        for i in range(self.h):
            Wv[i] = rng.next_normal() * sv
        self.Wv = Wv
        self.bv = np.float32(0.0)

        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)
        self.vWp = np.zeros_like(self.Wp)
        self.vbp = np.zeros_like(self.bp)
        self.vWv = np.zeros_like(self.Wv)
        self.vbv = np.float32(0.0)

    def forward_infer(self, x: List[float], legal: List[int]) -> Tuple[List[float], float]:
        xv = np.asarray(x, dtype=np.float32)
        h1 = np.maximum(self.W1 @ xv + self.b1, 0.0)
        h2 = np.maximum(self.W2 @ h1 + self.b2, 0.0)
        logits = self.Wp @ h2 + self.bp
        val = float(math.tanh(float(np.dot(self.Wv, h2) + self.bv)))

        mask = np.asarray(legal, dtype=bool)
        masked = np.where(mask, logits, -1e30)
        max_l = float(np.max(masked))
        exps = np.where(mask, np.exp(masked - max_l), 0.0)
        s = float(np.sum(exps))
        if s > 0.0:
            exps /= s
        return exps.tolist(), val

    def train_batch(self, batch: List[Tuple[List[float], List[float], float]], lr: float) -> Tuple[float, float]:
        B = len(batch)
        inv_B = np.float32(1.0 / B)
        X = np.asarray([b[0] for b in batch], dtype=np.float32)      # (B, in_pad)
        PI = np.asarray([b[1] for b in batch], dtype=np.float32)     # (B, A)
        Z = np.asarray([b[2] for b in batch], dtype=np.float32)      # (B,)

        # Forward
        H1 = np.maximum(X @ self.W1.T + self.b1, 0.0)                # (B, H)
        H2 = np.maximum(H1 @ self.W2.T + self.b2, 0.0)               # (B, H)
        logits = H2 @ self.Wp.T + self.bp                            # (B, A)
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        probs = exps / np.sum(exps, axis=1, keepdims=True)

        p_loss = float(-np.sum(PI * np.log(probs + 1e-7)) * inv_B)

        v_raw = H2 @ self.Wv + self.bv                               # (B,)
        V = np.tanh(v_raw)
        diff = V - Z
        v_loss = float(np.sum(diff * diff) * inv_B)

        # Backward
        d_logits = (probs - PI) * inv_B                              # (B, A)
        d_vraw = 2.0 * diff * (1.0 - V * V) * inv_B                  # (B,)

        gWp = d_logits.T @ H2
        gbp = np.sum(d_logits, axis=0)
        gWv = d_vraw @ H2
        gbv = np.float32(np.sum(d_vraw))

        dH2 = d_logits @ self.Wp + np.outer(d_vraw, self.Wv)
        dZ2 = np.where(H2 > 0.0, dH2, 0.0)
        gW2 = dZ2.T @ H1
        gb2 = np.sum(dZ2, axis=0)

        dH1 = dZ2 @ self.W2
        dZ1 = np.where(H1 > 0.0, dH1, 0.0)
        gW1 = dZ1.T @ X
        gb1 = np.sum(dZ1, axis=0)

        # Zero out padded input columns in gW1
        if self.in_pad > self.in_dim:
            gW1[:, self.in_dim:] = 0.0

        m = np.float32(MOMENTUM)
        wd = np.float32(WEIGHT_DECAY)
        lr32 = np.float32(lr)

        self.vW1 = m * self.vW1 + gW1 + wd * self.W1
        self.W1 -= lr32 * self.vW1
        self.vb1 = m * self.vb1 + gb1
        self.b1 -= lr32 * self.vb1

        self.vW2 = m * self.vW2 + gW2 + wd * self.W2
        self.W2 -= lr32 * self.vW2
        self.vb2 = m * self.vb2 + gb2
        self.b2 -= lr32 * self.vb2

        self.vWp = m * self.vWp + gWp + wd * self.Wp
        self.Wp -= lr32 * self.vWp
        self.vbp = m * self.vbp + gbp
        self.bp -= lr32 * self.vbp

        self.vWv = m * self.vWv + gWv + wd * self.Wv
        self.Wv -= lr32 * self.vWv
        self.vbv = m * self.vbv + gbv
        self.bv -= lr32 * self.vbv

        return p_loss, v_loss


# =============================================================================
# MCTS with PUCT + Dirichlet(0.5) root noise
# =============================================================================
class MCTSNode:
    __slots__ = ("state", "children", "edge_P", "edge_N", "edge_W",
                 "total_N", "legal", "expanded")

    def __init__(self, state: GameState):
        A = state.action_size
        self.state = state
        self.children = [-1] * A
        self.edge_P = [0.0] * A
        self.edge_N = [0] * A
        self.edge_W = [0.0] * A
        self.total_N = 0
        self.legal = state.legal_mask()
        self.expanded = False


def mcts_search(root_state: GameState, net, rng: XorShift64,
                num_sims: int, c_puct: float, add_noise: bool) -> List[float]:
    A = root_state.action_size
    nodes: List[MCTSNode] = [MCTSNode(root_state.clone())]
    root = nodes[0]

    # Expand root
    if not root.state.terminal:
        priors, _ = net.forward_infer(root.state.encode(), root.legal)
        if add_noise:
            noise = rng.dirichlet_half(root.legal)
            for a in range(A):
                if root.legal[a]:
                    priors[a] = (1.0 - DIRICHLET_EPS) * priors[a] + DIRICHLET_EPS * noise[a]
        root.edge_P = priors
        root.expanded = True

    for _ in range(num_sims):
        curr_idx = 0
        path: List[Tuple[int, int]] = []

        # 1. Selection
        while True:
            node = nodes[curr_idx]
            if not node.expanded or node.state.terminal:
                break
            sqrt_n = math.sqrt(node.total_N if node.total_N > 0 else 1.0)
            best_a = -1
            best_score = -1e30
            legal = node.legal
            edge_N = node.edge_N
            edge_W = node.edge_W
            edge_P = node.edge_P
            for a in range(A):
                if not legal[a]:
                    continue
                na = edge_N[a]
                q = (edge_W[a] / na) if na > 0 else 0.0
                u = c_puct * edge_P[a] * sqrt_n / (1.0 + na)
                score = q + u
                if score > best_score:
                    best_score = score
                    best_a = a
            path.append((curr_idx, best_a))
            child_idx = node.children[best_a]
            if child_idx == -1:
                child_state = node.state.clone()
                child_state.apply_move(best_a)
                child_idx = len(nodes)
                nodes.append(MCTSNode(child_state))
                node.children[best_a] = child_idx
            curr_idx = child_idx

        # 2. Expand & Evaluate
        leaf = nodes[curr_idx]
        if leaf.state.terminal:
            if leaf.state.winner == 0:
                val = 0.0
            elif leaf.state.winner == leaf.state.player:
                val = 1.0
            else:
                val = -1.0
        else:
            priors, val = net.forward_infer(leaf.state.encode(), leaf.legal)
            leaf.edge_P = priors
            leaf.expanded = True

        # 3. Negamax Backpropagation
        for k in range(len(path) - 1, -1, -1):
            val = -val
            p_idx, act = path[k]
            p_node = nodes[p_idx]
            p_node.edge_N[act] += 1
            p_node.edge_W[act] += val
            p_node.total_N += 1

    # Policy vector from visit counts
    total = sum(root.edge_N)
    if total > 0:
        inv = 1.0 / total
        return [n * inv for n in root.edge_N]
    # Fallback uniform legal
    cnt = sum(root.legal)
    return [(1.0 / cnt) if root.legal[a] else 0.0 for a in range(A)]


def select_action(pi: List[float], legal: List[int], temp_sample: bool, rng: XorShift64) -> int:
    A = len(pi)
    if temp_sample:
        r = rng.next_f32()
        acc = 0.0
        last_legal = 0
        for a in range(A):
            if legal[a]:
                last_legal = a
                acc += pi[a]
                if r <= acc:
                    return a
        return last_legal
    else:
        best_a = -1
        best_p = -1.0
        for a in range(A):
            if legal[a] and pi[a] > best_p:
                best_p = pi[a]
                best_a = a
        return best_a


# =============================================================================
# AlphaZero Training Pipeline & Evaluation
# =============================================================================
def run_experiment(args) -> dict:
    game_id = 0 if args.game == "ttt" else 1
    in_dim = 27 if game_id == 0 else 84
    action_size = 9 if game_id == 0 else 7
    temp_moves = 4 if game_id == 0 else 10

    rng = XorShift64(args.seed)
    if args.backend == "numpy":
        net = DualHeadNetNumpy(in_dim, action_size, rng)
    else:
        net = DualHeadNetPure(in_dim, action_size, rng)

    replay_buffer: List[Tuple[List[float], List[float], float]] = []
    buf_pos = 0

    selfplay_ms = 0.0
    train_ms = 0.0
    total_sims = 0
    total_samples = 0
    final_p_loss = 0.0
    final_v_loss = 0.0

    t_total_start = time.perf_counter()

    for it in range(args.iters):
        # 1. Self-Play
        t0 = time.perf_counter()
        iter_sims = 0
        for _ in range(args.games):
            state = GameState(game_id)
            history: List[Tuple[List[float], List[float], int]] = []
            move_idx = 0
            while not state.terminal:
                pi = mcts_search(state, net, rng, args.sims, args.cpuct, add_noise=True)
                total_sims += args.sims
                iter_sims += args.sims
                history.append((state.encode(), pi, state.player))
                legal = state.legal_mask()
                action = select_action(pi, legal, move_idx < temp_moves, rng)
                state.apply_move(action)
                move_idx += 1

            w = state.winner
            for enc, pi, pl in history:
                z = 0.0 if w == 0 else (1.0 if w == pl else -1.0)
                sample = (enc, pi, z)
                if len(replay_buffer) < MAX_BUFFER:
                    replay_buffer.append(sample)
                else:
                    replay_buffer[buf_pos] = sample
                    buf_pos = (buf_pos + 1) % MAX_BUFFER
                total_samples += 1
        iter_sp_ms = (time.perf_counter() - t0) * 1000.0
        selfplay_ms += iter_sp_ms

        # 2. Training (Mini-batch SGD + Momentum)
        t1 = time.perf_counter()
        n_buf = len(replay_buffer)
        indices = list(range(n_buf))
        for _ in range(args.epochs):
            # Fisher-Yates shuffle with deterministic rng
            for i in range(n_buf - 1, 0, -1):
                j = rng.next_int(i + 1)
                indices[i], indices[j] = indices[j], indices[i]
            ep_p = 0.0
            ep_v = 0.0
            n_batches = 0
            for start in range(0, n_buf, args.batch):
                end = min(start + args.batch, n_buf)
                batch = [replay_buffer[indices[idx]] for idx in range(start, end)]
                pl, vl = net.train_batch(batch, args.lr)
                ep_p += pl
                ep_v += vl
                n_batches += 1
            if n_batches > 0:
                final_p_loss = ep_p / n_batches
                final_v_loss = ep_v / n_batches
        iter_tr_ms = (time.perf_counter() - t1) * 1000.0
        train_ms += iter_tr_ms
        if args.trace:
            iter_sps = (iter_sims / (iter_sp_ms / 1000.0)) if iter_sp_ms > 0.0 else 0.0
            print("TRACE " + json.dumps({
                "iter": it + 1,
                "sp_ms": round(iter_sp_ms, 3),
                "tr_ms": round(iter_tr_ms, 3),
                "iter_ms": round(iter_sp_ms + iter_tr_ms, 3),
                "sims": iter_sims,
                "sims_per_sec": round(iter_sps, 1),
                "buffer": n_buf,
                "policy_loss": round(final_p_loss, 4),
                "value_loss": round(final_v_loss, 4),
            }))

    # 3. Evaluation Arena vs Random Opponent
    t2 = time.perf_counter()
    wins = 0
    draws = 0
    losses = 0
    eval_sims_total = 0
    for g in range(args.eval_games):
        az_player = 1 if (g % 2 == 0) else -1
        state = GameState(game_id)
        while not state.terminal:
            legal = state.legal_mask()
            if state.player == az_player:
                pi = mcts_search(state, net, rng, args.eval_sims, args.cpuct, add_noise=False)
                eval_sims_total += args.eval_sims
                action = select_action(pi, legal, False, rng)
            else:
                legal_acts = [a for a in range(action_size) if legal[a]]
                action = legal_acts[rng.next_int(len(legal_acts))]
            state.apply_move(action)
        if state.winner == az_player:
            wins += 1
        elif state.winner == 0:
            draws += 1
        else:
            losses += 1
    eval_ms = (time.perf_counter() - t2) * 1000.0
    total_ms = (time.perf_counter() - t_total_start) * 1000.0

    score_pct = ((wins + 0.5 * draws) / args.eval_games * 100.0) if args.eval_games > 0 else 0.0
    sims_per_sec = (total_sims / (selfplay_ms / 1000.0)) if selfplay_ms > 0.0 else 0.0

    return {
        "lang": f"python-{args.backend}",
        "game": args.game,
        "iters": args.iters,
        "games_per_iter": args.games,
        "mcts_sims": args.sims,
        "train_epochs": args.epochs,
        "batch_size": args.batch,
        "eval_games": args.eval_games,
        "eval_sims": args.eval_sims,
        "selfplay_ms": round(selfplay_ms, 3),
        "train_ms": round(train_ms, 3),
        "eval_ms": round(eval_ms, 3),
        "total_ms": round(total_ms, 3),
        "total_sims": total_sims,
        "eval_sims_total": eval_sims_total,
        "total_samples": total_samples,
        "sims_per_sec": round(sims_per_sec, 1),
        "final_policy_loss": round(final_p_loss, 4),
        "final_value_loss": round(final_v_loss, 4),
        "eval_wins": wins,
        "eval_draws": draws,
        "eval_losses": losses,
        "eval_score_pct": round(score_pct, 1),
    }


def main():
    parser = argparse.ArgumentParser(description="AlphaZeroBasic (Python)")
    parser.add_argument("--game", choices=["ttt", "c4"], default="ttt")
    parser.add_argument("--backend", choices=["pure", "numpy"], default="pure")
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--sims", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--eval-games", type=int, default=20)
    parser.add_argument("--eval-sims", type=int, default=25)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--cpuct", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()

    res = run_experiment(args)
    if args.json:
        print(json.dumps(res))
    else:
        print(f"[{res['lang']}] game={res['game']} total={res['total_ms']:.2f}ms "
              f"(selfplay={res['selfplay_ms']:.2f}ms, train={res['train_ms']:.2f}ms, eval={res['eval_ms']:.2f}ms) | "
              f"sims/s={res['sims_per_sec']:.1f} | loss=(p:{res['final_policy_loss']:.4f}, v:{res['final_value_loss']:.4f}) | "
              f"vs_random={res['eval_wins']}W/{res['eval_draws']}D/{res['eval_losses']}L ({res['eval_score_pct']:.1f}%)")


if __name__ == "__main__":
    main()
