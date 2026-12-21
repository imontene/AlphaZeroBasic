#!/usr/bin/env python3
"""
Interactive CLI to train a quick AlphaZero agent and play Tic-Tac-Toe or Connect-4 against it.
Usage:
    python python/play.py --game ttt
    python python/play.py --game c4 --iters 6 --games 12 --sims 40
"""

import argparse
from alphazero import (
    GameState, XorShift64, DualHeadNetNumpy, DualHeadNetPure,
    HAS_NUMPY, mcts_search, select_action, MAX_BUFFER
)


def render_board(state: GameState) -> None:
    sym = {1: "X", -1: "O", 0: "."}
    print()
    if state.game_id == 0:
        for r in range(3):
            row = " | ".join(sym[state.cells[r * 3 + c]] for c in range(3))
            idx = " | ".join(str(r * 3 + c) for c in range(3))
            print(f"  {row}      ({idx})")
            if r < 2:
                print(" ---+---+---")
    else:
        print("  0 1 2 3 4 5 6")
        print("  -------------")
        for r in range(6):
            row = " ".join(sym[state.cells[r * 7 + c]] for c in range(7))
            print(f"  {row}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Play against AlphaZeroBasic")
    parser.add_argument("--game", choices=["ttt", "c4"], default="ttt")
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--games", type=int, default=15)
    parser.add_argument("--sims", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    game_id = 0 if args.game == "ttt" else 1
    in_dim = 27 if game_id == 0 else 84
    act_size = 9 if game_id == 0 else 7
    temp_moves = 4 if game_id == 0 else 10

    rng = XorShift64(args.seed)
    net = DualHeadNetNumpy(in_dim, act_size, rng) if HAS_NUMPY else DualHeadNetPure(in_dim, act_size, rng)

    print(f"Entrenando AlphaZero para {'Tic-Tac-Toe' if game_id == 0 else 'Cuatro en Raya'} "
          f"({args.iters} iters x {args.games} partidas x {args.sims} sims)...")
    buf = []
    pos = 0
    for it in range(args.iters):
        for _ in range(args.games):
            st = GameState(game_id)
            hist = []
            m = 0
            while not st.terminal:
                pi = mcts_search(st, net, rng, args.sims, 1.5, add_noise=True)
                hist.append((st.encode(), pi, st.player))
                a = select_action(pi, st.legal_mask(), m < temp_moves, rng)
                st.apply_move(a)
                m += 1
            for enc, pi, pl in hist:
                z = 0.0 if st.winner == 0 else (1.0 if st.winner == pl else -1.0)
                if len(buf) < MAX_BUFFER:
                    buf.append((enc, pi, z))
                else:
                    buf[pos] = (enc, pi, z)
                    pos = (pos + 1) % MAX_BUFFER
        idx = list(range(len(buf)))
        pl_avg = vl_avg = 0.0
        for _ in range(args.epochs):
            for i in range(len(idx) - 1, 0, -1):
                j = rng.next_int(i + 1)
                idx[i], idx[j] = idx[j], idx[i]
            pl_s = vl_s = nb = 0
            for s in range(0, len(idx), 32):
                batch = [buf[idx[k]] for k in range(s, min(s + 32, len(idx)))]
                pl, vl = net.train_batch(batch, 0.01)
                pl_s += pl
                vl_s += vl
                nb += 1
            pl_avg, vl_avg = pl_s / nb, vl_s / nb
        print(f"  Iter {it + 1}/{args.iters} | buffer={len(buf)} | policy_loss={pl_avg:.4f} | value_loss={vl_avg:.4f}")

    print("\nEntrenamiento completo. Tu juegas con X (primero), AlphaZero con O.")
    st = GameState(game_id)
    while not st.terminal:
        render_board(st)
        legal = st.legal_mask()
        if st.player == 1:
            valid = [a for a in range(act_size) if legal[a]]
            while True:
                try:
                    mv = int(input(f"Tu jugada {valid}: "))
                    if mv in valid:
                        break
                except ValueError:
                    pass
                print("Jugada invalida, intenta de nuevo.")
            st.apply_move(mv)
        else:
            pi = mcts_search(st, net, rng, max(args.sims, 80), 1.5, add_noise=False)
            mv = select_action(pi, legal, False, rng)
            print(f"AlphaZero juega: {mv} (pi={[round(p, 2) for p in pi]})")
            st.apply_move(mv)

    render_board(st)
    if st.winner == 1:
        print("Resultado: Ganaste!")
    elif st.winner == -1:
        print("Resultado: Gana AlphaZero!")
    else:
        print("Resultado: Empate!")


if __name__ == "__main__":
    main()
