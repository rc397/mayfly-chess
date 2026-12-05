import os, sys
import numpy as np
import chess
import torch
import torch.nn as nn
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from chess_net import board_to_ids, clock_and_ep
from moves import move_to_idx, N_MOVES
# king-takes-rook castling in the side to move's frame, where v1 to v4's training put castling
OO_ROOK = move_to_idx(chess.Move.from_uci("e1h1"), False)
OOO_ROOK = move_to_idx(chess.Move.from_uci("e1a1"), False)

E = os.environ.get


class OpponentModel:
    # tuned on 410 real moves from saved games. history length mattered most, at
    # 60 the adapter forgets the player and never accumulates anything
    def __init__(self, model, device, rank=16, lr=0.0005, steps=2, max_history=400,
                 blend=1.0, head="policy", castle="king"):
        self.model, self.device = model, str(device)
        # a delta fitted to one heads logits means nothing added to the others
        self.head = head
        # v4 reads a castles prior from the king takes rook index,
        # so the adapter must correct that index and not e1g1
        self.castle_rook = (castle == "rook")
        self.rank, self.lr, self.steps = rank, lr, steps
        self.max_history, self.blend = max_history, blend
        d = model.policy.in_features
        # A starts at zero, so the adapter contributes nothing until it has seen something
        self.B = torch.zeros(rank, d, device=self.device, requires_grad=True)
        self.A = torch.zeros(N_MOVES, rank, device=self.device, requires_grad=True)
        with torch.no_grad():
            self.B.normal_(0, 0.02)
        self.opt = torch.optim.Adam([self.A, self.B], lr=lr)
        self.history = []                 # (h, base logits, legal indices, their move's slot)
        self.skipped = []               # one entry per observe(), True if it learned nothing
        self.before = []                  # probability given to their move before adapting on it
        self.after = []
        self._stacked = None              # the same history as flat tensors, rebuilt each ply

    def delta(self, h):
        return (h @ self.B.t()) @ self.A.t() * self.blend

    def _idx(self, board, m, flip):
        if self.castle_rook and board.is_castling(m):
            return OO_ROOK if board.is_kingside_castling(m) else OOO_ROOK
        return move_to_idx(m, flip)

    def _encode(self, board):
        ids, cast, flip = board_to_ids(board)
        hm, ep = clock_and_ep(board, flip)
        t = lambda a, d: torch.tensor([a], dtype=d, device=self.device)
        wd = getattr(next(self.model.parameters(), None), "dtype", torch.float32)
        return t(ids, torch.long), t(cast, wd), t(hm, torch.long), t(ep, torch.long), flip

    @torch.no_grad()
    def _key(self, out):
        return self.head if self.head in out else "policy"

    def predict(self, board):
        ids, cast, hm, ep, flip = self._encode(board)
        out = self.model(ids, cast, hm, ep)
        legal = list(board.legal_moves)
        if not legal:
            return [], np.zeros(0)
        idx = torch.tensor([self._idx(board, m, flip) for m in legal], device=self.device)
        logits = (out[self._key(out)][0] + self.delta(out["h"])[0])[idx]
        return legal, torch.softmax(logits.float(), -1).cpu().numpy()

    def _stack(self):
        H = torch.cat([h.float() for h, _, _, _ in self.history], 0)
        B = torch.stack([b.float() for _, b, _, _ in self.history], 0)
        wide = max(len(i) for _, _, i, _ in self.history)
        I = torch.zeros(len(self.history), wide, dtype=torch.long, device=self.device)
        M = torch.zeros(len(self.history), wide, dtype=torch.bool, device=self.device)
        for k, (_, _, i, _) in enumerate(self.history):
            I[k, :len(i)] = i
            M[k, :len(i)] = True
        T = torch.tensor([t for _, _, _, t in self.history], device=self.device)
        self._stacked = (H, B, I, M, T)
        return self._stacked

    def _loss(self):
        H, B, I, M, T = self._stacked
        logits = torch.gather(B + self.delta(H), 1, I).masked_fill(~M, float("-inf"))
        return F.cross_entropy(logits.float(), T)

    def observe(self, board, move):
        legal = list(board.legal_moves)
        if move not in legal or len(legal) < 2:
            self.skipped.append(True)        # nothing learned, but undo must know that
            return
        self.skipped.append(False)
        ids, cast, hm, ep, flip = self._encode(board)
        idx = torch.tensor([self._idx(board, m, flip) for m in legal], device=self.device)
        target = legal.index(move)
        with torch.no_grad():
            out = self.model(ids, cast, hm, ep)
            h = out["h"].detach()
            base = out[self._key(out)][0].detach()
        self.observe_cached(h, base, idx, target)

    def observe_cached(self, h, base, idx, target):
        # score before adapting on this move, or the number is circular
        with torch.no_grad():
            p = torch.softmax((base + self.delta(h)[0])[idx].float(), -1)
            self.before.append(float(p[target]))

        self.history.append((h, base, idx, target))
        if len(self.history) > self.max_history:
            self.history.pop(0)
        self._stack()

        for _ in range(self.steps):
            self.opt.zero_grad()
            self._loss().backward()
            self.opt.step()

        with torch.no_grad():
            p = torch.softmax((base + self.delta(h)[0])[idx].float(), -1)
            self.after.append(float(p[target]))

    def forget_last(self):
        # a skipped move added nothing, so taking it back must not erase an earlier real observation
        if getattr(self, "skipped", None):
            if self.skipped.pop():
                return
        if not self.history:
            return
        self.history.pop()
        if self.before:
            self.before.pop()
        if self.after:
            self.after.pop()
        self._stacked = self._stack() if self.history else None

    def report(self):
        if not self.before:
            return {"plies": 0, "adapting": False}
        b, a = np.array(self.before), np.array(self.after)
        half = max(len(b) // 2, 1)
        return {
            "plies": len(b),
            # this rises if the adapter is learning the player, not the position
            "predicted_early": float(b[:half].mean()),
            "predicted_late": float(b[half:].mean()),
            "gain": float(b[half:].mean() - b[:half].mean()),
            "fit_to_the_last_move": float(a.mean() - b.mean()),
            "adapting": bool(float(self.A.detach().abs().mean()) > 0),
            "adapter_size": float(self.A.detach().abs().mean()),
        }

    def summary(self):
        r = self.report()
        if not r["plies"]:
            return "learning you: nothing seen yet"
        # below eight plies the gain is noise
        if r["plies"] < 8:
            return f"learning you: {r['plies']} of your moves seen, too early to say"
        return (f"learning you: {r['plies']} of your moves seen, predicting your next one "
                f"{100*r['predicted_early']:.1f}% at the start against "
                f"{100*r['predicted_late']:.1f}% now ({100*r['gain']:+.1f})")

    def reset(self):
        with torch.no_grad():
            self.A.zero_()
            self.B.normal_(0, 0.02)
        self.opt = torch.optim.Adam([self.A, self.B], lr=self.lr)
        self.history, self.before, self.after = [], [], []
        self._stacked = None


if __name__ == "__main__":
    # the test is whether prediction improves more for a consistent opponent than for one
    # who changes style partway. equal on both would mean it learns chess, not the player
    from mcts import load
    import random, time
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load(E("TAG", "mayfly"), dev)

    def personality(board, rng, bias):
        legal = list(board.legal_moves)

        def score(m):
            s = rng.random()
            if bias == "pawns" and board.piece_type_at(m.from_square) == chess.PAWN:
                s += 2.0
            if bias == "knights" and board.piece_type_at(m.from_square) == chess.KNIGHT:
                s += 2.0
            if bias == "captures" and board.is_capture(m):
                s += 2.0
            return s
        return max(legal, key=score)

    def run(label, biases, plies=120, seed=0):
        rng = random.Random(seed)
        om = OpponentModel(model, dev)
        b = chess.Board()
        n = 0
        t0 = time.time()
        while n < plies:
            if b.is_game_over() or not list(b.legal_moves):
                b = chess.Board()          # a finished game is not evidence, start another
                continue
            if b.turn == chess.BLACK:
                bias = biases[min(int(3 * n / plies), len(biases) - 1)]
                mv = personality(b, rng, bias)
                om.observe(b, mv)
                n += 1
            else:
                mv = rng.choice(list(b.legal_moves))
            b.push(mv)
        r = om.report()
        print(f"  {label:<34} early {100*r['predicted_early']:5.2f}%  "
              f"late {100*r['predicted_late']:5.2f}%  gain {100*r['gain']:+6.2f}  "
              f"({r['plies']} plies, {time.time()-t0:.0f}s)")
        return r["gain"]

    print(f"a random legal move is worth about {100/35:.1f}%")
    print("")
    g1 = run("one personality all game", ["pawns"])
    g2 = run("one personality, different seed", ["pawns"], seed=7)
    g3 = run("CONTROL: personality changes", ["pawns", "knights", "captures"])
    print()
    print(f"consistent opponent gains {100*(g1+g2)/2:+.2f} points, "
          f"the changing control gains {100*g3:+.2f}")
    print("the first should beat the second, or it is learning positions rather than people")
