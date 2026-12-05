import chess
import torch, torch.nn as nn
import torch.nn.functional as F
# re-exported for older imports, moves.py has the numbering without torch
from moves import (N_MOVES, N_FROMTO, PROMO_IDX, IDX_PROMO, UNDERPROMOTIONS,
                   UCI_PROMO, move_to_idx, idx_to_move)

from encode import PIECE_ORD, board_to_ids, clock_and_ep  # noqa: F401

class AttnHead(nn.Module):
    def __init__(self, d, dk=256):
        super().__init__()
        from moves import IDX_PROMO, UNDERPROMOTIONS
        self.q = nn.Linear(d, dk)
        self.k = nn.Linear(d, dk)
        self.promo = nn.Linear(dk, len(UNDERPROMOTIONS))
        self.scale = dk ** -0.5
        ftp = [IDX_PROMO[N_FROMTO + i] for i in range(len(IDX_PROMO))]
        self.register_buffer("pf", torch.tensor([f for f, _, _ in ftp]), persistent=False)
        self.register_buffer("pt", torch.tensor([t for _, t, _ in ftp]), persistent=False)
        self.register_buffer("pp", torch.tensor([UNDERPROMOTIONS.index(p) for _, _, p in ftp]),
                             persistent=False)

    def forward(self, s):
        """s is (B, 64, d), the square tokens after their own LayerNorm."""
        q, k = self.q(s), self.k(s)
        ft = torch.matmul(q, k.transpose(1, 2)) * self.scale              # (B, from, to)
        under = ft[:, self.pf, self.pt] + self.promo(k)[:, self.pt, self.pp]
        return torch.cat([ft.flatten(1), under], 1)                     # (B, 4162), works for a batch of 0


def hl_gauss(target, bins, sigma=None):
    sigma = sigma or 0.75 / bins           # three quarters of a bucket, as in the paper
    edges = torch.linspace(0.0, 1.0, bins + 1, device=target.device, dtype=torch.float32)
    z = (edges[None, :] - target.float()[:, None]) / (sigma * (2.0 ** 0.5))
    cdf = torch.erf(z)
    p = cdf[:, 1:] - cdf[:, :-1]
    return p / p.sum(-1, keepdim=True).clamp(min=1e-9)


def bin_centres(bins, device=None):
    return (torch.arange(bins, device=device, dtype=torch.float32) + 0.5) / bins


class MoveDist(nn.Module):
    def __init__(self, d, bins=64, dm=256):
        super().__init__()
        self.mv = nn.Embedding(N_MOVES, dm)
        self.net = nn.Sequential(nn.Linear(d + dm, 512), nn.GELU(), nn.Linear(512, bins))
        self.bins = bins

    def forward(self, h, idx):
        e = self.mv(idx)
        if e.dim() == 3:
            h = h[:, None, :].expand(-1, e.shape[1], -1)
        return self.net(torch.cat([h, e], -1))


class ChessNet(nn.Module):
    def __init__(self, d=384, nhead=6, layers=6, dim_ff=1536, qhead=False, att=False, dist=0, mlh=False,
                 dropout=0.0):
        super().__init__()
        self.piece = nn.Embedding(13, d)
        self.pos = nn.Embedding(64, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.cast = nn.Linear(4, d)
        # passed explicitly, nn.TransformerEncoderLayer defaults
        # to 0.1 and one pass over billions of rows needs none
        layer = nn.TransformerEncoderLayer(d, nhead, dim_ff, dropout=dropout, batch_first=True,
                                           activation="gelu", norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.ln = nn.LayerNorm(d)
        self.policy = nn.Linear(d, N_MOVES)
        self.value = nn.Linear(d, 1)
        # each chessbench record names one move so the loss is masked to that index
        self.qvalue = nn.Linear(d, N_MOVES) if qhead else None
        self.h_material = nn.Linear(d, 2)
        self.h_king = nn.Linear(d, 2)
        self.h_pawns = nn.Linear(d, 6)
        self.h_mob = nn.Linear(d, 1)
        self.h_bishop = nn.Linear(d, 2)
        # a bucket not a number, 98 and 99 mean very different
        # things. 101 means the corpus had no clock
        self.hm = nn.Embedding(102, d)
        # en passant is marked on the capturable square, since the fact is geometric
        self.ep_mark = nn.Parameter(torch.zeros(d))
        nn.init.zeros_(self.hm.weight)
        self.register_buffer("posidx", torch.arange(64))
        # optional heads go last so existing params keep their place in the optimiser state
        self.att_detach = False
        if att:
            self.ln_sq = nn.LayerNorm(d)
            self.att = AttnHead(d)
            self.att_q = AttnHead(d)
        else:
            self.ln_sq = self.att = self.att_q = None
        self.dist = int(dist)
        self.dist_detach = False
        if self.dist:
            self.qdist = MoveDist(d, self.dist)
            self.vdist = nn.Linear(d, self.dist)
        else:
            self.qdist = self.vdist = None
        # plies to the end in units of 100, like lc0
        self.mlh_detach = False
        self.mleft = (nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, 1))
                      if mlh else None)
        self.fast_attn = False

    def _encode_sdpa(self, x):
        B, L, d = x.shape
        for l in self.enc.layers:
            a = l.self_attn
            H = a.num_heads
            h = F.layer_norm(x, (d,), l.norm1.weight, l.norm1.bias, l.norm1.eps)
            qkv = F.linear(h, a.in_proj_weight, a.in_proj_bias).view(B, L, 3, H, d // H)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)                  # each (B, H, L, dk)
            o = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, L, d)
            x = x + F.linear(o, a.out_proj.weight, a.out_proj.bias)
            h = F.layer_norm(x, (d,), l.norm2.weight, l.norm2.bias, l.norm2.eps)
            x = x + l.linear2(F.gelu(l.linear1(h)))
        return x if self.enc.norm is None else self.enc.norm(x)

    def _sdpa_ok(self):
        l = self.enc.layers[0]
        return (self.fast_attn and self.training and l.dropout.p == 0.0 and l.norm_first
                and l.activation is F.gelu and l.self_attn.batch_first)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, ids, cast, hm=None, ep=None, split=None):
        """hm is the halfmove clock bucket, 0 to 100 or 101 for unknown"""
        B = ids.shape[0]
        x = self.piece(ids) + self.pos(self.posidx)[None]              # (B,64,d)
        if ep is not None:
            has = (ep > 0).to(x.dtype)[:, None]
            rows = torch.arange(B, device=x.device)
            sq = (ep - 1).clamp(min=0)
            x[rows, sq] = x[rows, sq] + self.ep_mark.to(x.dtype) * has
        if hm is None:
            hm = torch.full((B,), 101, dtype=torch.long, device=ids.device)
        cls = (self.cls.expand(B, -1, -1) + self.cast(cast)[:, None, :]
               + self.hm(hm)[:, None, :])                              # (B,1,d)
        x = torch.cat([cls, x], dim=1)                                 # (B,65,d)
        z = self._encode_sdpa(x) if self._sdpa_ok() else self.enc(x)
        h = self.ln(z[:, 0])                                           # CLS -> (B,d)
        hq = hp = h
        if split is not None:
            hq, hp = h[:split], h[split:]
        # h goes out too so adapters and probes dont need a second forward pass
        out = {"h": h, "policy": self.policy(hp), "value": self.value(hp).squeeze(-1),
               "material": self.h_material(hp), "king": self.h_king(hp),
               "pawns": self.h_pawns(hp), "mob": self.h_mob(hp).squeeze(-1),
               "bishop": self.h_bishop(hp)}
        if self.qvalue is not None:
            out["qvalue"] = self.qvalue(hq)
        if self.att is not None:
            # while a new head is still random its gradient would only shake the trunk
            sq = z[:, 1:].detach() if self.att_detach else z[:, 1:]
            if split is None:
                s = self.ln_sq(sq)
                out["policy_att"] = self.att(s)
                out["qvalue_att"] = self.att_q(s)
            else:
                out["policy_att"] = self.att(self.ln_sq(sq[split:]))
                out["qvalue_att"] = self.att_q(self.ln_sq(sq[:split]))
        if self.vdist is not None:
            # no gradient back into the trunk, the search doesnt read the value head
            out["vdist"] = self.vdist(hp.detach())
        if self.mleft is not None:
            out["mleft"] = self.mleft(hp.detach() if self.mlh_detach else hp).squeeze(-1)
        return out

    def qdist_of(self, h, idx):
        if self.qdist is None:
            return None
        return self.qdist(h.detach() if self.dist_detach else h, idx)

    @torch.no_grad()
    def best_move(self, board, device="cpu"):
        ids, cast, flip = board_to_ids(board)
        hm, ep = clock_and_ep(board, flip)
        out = self.forward(torch.tensor([ids], device=device),
                           torch.tensor([cast], device=device),
                           torch.tensor([hm], device=device),
                           torch.tensor([ep], device=device))
        logits = out["policy"][0]
        legal = list(board.legal_moves)
        if not legal:
            return None
        idxs = torch.tensor([move_to_idx(m, flip) for m in legal], device=device)
        return legal[int(torch.argmax(logits[idxs]))]

if __name__ == "__main__":
    m = ChessNet()
    b = chess.Board()
    print(f"ChessNet {m.num_params()/1e6:.1f}M | best from start: {m.best_move(b)}")
