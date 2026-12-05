import os
import numpy as np

REC = 112
DT = np.dtype([
    ("ids", np.uint8, 64),
    ("cast", np.uint8, 4),
    ("mv", "<u2", 5),
    ("cp5", "<i2", 5),
    ("cp", "<i2"),
    ("material", np.uint8, 2),
    ("king", np.uint8, 2),
    ("pawns", np.uint8, 6),
    ("mob", np.uint8),
    ("bishop", np.uint8, 2),
    ("nmv", np.uint8),
    ("ply", "<u2"),
    ("flags", np.uint8),
    # the clock and ep square came out of the padding, so the record size didnt change and
    # older shards still parse. the validity bits in flags make an old record say unknown
    ("hm", np.uint8),
    ("ep", np.uint8),
    # moves left, two of the three reserved bytes. flags bit
    # 8 says the value is real, only leelas records carry it
    ("mleft", "<u2"),
    ("_pad", np.uint8, 1),
])
assert DT.itemsize == REC, f"record is {DT.itemsize} bytes, expected {REC}"

CLIP = 32000                      # mate scores are 100000 in the raw labels, clamp to fit int16


def encode_record(fen_ids, cast, mv_idx, cps, cp, feat_sw, ply=0, aux_valid=True,
                  hm=0, ep=0, clock_valid=False, ep_valid=False, mleft=None, out=None):
    r = np.zeros(1, DT)[0] if out is None else out
    r["ids"][:] = fen_ids
    r["cast"][:] = [int(bool(c)) for c in cast]
    n = min(len(mv_idx), 5)
    r["nmv"] = n
    r["mv"][:n] = mv_idx[:n]
    r["cp5"][:n] = np.clip(cps[:n], -CLIP, CLIP)
    r["cp"] = int(np.clip(cp, -CLIP, CLIP))
    r["material"][:] = np.clip(feat_sw["material"], 0, 255)
    r["king"][:] = np.clip(feat_sw["king_safety"], 0, 255)
    pw = feat_sw["pawns"]
    r["pawns"][:] = np.clip([pw[0][0], pw[0][1], pw[0][2], pw[1][0], pw[1][1], pw[1][2]], 0, 255)
    r["mob"] = min(int(feat_sw["stm_mobility"]), 255)
    r["bishop"][:] = [int(bool(x)) for x in feat_sw["bishop_pair"]]
    r["ply"] = min(int(ply), 65535)
    r["hm"] = min(int(hm), 255)
    r["ep"] = int(ep) & 0xFF
    # always written, so a reused output buffer never carries the last record's value
    r["mleft"] = 0 if mleft is None else min(65535, max(0, int(round(float(mleft)))))
    r["flags"] = ((1 if aux_valid else 0) | (2 if clock_valid else 0) | (4 if ep_valid else 0)
                  | (8 if mleft is not None else 0))
    return r


def open_shard(path, mode="r"):
    n = os.path.getsize(path) // REC
    return np.memmap(path, dtype=DT, mode=mode, shape=(n,)) if n else np.zeros(0, DT)


class ShardReader:
    def __init__(self, path, dtype=DT):
        self.path, self.dt = path, np.dtype(dtype)
        try:
            self.n = os.path.getsize(path) // self.dt.itemsize
        except FileNotFoundError:
            self.n = 0

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        if isinstance(k, slice):
            a, b, _ = k.indices(self.n)
        else:
            a = int(k) + (self.n if int(k) < 0 else 0)
            b = a + 1
        try:
            rows = np.fromfile(self.path, dtype=self.dt, count=max(0, b - a),
                               offset=a * self.dt.itemsize)
        except FileNotFoundError:
            rows = np.zeros(0, self.dt)
        if isinstance(k, slice):
            return rows
        return rows[0] if len(rows) else np.zeros(1, self.dt)[0]


def shard_cap(paths, readers):
    cap = os.environ.get("SHARD_CAP")
    if not cap:
        return paths, readers
    import json
    rows = json.load(open(cap, encoding="utf-8"))
    keep = []
    for p, r in zip(paths, readers):
        n = rows.get(os.path.basename(p))
        if n is not None:
            r.n = min(r.n, int(n))
            keep.append((p, r))
    return [p for p, _ in keep], [r for _, r in keep]


# pieces 1..6 are the side to moves, 7..12 the opponents
_SYM = (None, 1, 2, 3, 4, 5, 6)     # chess.PAWN..chess.KING are 1..6, so the map is the identity


def _board(ids, cast, ep, ep_valid):
    import chess
    b = chess.Board(None)
    for sq in range(64):
        v = int(ids[sq])
        if v:
            b.set_piece_at(sq, chess.Piece(v if v <= 6 else v - 6,
                                           chess.WHITE if v <= 6 else chess.BLACK))
    b.turn = chess.WHITE
    r = 0
    if cast[0]:
        r |= chess.BB_H1
    if cast[1]:
        r |= chess.BB_A1
    if cast[2]:
        r |= chess.BB_H8
    if cast[3]:
        r |= chess.BB_A8
    b.castling_rights = r
    b.castling_rights = b.clean_castling_rights()   # drop rights whose king or rook has moved
    if ep_valid and ep:
        b.ep_square = int(ep) - 1
    b.clear_stack()
    return b


def legal_mask(rows, n_moves):
    from moves import move_to_idx
    n = len(rows)
    out = np.zeros((n, n_moves), np.bool_)
    ids, cast, ep, fl = rows["ids"], rows["cast"], rows["ep"], rows["flags"]
    for i in range(n):
        b = _board(ids[i], cast[i], int(ep[i]), bool(fl[i] & 4))
        row = out[i]
        for mv in b.legal_moves:
            j = move_to_idx(mv, False)
            if 0 <= j < n_moves:
                row[j] = True
    return out


# castling as the index the search reads, the kings own two square move. e1 is square 4
OO_AS_ROOK, OO_AS_KING = 4 * 64 + 7, 4 * 64 + 6        # e1h1 263 becomes e1g1 262
OOO_AS_ROOK, OOO_AS_KING = 4 * 64 + 0, 4 * 64 + 2      # e1a1 256 becomes e1c1 258
OWN_KING = 6


def castle_by_king(ids, mv):
    k = (np.asarray(ids)[:, 4] == OWN_KING)[:, None]
    mv = np.asarray(mv).astype(np.int64)
    mv = np.where(k & (mv == OO_AS_ROOK), OO_AS_KING, mv)
    return np.where(k & (mv == OOO_AS_ROOK), OOO_AS_KING, mv)


def batch_tensors(rows, n_moves, temp=100.0, legal=False, mask_fn=None):
    n = len(rows)
    ids = np.ascontiguousarray(rows["ids"]).astype(np.int64)
    cast = np.ascontiguousarray(rows["cast"]).astype(np.float32)

    cp5 = rows["cp5"].astype(np.float32)
    valid = np.arange(5)[None, :] < rows["nmv"][:, None]
    # older lichess records store whites scores, so with black to move the best move has the lowest
    # score. a record whose scores rise from first to last is one of those and gets turned round
    rise, live = np.diff(cp5, axis=1), valid[:, 1:]
    inv = (((rows["flags"] & 1) > 0) & np.all((rise >= 0) | ~live, axis=1)
           & np.any((rise > 0) & live, axis=1))
    cp5 = np.where(inv[:, None], -cp5, cp5)
    cp5 = np.where(valid, cp5, -np.inf)
    w = np.exp((cp5 - cp5.max(axis=1, keepdims=True)) / temp)
    w = np.where(valid, w, 0.0)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-9)

    policy = np.zeros((n, n_moves), np.float32)
    rowi = np.repeat(np.arange(n), 5)
    # castle_by_king before the mask is built, so the union below never sees 263 or 256 for a castle
    mv = castle_by_king(rows["ids"], rows["mv"])
    np.add.at(policy, (rowi, mv.reshape(-1)), w.reshape(-1))

    # clamp before exponentiating, mate scores are stored at
    # 32000 and 10 to the power of 80 overflows float32
    cp = rows["cp"].astype(np.float32)
    cp = np.clip(np.where(inv, -cp, cp), -2000.0, 2000.0)
    value = 1.0 / (1.0 + np.power(10.0, -cp / 400.0))
    pw = rows["pawns"].astype(np.float32)
    # 101 is the bucket for a corpus with no clock, not the same thing as a clock of zero
    hm = np.where(rows["flags"] & 2, np.minimum(rows["hm"], 100), 101).astype(np.int64)
    ep = np.where(rows["flags"] & 4, rows["ep"], 0).astype(np.int64)
    out = {
        "ids": ids, "cast": cast, "hm": hm, "ep": ep, "policy": policy, "value": value,
        "material": rows["material"].astype(np.float32) / 39.0,
        "king": rows["king"].astype(np.float32) / 8.0,
        "pawns": pw / 8.0,
        "mob": rows["mob"].astype(np.float32) / 50.0,
        "bishop": rows["bishop"].astype(np.float32),
        # 1 where the auxiliary features are real, 0 where the source did not have them
        "aux": (rows["flags"] & 1).astype(np.float32),
        "mleft": (rows["mleft"].astype(np.float32) if "mleft" in rows.dtype.names
                  else np.zeros(len(rows), np.float32)),
        "mlv": (((rows["flags"] & 8) > 0).astype(np.float32) if "mleft" in rows.dtype.names
                else np.zeros(len(rows), np.float32)),
    }
    if legal:
        m = (mask_fn or legal_mask)(rows, n_moves)
        # a target move the decoded board calls illegal would get zero probability under
        # the mask, an infinite cross-entropy. so every target move is added to the mask
        m |= policy > 0
        out["legal"] = m
    return out


def split_is_val(rows, holdout=64):
    h = np.zeros(len(rows), np.uint64)
    ids = rows["ids"].astype(np.uint64)
    for i in range(64):                       # FNV-1a over the 64 squares, vectorised across rows
        h = (h ^ ids[:, i]) * np.uint64(0x100000001B3)
    h ^= rows["cast"].astype(np.uint64) @ np.array([1, 2, 4, 8], np.uint64)
    return (h % np.uint64(holdout)) == 0


if __name__ == "__main__":
    import os, tempfile
    print(f"record {DT.itemsize} bytes")
    for n, label in ((2.8e9, "2.8B"), (5e9, "5B"), (10e9, "10B")):
        print(f"  {label:>5s} positions -> {n * REC / 1e12:.2f} TB as JSON would be "
              f"{n * 312 / 1e12:.2f} TB, packed is {n * REC / 1e9:.0f} GB")

    rng = np.random.default_rng(0)
    n = 5000
    arr = np.zeros(n, DT)
    arr["ids"] = rng.integers(0, 13, (n, 64), dtype=np.uint8)
    arr["cast"] = rng.integers(0, 2, (n, 4), dtype=np.uint8)
    arr["mv"] = rng.integers(0, 4096, (n, 5)).astype("<u2")
    arr["cp5"] = rng.integers(-500, 500, (n, 5)).astype("<i2")
    arr["cp"] = arr["cp5"][:, 0]
    arr["nmv"] = rng.integers(1, 6, n, dtype=np.uint8)
    arr["ply"] = rng.integers(0, 120, n).astype("<u2")
    arr["flags"] = rng.integers(0, 2, n, dtype=np.uint8)
    arr["material"] = rng.integers(0, 40, (n, 2), dtype=np.uint8)
    arr["mob"] = rng.integers(0, 50, n, dtype=np.uint8)

    p = os.path.join(tempfile.gettempdir(), "packtest.bin")
    arr.tofile(p)
    mm = open_shard(p)
    assert len(mm) == n and np.array_equal(mm["ids"], arr["ids"])
    print(f"\nround trip through {os.path.getsize(p)/1e6:.1f} MB: ok")

    b = batch_tensors(mm[:256], 4096)
    rowsum = b["policy"].sum(1)
    assert np.allclose(rowsum, 1.0, atol=1e-4), f"policy rows sum to {rowsum[:3]}"
    assert b["ids"].shape == (256, 64) and b["value"].shape == (256,)
    print(f"batch: policy {b['policy'].shape} rows sum to 1.0, value in "
          f"[{b['value'].min():.3f}, {b['value'].max():.3f}]")
    print(f"aux-valid share in the batch: {100*b['aux'].mean():.0f}%")

    v = split_is_val(mm)
    print(f"holdout {100*v.mean():.2f}% of records (target {100/64:.2f}%)")
    # the same position must always land on the same side, however often it appears
    dup = np.concatenate([mm[:100], mm[:100]])
    a, c = split_is_val(dup)[:100], split_is_val(dup)[100:]
    assert np.array_equal(a, c), "identical positions split differently"
    print("identical positions always land on the same side of the split")
