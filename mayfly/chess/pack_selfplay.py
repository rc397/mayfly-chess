import os, sys, json, glob
import numpy as np
import chess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from encode import board_to_ids, clock_and_ep
from moves import move_to_idx
from pack_av import DT_AV, REC_AV, encode_av
import paths

E = os.environ.get
# bit 0 promotion, bit 1 clock real, bit 2 ep real. bit 3
# means this records q is a game result, not an action value
Z_FLAG = 8
MIN_VISITS = int(E("MIN_VISITS", 3))
MIN_PLY = int(E("MIN_PLY", 0))
SHARD_MB = int(E("SHARD_MB", 256))
SRC = sys.argv[1] if len(sys.argv) > 1 else paths.under("selfplay", "targets.jsonl")
OUT = sys.argv[2] if len(sys.argv) > 2 else paths.under("selfplay", "shards")


def rows_of(path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except ValueError:
                    continue


def records(row, buf, at):
    board = chess.Board(row["fen"])
    ids, cast, flip = board_to_ids(board)
    hm, ep = clock_and_ep(board, flip)
    legal = {m.uci(): m for m in board.legal_moves}
    n = row.get("n") or {}
    qa = row.get("qa") or {}
    wrote = 0
    for uci, visits in n.items():
        if visits < MIN_VISITS or uci not in legal or uci not in qa:
            continue
        if at + wrote >= len(buf):
            break
        mv = legal[uci]
        # the search's value is in [-1, 1] for the side to move, the record holds a win probability
        q = (float(qa[uci]) + 1.0) * 0.5
        flags = (1 if mv.promotion else 0) | 6
        encode_av(ids, cast, move_to_idx(mv, flip), q, flags, buf[at + wrote], hm, ep)
        wrote += 1
    # the outcome record, one a position. it names the move
    # played and its q is the result of the game from here
    z = row.get("z")
    played = row.get("played")
    if z is not None and played in legal and at + wrote < len(buf):
        mv = legal[played]
        encode_av(ids, cast, move_to_idx(mv, flip), float(z),
                  (1 if mv.promotion else 0) | 6 | Z_FLAG, buf[at + wrote], hm, ep)
        wrote += 1
    return wrote


def main():
    files = sorted(glob.glob(SRC)) if any(c in SRC for c in "*?") else [SRC]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        raise SystemExit(f"no targets at {SRC}")
    os.makedirs(OUT, exist_ok=True)
    per_shard = max(1, SHARD_MB * 1024 * 1024 // REC_AV)
    buf = np.zeros(per_shard, DT_AV)
    at = shard = 0
    positions = written = skipped = 0
    outcomes = {"1-0": 0, "0-1": 0, "1/2-1/2": 0, "*": 0}
    zs = []

    def flush():
        nonlocal at, shard
        if not at:
            return
        path = os.path.join(OUT, f"selfplay_{shard:04d}.bin")
        tmp = path + ".part"
        buf[:at].tofile(tmp)
        os.replace(tmp, path)
        print(f"  {os.path.basename(path)}: {at:,} records", flush=True)
        shard += 1
        at = 0

    for path in files:
        for row in rows_of(path):
            if row.get("ply", 0) < MIN_PLY:
                skipped += 1
                continue
            positions += 1
            outcomes[row.get("result", "*")] = outcomes.get(row.get("result", "*"), 0) + 1
            if row.get("z") is not None:
                zs.append(float(row["z"]))
            got = records(row, buf, at)
            at += got
            written += got
            if at >= per_shard - 256:      # a position can have over 200 records
                flush()
    flush()

    meta = {"source": files, "positions": positions, "records": written, "skipped": skipped,
            "z_flag": Z_FLAG,
            "min_visits": MIN_VISITS, "outcomes": outcomes,
            "z_mean": round(float(np.mean(zs)), 4) if zs else None,
            "z_known": len(zs), "shards": shard}
    with open(os.path.join(OUT, "selfplay_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)
    print(f"\n{positions:,} positions -> {written:,} records in {shard} shard(s)")
    print(f"  {written / max(positions, 1):.1f} moves a position at {MIN_VISITS}+ visits")
    print(f"  results {outcomes}, z known for {len(zs):,} rows"
          + (f", mean {np.mean(zs):.3f}" if zs else ""))


if __name__ == "__main__":
    main()
