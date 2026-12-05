import math, os, sys, json, time, queue as _queue, multiprocessing as mp
# one BLAS thread, set before numpy loads. OpenBLAS reserves about 0.78 GB
# per worker on a 28 thread machine and this file never multiplies a matrix
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import chess, chess.engine
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import paths

E = os.environ.get
IN = E("IN", os.path.join(paths.SELFPLAY, "positions.txt"))
OUT = E("OUT", paths.SHARDS)
PREFIX = E("PREFIX", "dp")
WORKERS = int(E("WORKERS", 26))
POSITION_SECONDS = float(E("POSITION_SECONDS", 15))
MULTIPV = int(E("MULTIPV", 10))         # how many of a position's best moves are labelled, 0 is every legal move
STATE = E("STATE", os.path.join(paths.SELFPLAY, ".labelled.json"))
ERRORS = E("ERRORS", os.path.join(os.path.dirname(STATE), "label_errors.log"))
SHARD = int(E("SHARD", 4_000_000))
# workers report at least once a minute, so this long with nothing means an engine has wedged
STALL_MINUTES = float(E("STALL_MINUTES", 15))
# a time limit on a busy machine quietly gives shallower labels, a node budget labels fewer
# positions but never worse ones. about 6M nodes matches 15 s on a 24 worker machine
POSITION_NODES = int(E("POSITION_NODES", 0))
# ten lines to depth 30 took 44M to 137M nodes on hard positions, a few minutes on one core
POSITION_DEPTH = int(E("POSITION_DEPTH", 0))
DEPTH_NODE_CAP = int(E("DEPTH_NODE_CAP", 2_000_000_000))
# windows 11 keeps background work like this on the efficiency cores. opting out
# of power throttling gave several times the throughput in one measurement
HIGH_QOS = E("HIGH_QOS", "0") == "1"
# second job, relabel mayflys own mistakes deeper. off unless HARD=1
HARD = E("HARD", "0") == "1"
HARD_LABEL = E("HARD_LABEL", "1") == "1"
_DIR = os.path.dirname(STATE)
HARD_IN = E("HARD_IN", os.path.join(_DIR, "hard_queue.txt"))
CRIT_IN = E("CRIT_IN", os.path.join(_DIR, "crit_queue.txt"))
HARD_STATE = E("HARD_STATE", os.path.join(_DIR, ".hard_labelled.json"))
CRIT_STATE = E("CRIT_STATE", os.path.join(_DIR, ".crit_labelled.json"))
HARD_OUT = E("HARD_OUT", OUT)
HARD_PREFIX = E("HARD_PREFIX", "dh")
HARD_NODES = int(E("HARD_NODES", 24_000_000))
HARD_SHARE = float(E("HARD_SHARE", 0.3))
# for a chain of labelling stages at increasing depth
HANDOFF = E("HANDOFF", "")
BASE_NODES = POSITION_NODES or 6_000_000
# a hard batch lasts about as long as a main one, four times the search on a quarter of the positions
HARD_CHUNK = int(E("HARD_CHUNK", max(WORKERS, int(int(E("CHUNK", 20000)) * BASE_NODES / HARD_NODES))))
# a check measures one move alone, at a quarter of the usual budget
CHECK_NODES = int(E("CHECK_NODES", max(1, BASE_NODES // 4)))
MAIN_JOB = {"name": "main", "out": OUT, "prefix": PREFIX, "state": STATE, "nodes": POSITION_NODES,
            "seconds": POSITION_SECONDS, "depth": POSITION_DEPTH}
HARD_JOB = {"name": "hard", "out": HARD_OUT, "prefix": HARD_PREFIX, "state": HARD_STATE, "nodes": HARD_NODES,
            "seconds": POSITION_SECONDS, "src": HARD_IN, "depth": 0}
CRIT_JOB = dict(HARD_JOB, name="crit", state=CRIT_STATE, src=CRIT_IN)


def hand_off(todo, found):
    tagged = [l for l in todo if l and ("|deep|" in l or "|check|" in l)]
    mine = [l for l in (found or []) if "|deep|" in l or "|check|" in l]
    skip = {l.split("|")[0] for l in tagged + mine}
    plain, seen = [], set()
    for l in todo:
        fen = l.split("|")[0].strip() if l else ""
        if fen and fen not in skip and fen not in seen:
            seen.add(fen)
            plain.append(fen)
    out = tagged + mine + plain
    if out:
        with open(HANDOFF, "a", encoding="utf-8") as fh:
            fh.write("\n".join(out) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    return len(tagged) + len(mine), len(plain)


def high_qos(pid):
    if not HIGH_QOS or os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes as wt

        class State(ctypes.Structure):
            _fields_ = [("Version", wt.ULONG), ("ControlMask", wt.ULONG), ("StateMask", wt.ULONG)]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wt.HANDLE
        h = k32.OpenProcess(0x0200 | 0x1000, False, int(pid))     # set information, query limited information
        if h:
            st = State(1, 1, 0)                                     # version 1, execution speed controlled, never throttled
            k32.SetProcessInformation(h, 4, ctypes.byref(st), ctypes.sizeof(st))    # 4 is ProcessPowerThrottling
            k32.CloseHandle(h)
    except Exception:
        pass


def stockfish_path():
    if E("STOCKFISH"):
        return E("STOCKFISH")
    for name in ("label_stockfish_path.txt", "stockfish_path.txt"):
        p = os.path.join(HERE, name)
        if os.path.exists(p):
            return open(p).read().strip()
    raise SystemExit("no Stockfish named: set STOCKFISH or write label_stockfish_path.txt")


K_CHESSBENCH = 0.00368208     # ChessBench's win-probability curve, which the av corpus uses


def win_prob(score, turn):
    s = score.pov(turn)
    if s.is_mate():
        return 1.0 if s.mate() > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-K_CHESSBENCH * s.score()))


def worker(wid, lines, seconds, out_q, nodes=None, depth=0):
    import chess.engine
    from encode import board_to_ids, clock_and_ep   # not chess_net, which imports torch
    from moves import move_to_idx
    from pack_av import DT_AV, encode_av
    from hard_positions import GAP, parse
    sf = stockfish_path()
    budget = POSITION_NODES if nodes is None else int(nodes)
    limit = chess.engine.Limit(nodes=budget) if budget > 0 else chess.engine.Limit(time=seconds)
    alone = chess.engine.Limit(nodes=max(1, budget // 4)) if budget > 0 else chess.engine.Limit(time=seconds / 4)
    if depth > 0:
        limit = chess.engine.Limit(depth=depth, nodes=DEPTH_NODE_CAP)
        alone = chess.engine.Limit(depth=depth, nodes=DEPTH_NODE_CAP)
    check = chess.engine.Limit(nodes=CHECK_NODES)
    eng = chess.engine.SimpleEngine.popen_uci(sf)
    eng.configure({"Threads": 1, "Hash": 128})
    high_qos(os.getpid())
    high_qos(eng.transport.get_pid())
    rows, done, failed = [], 0, 0
    logged = 0
    last_put = time.time()
    for line in lines:
        fen, uci, kind, best = parse(line) if "|" in line else (line, "", "", None)
        try:
            b = chess.Board(fen)
        except Exception:
            failed += 1
            continue
        legal = list(b.legal_moves)
        if not legal or b.is_game_over():
            failed += 1                      # consumed with nothing to label, counted rather than lost
            continue
        own = None
        if uci:
            try:
                own = chess.Move.from_uci(uci)
            except ValueError:
                own = None
            if own not in legal:
                own = None
        infos, extra = [], None              # extra is mayflys own move and its score, when the top moves leave it out
        try:
            cleared = False                  # a check whose move turned out fine is consumed with nothing written
            if kind == "check" and own is not None:
                got = eng.analyse(b, check, root_moves=[own])
                got = got[0] if isinstance(got, list) else got
                cleared = "score" in got and best is not None and best - win_prob(got["score"], b.turn) < GAP
            if not cleared:
                infos = eng.analyse(b, limit,
                                    multipv=min(MULTIPV, len(legal)) if MULTIPV > 0 else len(legal))
                if isinstance(infos, dict):
                    infos = [infos]
                if kind and own is not None and own not in {i["pv"][0] for i in infos if i.get("pv")}:
                    got = eng.analyse(b, alone, root_moves=[own])
                    got = got[0] if isinstance(got, list) else got
                    if "score" in got:
                        extra = (own, got["score"])
        except Exception as e:
            # restart a Stockfish that died, or every position left in this stripe would fail
            failed += 1
            logged += 1
            if logged <= 20:
                try:
                    with open(ERRORS, "a", encoding="utf-8") as fh:
                        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} worker {wid}: {type(e).__name__}: "
                                 f"{str(e)[:200]!r} | {fen}" + "\n")
                except OSError:
                    pass
            try:
                eng.quit()
            except Exception:
                pass
            try:
                eng = chess.engine.SimpleEngine.popen_uci(sf)
                eng.configure({"Threads": 1, "Hash": 128})
                high_qos(eng.transport.get_pid())
            except Exception:
                pass
            continue
        ids, cast, flip = board_to_ids(b)
        hm, ep = clock_and_ep(b, flip)
        bits = (int(cast[0]) | (int(cast[1]) << 1) | (int(cast[2]) << 2) | (int(cast[3]) << 3))
        scored = [(i["pv"][0], i["score"]) for i in infos if i.get("pv") and "score" in i]
        if extra is not None:
            scored.append(extra)
        for mv, score in scored:
            row = np.zeros(1, DT_AV)[0]
            encode_av(ids, [bits & 1, (bits >> 1) & 1, (bits >> 2) & 1, (bits >> 3) & 1],
                      move_to_idx(mv, flip), win_prob(score, b.turn),
                      (1 if mv.promotion else 0) | 6, row, hm=hm, ep=ep)
            rows.append(row.tobytes())
        done += 1
        # report every few hundred rows or every minute, so a quiet worker means a wedged engine
        if len(rows) >= 500 or time.time() - last_put > 60:
            out_q.put((wid, done, failed, b"".join(rows)))
            rows, done, failed = [], 0, 0
            last_put = time.time()
    eng.quit()
    out_q.put((wid, done, failed, b"".join(rows)))
    out_q.put((wid, None, None, None))


def label_batch(todo, start, job=None, keep=None):
    from pack_av import ShardWriter, REC_AV
    job = job or MAIN_JOB
    sw = ShardWriter(job["out"], job["prefix"], SHARD)
    q = mp.Queue(maxsize=WORKERS * 2)
    procs = []
    for k in range(WORKERS):
        p = mp.Process(target=worker, args=(k, todo[k::WORKERS], job["seconds"], q, job["nodes"],
                                                    job.get("depth", 0)), daemon=True)
        p.start()
        procs.append(p)
    note_workers([p.pid for p in procs])

    live, done, failed, pairs = WORKERS, 0, 0, 0
    per = [0] * WORKERS
    t0 = last = last_progress = time.time()
    while live:
        try:
            wid, d, f, blob = q.get(timeout=60)
            last_progress = time.time()
        except _queue.Empty:
            # workers that died without sending their sentinel must not strand this loop
            alive = sum(1 for p in procs if p.is_alive())
            if alive == 0:
                print(f"  every worker is gone with {live} still unaccounted for, "
                      f"ending this batch early", flush=True)
                break
            # alive is not working, a worker blocked inside a hung Stockfish never reports
            idle = time.time() - last_progress
            if idle > STALL_MINUTES * 60:
                print(f"  nothing reported in {idle/60:.0f} minutes with {alive} worker(s) still "
                      f"alive: an engine has wedged. Ending the batch.", flush=True)
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                break
            continue
        if d is None:
            live -= 1
            continue
        done += d
        failed += f
        per[wid] += d + f
        if blob:
            sw.write_raw(blob)
            pairs += len(blob) // REC_AV
            if keep is not None:
                keep.append(blob)
        if time.time() - last > 120:
            last = time.time()
            el = time.time() - t0
            print(f"  {done:,}/{len(todo):,} positions, {pairs:,} action values, "
                  f"{done/max(el,1)*86400:,.0f} a day, {failed} failed, {live} workers",
                  flush=True)
            if start is not None:
                save_state(start + done + failed, job["state"])
    sw.close()
    for p in procs:
        p.join(timeout=10)
    # a stripe cut short is finished here, not skipped. the first
    # unreported position may be what wedged it, so it counts as failed
    cut = [k for k in range(WORKERS) if per[k] < len(todo[k::WORKERS])]
    if start is None or (cut and not (done or failed)):
        return done, pairs, failed, time.time() - t0
    if cut:
        rest = [x for k in cut for x in todo[k::WORKERS][per[k] + 1:]]
        print(f"  {len(cut)} stripe(s) cut short, labelling their other {len(rest):,} "
              f"positions with a fresh pool", flush=True)
        d2, p2, f2, _ = label_batch(rest, None, job, keep) if rest else (0, 0, 0, 0)
        done, pairs, failed = done + d2, pairs + p2, failed + f2 + len(cut)
    save_state(start + len(todo), job["state"])
    return done, pairs, failed, time.time() - t0


def save_state(done, path=None):
    path = path or STATE
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump({"done": done, "at": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1)
    os.replace(tmp, path)


WORKERS_FILE = E("WORKERS_FILE", os.path.join(HERE, ".pid_deep_label_workers.txt"))


def note_workers(pids):
    try:
        with open(WORKERS_FILE, "w") as fh:
            json.dump({"parent": os.getpid(), "workers": pids}, fh)
    except OSError:
        pass


def orphans_of(last, procs, me):
    try:
        parent, mine = int(last["parent"]), {int(w) for w in last["workers"]}
    except (KeyError, TypeError, ValueError):
        return []
    if parent == me:
        return []
    tag = f"parent_pid={parent},"
    return sorted(pid for pid, cmd in procs
                  if pid in mine and pid != me and "multiprocessing.spawn" in (cmd or "")
                  and tag in (cmd or ""))


def reap_orphans():
    import subprocess as _sp
    try:
        last = json.load(open(WORKERS_FILE))
    except Exception:
        return
    ps = ("Get-CimInstance Win32_Process -Filter \"Name LIKE 'py%'\" | "
          "Select-Object ProcessId, CommandLine | ConvertTo-Json -Compress")
    try:
        out = _sp.run(["powershell", "-NoProfile", "-Command", ps],
                      capture_output=True, text=True, timeout=90).stdout
        rows = json.loads(out) if out.strip() else []
        rows = rows if isinstance(rows, list) else [rows]
        procs = [(int(r["ProcessId"]), r.get("CommandLine")) for r in rows]
    except Exception as e:
        print(f"  could not look for orphaned workers: {type(e).__name__}: {e}", flush=True)
        return
    killed = orphans_of(last, procs, os.getpid())
    for pid in killed:
        _sp.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=30)
    if killed:
        print(f"  reaped {len(killed)} orphaned worker(s) of labeller {last.get('parent')}",
              flush=True)


if __name__ == "__main__":
    reap_orphans()
    from pidfile import claim
    claim("deep_label")
    mp.freeze_support()
    src = sys.argv[1] if len(sys.argv) > 1 and os.path.exists(sys.argv[1]) else IN
    watch = E("WATCH", "0") == "1"
    poll = int(E("POLL", 300))
    budget = (f"depth {POSITION_DEPTH} on every line" if POSITION_DEPTH > 0 else
              f"{POSITION_NODES:,} nodes a position" if POSITION_NODES > 0 else f"{POSITION_SECONDS}s a position")
    print(f"{WORKERS} workers, {budget}, top {MULTIPV or 'every move'}"
          + (f", watching {os.path.basename(src)} every {poll}s" if watch else ""), flush=True)

    if HARD and not HARD_LABEL:
        print(f"hard positions found after each batch and written to {HARD_IN} and {CRIT_IN} for Kaggle; "
              f"none labelled here", flush=True)
    elif HARD:
        print(f"hard positions on: {HARD_NODES:,} nodes a position, {100 * HARD_SHARE:.0f}% of the time while the "
              f"main queue has work, batches of {HARD_CHUNK:,}, checks at {CHECK_NODES:,} nodes", flush=True)

    def pending(path, state, cap):
        try:
            fens = [l.strip() for l in open(path, encoding="utf-8") if l.strip()]
        except FileNotFoundError:
            fens = []
        try:
            start = json.load(open(state)).get("done", 0)
        except FileNotFoundError:
            start = 0
        except ValueError as e:
            # an unreadable place is not line zero, so stop rather than relabel everything
            raise SystemExit(f"{state} is unreadable ({e}); not relabelling from line 0")
        todo = fens[start:start + cap]
        # one label per position. self-play games repeat the opening
        # positions, so a repeat is blanked and counted as failed
        key = lambda f: f.split("|", 1)[0].rsplit(" ", 1)[0]
        known = {key(f) for f in fens[:start]} if todo else set()
        for i, f in enumerate(todo):
            if key(f) in known:
                todo[i] = ""
            known.add(key(f))
        return fens, start, todo, sum(1 for f in todo if not f)

    def queue_hard(lines):
        for path, part in ((HARD_IN, [l for l in lines if "|crit|" not in l]),
                           (CRIT_IN, [l for l in lines if "|crit|" in l])):
            if part:
                with open(path, "a", encoding="utf-8") as fh:
                    fh.write("\n".join(part) + "\n")
                    fh.flush()
                    os.fsync(fh.fileno())

    total_pos = total_pairs = 0
    spent = {"main": 0.0, "hard": 0.0}
    t_start = time.time()
    while True:
        fens, start, todo, repeats = pending(src, STATE, int(E("CHUNK", 20000)))
        job = None
        if HARD and HARD_LABEL:
            hard = pending(HARD_IN, HARD_STATE, HARD_CHUNK)
            behind = spent["hard"] < HARD_SHARE * (spent["hard"] + spent["main"])
            if hard[2] and (not todo or behind):
                job = ("hard", HARD_JOB) + hard
            elif not todo:
                crit = pending(CRIT_IN, CRIT_STATE, HARD_CHUNK)
                if crit[2]:
                    job = ("crit", CRIT_JOB) + crit
        if job is None and todo:
            job = ("main", MAIN_JOB, fens, start, todo, repeats)
        if job is None:
            if not watch:
                print("nothing to label")
                break
            # print while idle, since the supervisor reads a long silence as a wedged engine

            print(f"  idle: all {len(fens):,} positions labelled"
                  + (", and every hard one" if HARD and HARD_LABEL else "") + f", looking again in {poll}s", flush=True)
            time.sleep(poll)
            continue
        name, spec, jfens, jstart, jtodo, jrep = job
        print("")
        if name == "main":
            print(f"{len(jfens):,} positions available, {jstart:,} done, labelling {len(jtodo):,} "
                  f"({jrep:,} of them repeats, skipped and counted failed; "
                  f"{len(jtodo)*POSITION_SECONDS/WORKERS/3600:.1f}h at this rate)", flush=True)
        else:
            print(f"{name}: {len(jfens):,} queued, {jstart:,} done, labelling {len(jtodo):,} at "
                  f"{HARD_NODES:,} nodes ({jrep:,} repeats skipped)", flush=True)
        keep = [] if (HARD and name == "main") else None
        found = []
        d, pr, fl, el = label_batch(jtodo, jstart, spec, keep)
        if name != "crit":                 # crit runs only when nothing else waits, so it takes no share
            spent[name] += el
        total_pos += d
        total_pairs += pr
        print(f"  {'' if name == 'main' else name + ' '}batch done: {d:,} positions, {pr:,} action values, "
              f"{fl} failed, {el/3600:.2f}h  |  session total {total_pos:,} positions, "
              f"{total_pairs:,} action values in {(time.time()-t_start)/3600:.2f}h", flush=True)
        if keep is not None:
            from hard_positions import find
            from pack_av import DT_AV as _DT_AV
            try:
                lines, counts = find(jfens, jstart, jstart + len(jtodo), np.frombuffer(b"".join(keep), _DT_AV))
                found = lines
                queue_hard(lines)
                print(f"  hard positions: {counts['deep']:,} mistakes, {counts['check']:,} to check, "
                      f"{counts['crit']:,} only-move, of {counts['scanned']:,} labelled", flush=True)
            except Exception as e:            # a finder fault must never stop the labeller itself
                print(f"  hard positions not found this batch: {type(e).__name__}: {e}", flush=True)
        if HANDOFF and name == "main":
            try:
                n_m, n_p = hand_off(jtodo, found)
                print(f"  handed on: {n_m:,} mistakes first, then {n_p:,} positions -> {os.path.basename(HANDOFF)}",
                      flush=True)
            except Exception as e:            # a hand-off fault must never stop the labeller itself
                print(f"  not handed on this batch: {type(e).__name__}: {e}", flush=True)
        if not watch:
            break
    print("")
    print(f"{total_pos:,} positions, {total_pairs:,} action values, "
          f"{(time.time()-t_start)/3600:.2f}h")
