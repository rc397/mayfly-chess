import hashlib
import json
import os
import sys
import time
import weakref

import chess
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_DIR = os.environ.get("CPPSEARCH_DIR", HERE)
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)
try:
    import mayfly_cppsearch  # noqa: E402  (the build links one LibTorch version and loads only beside the matching torch)
    IMPORT_ERROR = None
except Exception as e:                       # another torch, or no build at all, so the Python search runs
    mayfly_cppsearch = None
    IMPORT_ERROR = f"{type(e).__name__}: {e}"

_KEYS = ("batch", "policy_temp", "q_n0", "c1", "c2", "explore_growth", "explore_base", "forcing", "forcing_after",
         "forcing_apart", "collide", "cache_progress", "fill_once", "draw_plies", "lcb", "lcb_alpha", "lcb_floor",
         "prior_fallback", "cache_size")
# auto, cuda or onnx. which network a version sealed with both may run, auto is the cuda net first
NET = os.environ.get("MAYFLY_NET", "auto").lower()
before_onnx = None       # uci.py's, run once before onnx runtime is imported
_WARNED = set()


def _warn(msg):
    if msg not in _WARNED:
        _WARNED.add(msg)
        print(f"[mcts_cpp] {msg}", file=sys.stderr, flush=True)


def covers(tree):
    if mayfly_cppsearch is None:
        return f"no mayfly_cppsearch ({IMPORT_ERROR})"
    if not tree.timing_fixes:
        return "timing_fixes"
    checks = (
        ("tree_policy", tree.tree_policy == "puct_v"),
        ("q_init", bool(tree.q_init)),
        ("virtual_mean", bool(tree.virtual_mean)),
        ("value_from_q", bool(tree.value_from_q)),
        ("mcgs", not tree.mcgs),
        ("pipeline", not tree.pipeline or hasattr(mayfly_cppsearch.Tree, "finish")),
        ("cache_evict", not getattr(tree, "cache_evict", False) or hasattr(mayfly_cppsearch, "CACHE_EVICT")),
        ("proofs", not tree.proofs),
        ("root_check", not tree.root_check),
        ("root_noise", not tree.root_noise),
        ("root_temp", tree.root_temp == 1.0),
        ("adaptive", not tree.adaptive),
        ("early_stop", not tree.early_stop),
        ("calibrate", not tree.calibrate),
        ("qdepth", not tree.qdepth),
        ("mlh", not tree.mlh),
        ("q_floor", not tree.q_floor),
        ("sigma_done", not tree.sigma_done),
        ("power_p", float(tree.power_p) == 1.0),
        ("castle_prior", tree.castle_prior == "king"),
        ("opponent", tree.opponent is None),
        ("open_temp", not tree.open_temp),
        ("mate_dist", not tree.mate_dist),
        ("fast_eval", not tree.fast_eval),
        ("r50_damp", not getattr(tree, "r50_damp", 0.0)),
        ("cache_clock", bool(getattr(tree, "cache_clock", True))),
    )
    for name, ok in checks:
        if not ok:
            return name
    return None


def _tb_live(tree):
    if not tree.use_tb:
        return False
    from mcts import tablebase
    return tablebase() is not None


def _settings(tree):
    from mcts import TB_PIECES
    cfg = {k: float(getattr(tree, k)) for k in _KEYS}
    cfg["use_tb"] = float(_tb_live(tree))
    cfg["tb_pieces"] = float(TB_PIECES)
    if tree.pipeline:                # only when on, so a tree without it is made exactly as before
        cfg["pipeline"] = float(tree.pipeline)
    if getattr(tree, "cache_evict", False):
        cfg["cache_evict"] = 1.0
    return cfg


def fingerprint(model):
    sd = model.state_dict()
    keys = [k for k in sd if sd[k].is_floating_point()]
    h = hashlib.sha1()
    for k in keys[:4] + keys[-4:]:
        h.update(k.replace("_orig_mod.", "").encode())
        h.update(sd[k].detach().flatten()[:32].float().cpu().numpy().tobytes())
    return h.hexdigest()


def _trace_candidates(tree):
    import paths
    out = []
    if getattr(tree, "cpp_ts", None):
        out.append(tree.cpp_ts)
    if os.environ.get("CPP_NET"):
        out.append(os.environ["CPP_NET"])
    ver = os.environ.get("VERSION")
    if ver:
        stem = os.path.splitext(os.path.basename(ver))[0] + ".cuda.ts"
        for d in (os.environ.get("VERSION_DIR"), paths.under("versions")):
            if d:
                out.append(os.path.join(d, stem))
    return out


def _cnw_candidates(tree):
    import paths
    out = []
    if getattr(tree, "cpp_cnw", None):
        out.append(tree.cpp_cnw)
    if os.environ.get("CPP_CNW"):
        out.append(os.environ["CPP_CNW"])
    ver = os.environ.get("VERSION")
    if ver:
        stem = os.path.splitext(os.path.basename(ver))[0] + ".cnw"
        for d in (os.environ.get("VERSION_DIR"), paths.under("versions"), paths.under("cudanet")):
            if d:
                out.append(os.path.join(d, stem))
    return out


def cnw_fingerprint(path):
    with open(path, "rb") as fh:
        if fh.read(8) != b"MFCNW001":
            return None
        n = int.from_bytes(fh.read(4), "little")
        return json.loads(fh.read(n).decode("utf-8")).get("fingerprint")


def _onnx_candidates(tree):
    import paths
    out = []
    if os.environ.get("CPP_ONNX"):
        out.append(os.environ["CPP_ONNX"])
    ver = os.environ.get("VERSION")
    if ver:
        stem = os.path.splitext(os.path.basename(ver))[0] + ".onnx"
        for d in (os.environ.get("VERSION_DIR"), paths.under("versions")):
            if d:
                out.append(os.path.join(d, stem))
    return out


def onnx_for(tree):
    # only without pytorch and only for a version sealed with onnx_net, the fingerprint is in the file
    if tree.model is not None or not getattr(tree, "onnx_net", False) or NET == "cuda":
        return None
    if getattr(tree, "_onnx_checked", False):
        return tree._onnx_path
    tree._onnx_checked, tree._onnx_path = True, None
    want = getattr(tree, "weights_fingerprint", None)
    if want:
        import onnx_net
        for p in _onnx_candidates(tree):
            if os.path.exists(p):
                if onnx_net.fingerprint(p) == want:
                    tree._onnx_path = p
                    break
                _warn(f"{p} is another network's file; not used")
    return tree._onnx_path


def _onnx(tree):
    path = onnx_for(tree)
    if path is None:
        return None
    if getattr(tree, "_onnx", None) is None:
        if before_onnx is not None:
            before_onnx()
        from onnx_net import OnnxNet
        n = int(tree.batch) if int(tree.pipeline) != 2 else max(1, int(tree.batch) // 2)
        tree._onnx = OnnxNet(path, tree.weights_fingerprint, n)
        _warn(f"onnx_net: {tree._onnx.where}, the network from {path}")
    return tree._onnx


def runtime(tree):
    # what runs the network, for the info string a gui shows
    if getattr(tree, "_onnx", None) is not None:
        return f"ONNX Runtime, {tree._onnx.where}"
    if tree.model is not None:
        return f"PyTorch on {tree.device}"
    ts = getattr(tree, "_cpp_ts_ok", None) or ""
    return "MayFly's CUDA net" if ts.endswith(".cnw") else "the LibTorch trace" if ts else "Python"


def call_secs(tree):
    # how long one network call through onnx runtime takes, over a second on slow graphics. the cuda net is quick
    # enough to leave out
    net = getattr(tree, "_onnx", None)
    return net.secs if net is not None else 0.0


def trace_for(tree):
    if tree.device == "cpu":
        return None
    want_cnw = bool(getattr(tree, "cuda_net", False))
    if tree.model is None:
        if NET == "onnx" and onnx_for(tree):
            return None
        # no PyTorch model in this process (the windows engine download). the .cnw
        # is used when its header carries the fingerprint the versions row records
        if getattr(tree, "_cpp_ts_checked", None) == want_cnw:
            return tree._cpp_ts_ok
        tree._cpp_ts_checked = want_cnw
        tree._cpp_ts_ok = None
        want = getattr(tree, "weights_fingerprint", None)
        if want_cnw and want:
            for cnw in _cnw_candidates(tree):
                try:
                    if os.path.exists(cnw) and cnw_fingerprint(cnw) == want:
                        _warn(f"cuda_net: the hand-tuned CUDA net from {cnw}")
                        tree._cpp_ts_ok = cnw
                        break
                except (OSError, ValueError) as e:
                    _warn(f"{cnw} unreadable ({type(e).__name__}); not used")
        return tree._cpp_ts_ok
    # a compiled net only has the cls heads
    if getattr(tree, "policy_head", "cls") != "cls" or getattr(tree, "q_head", "cls") != "cls":
        return None
    if getattr(tree, "_cpp_ts_checked", None) == want_cnw:
        return tree._cpp_ts_ok
    tree._cpp_ts_checked = want_cnw
    tree._cpp_ts_ok = None
    mine = None
    if want_cnw:
        for cnw in _cnw_candidates(tree):
            if not os.path.exists(cnw):
                continue
            mine = mine or fingerprint(tree.model)
            try:
                got = cnw_fingerprint(cnw)
            except (OSError, ValueError) as e:
                _warn(f"{cnw} unreadable ({type(e).__name__}); not used")
                continue
            if got == mine:
                _warn(f"cuda_net: the hand-tuned CUDA net from {cnw}")      # once, so a match's logs show which net ran
                tree._cpp_ts_ok = cnw
                return cnw
            _warn(f"{cnw} is another network's weight file; not used")
        _warn("cuda_net is on but no .cnw of this network was found: the LibTorch trace instead")
    for ts in _trace_candidates(tree):
        if not os.path.exists(ts):
            continue
        try:
            side = json.load(open(ts + ".json", encoding="utf-8"))
        except (OSError, ValueError):
            _warn(f"{ts} has no fingerprint (.json beside it); not used")
            continue
        mine = mine or fingerprint(tree.model)
        if side.get("fingerprint") == mine:
            tree._cpp_ts_ok = ts
            return ts
        _warn(f"{ts} is another network's trace; not used")
    return None


def _tree(tree):
    cfg = _settings(tree)
    ts = trace_for(tree)
    cfg["_ts"] = ts or ""
    if getattr(tree, "_cpp", None) is None or cfg != tree._cpp_cfg:
        ref = weakref.ref(tree)       # the C++ tree is not garbage-collected, so no strong cycle back to the MCTS
        ev = (lambda *a: _evaluate(ref(), *a))
        tb = (lambda fen: ref()._tb_value(chess.Board(fen)))
        if ts:
            try:
                tree._cpp = mayfly_cppsearch.Tree(cfg, None, tb, ts, "cuda", True)
            except RuntimeError as e:
                if not ts.endswith(".cnw") or not onnx_for(tree):
                    raise
                # no nvidia driver, or a card older than the kernels
                _warn(f"{e}. the network goes through onnx runtime instead")
                tree._cpp_ts_ok = None
                cfg["_ts"] = ""
                tree._cpp = mayfly_cppsearch.Tree(cfg, _onnx(tree), tb)
        else:
            tree._cpp = mayfly_cppsearch.Tree(cfg, _onnx(tree) or ev, tb)
        tree._cpp_cfg = cfg
        tree._cpp_live = False
    return tree._cpp


def _evaluate(tree, B, wide, ids, cast, hm, ep, I, M, widths):
    from mcts import _Cut, _oc_layout
    ids = np.frombuffer(ids, np.int64).reshape(B, 64).copy()
    cast = np.frombuffer(cast, np.float32).reshape(B, 4).copy()
    hm = np.frombuffer(hm, np.int64).copy()
    ep = np.frombuffer(ep, np.int64).copy()
    I = np.frombuffer(I, np.int64).reshape(B, wide).copy()
    M = np.frombuffer(M, np.uint8).reshape(B, wide).astype(bool)
    widths = [int(x) for x in np.frombuffer(widths, np.int32)]
    prep = {"nodes": [None] * B, "ids": ids, "cast": cast, "hm": hm, "ep": ep,
            "widths": widths, "I": I, "Ip": I, "M": M}
    if tree._oc_ok():
        L = ids.shape[1]
        o = _oc_layout(B, L, wide, False)
        blob = torch.empty(o[7], dtype=torch.long, pin_memory=True)
        a = blob.numpy()
        a[o[0]:o[1]].reshape(B, L)[:] = ids
        a[o[1]:o[2]].view(np.float32).reshape(B, 4)[:] = cast
        a[o[2]:o[3]] = hm
        a[o[3]:o[4]] = ep
        a[o[4]:o[5]].reshape(B, wide)[:] = I
        a[o[6]:o[7]].reshape(B, wide)[:] = M
        prep["oc"] = (blob, B, L, wide, False)
    pol, val, qv = tree._collect(tree._dispatch(prep))
    P = np.zeros((B, wide), np.float32)
    Q = np.zeros((B, wide), np.float32)
    for i in range(B):
        k = widths[i]
        row = pol[i]
        P[i, :k] = row.row if isinstance(row, _Cut) else np.asarray(row, np.float32)[I[i, :k]]
        Q[i, :k] = qv[i]
    return P.tobytes(), np.asarray(val, np.float32).tobytes(), Q.tobytes()


def _game(board):
    return board.root().fen(), [m.uci() for m in board.move_stack]


class RootView:
    __slots__ = ("N", "W", "V2", "F", "X", "Q0", "P", "sum_n", "q0w", "value", "expanded", "term", "moves",
                 "kids_n", "board")


def view(tree, board, moves=None):
    r = tree._cpp.root() if getattr(tree, "_cpp", None) is not None else None
    if r is None:
        return None
    v = RootView()
    f = lambda k: np.frombuffer(r[k], np.float32).copy()
    v.N, v.W, v.V2, v.F, v.X, v.Q0, v.P = f("N"), f("W"), f("V2"), f("F"), f("X"), f("Q0"), f("P")
    v.sum_n = r["sum_n"]
    v.q0w = r["q0w"]
    v.value = r["value"]
    v.expanded = bool(r["expanded"])
    v.term = r["term"]
    if moves is not None and len(moves) == len(r["moves"]):
        v.moves = moves
    else:
        v.moves = [chess.Move.from_uci(u) for u in r["moves"]]
    v.kids_n = r["kids_n"]
    v.board = board
    if not v.expanded:
        v.N = v.W = v.V2 = v.F = v.X = v.Q0 = v.P = None
    return v


def _completed(t, root):
    if root is None or root.N is None or not t.in_flight():
        return root
    seen = RootView()
    for k in RootView.__slots__:
        setattr(seen, k, getattr(root, k))
    seen.N = root.N - root.F
    seen.W = root.W - root.X
    return seen


def pv(tree, depth=12, first=None):
    return " ".join(tree._cpp.pv(-1 if first is None else int(first), int(depth)))


def tree_nodes(tree):
    return int(tree._cpp.tree_nodes())


def reset(tree):
    if getattr(tree, "_cpp", None) is not None:
        tree._cpp.reset()
    tree._cpp_live = False


def _sync(tree, before):
    now = tree._cpp.stats()
    # _dispatch has already counted these two when the pytorch net answers
    own = tree._cpp_cfg.get("_ts") or getattr(tree, "_onnx", None) is not None
    net = ("evals", "batches") if own else ()
    for k in net + ("cache_hits", "collisions", "repetitions", "lcb_overrode", "tablebase"):
        tree.stats[k] = tree.stats.get(k, 0) + int(now[k] - before[k])


def run_search(tree, board, visits=None, reuse=True, clear_abort=True, seconds=None, hard_seconds=None,
               max_nodes=None, crit_seconds=None):
    if clear_abort:
        tree.abort.clear()
    visits = visits or tree.visits
    before_stats = dict(tree.stats)
    if tree.book and len(board.move_stack) < tree.book_plies:
        from book import pick as book_pick
        bm = book_pick(board, tree.rng, tree.book_plies)
        if bm is not None and bm in board.legal_moves:
            tree.root = None
            tree._cpp_live = False
            tree.stats["book"] += 1
            return bm, {**tree._delta(before_stats), "visits": 0, "carried": 0, "move": bm,
                        "q": 0.0, "pv": bm.uci(), "top": [(bm.uci(), 0, 0.0)],
                        "proof": "opening book", "rows": [], "totals": dict(tree.stats)}
    proven = tree._proven_move(board)
    if proven is not None:
        mv, why = proven
        tree.root = None
        tree._cpp_live = False
        tree.stats["proven"] += 1
        return mv, {**tree._delta(before_stats), "visits": 0, "carried": 0, "move": mv,
                    "q": 1.0, "pv": mv.uci(), "top": [(mv.uci(), 0, 1.0)], "proof": why,
                    "rows": [], "totals": dict(tree.stats)}
    t_start = time.time()
    t = _tree(tree)
    cpp_before = t.stats()
    fen, moves = _game(board)
    carried = int(t.begin(fen, moves, bool(reuse) and getattr(tree, "_cpp_live", False)))
    tree._cpp_live = True
    rb = board.copy(stack=False)
    root = view(tree, rb)
    if (carried and root.expanded and tree.ponder_discount < 1.0
            and root.N is not None and root.N.sum() > 0):
        t.discount(max(0.0, float(tree.ponder_discount)), bool(tree.discount_q0))
        tree.stats["discounted"] += 1
    if t.needs_eval():
        t.expand_root()
    root = view(tree, rb)
    tree.root = root
    tree.tt = {}
    capped = False
    if max_nodes is not None:
        room = max(0, int(max_nodes) - int(t.tree_nodes()))
        if room < visits:
            visits, capped = room, True
    target = root.sum_n + visits
    budget = (seconds * tree.time_scale) if seconds is not None else None
    deadline = (t_start + budget) if budget is not None else None
    hard = ((t_start + budget * (1.0 + max(0.0, tree.tm_extend_max)))
            if budget is not None else None)
    if budget and hard_seconds:
        hard = max(hard or 0.0, t_start + float(hard_seconds))
    crit = (t_start + float(crit_seconds)) if (budget and crit_seconds) else None
    tree._last_lead = None
    tree._root_allowed = None
    tree._gumbel = None
    tree._force = None
    stop, ext_kind = "visits", None
    n_start = root.sum_n
    base_end = deadline
    piped = bool(tree.pipeline)
    held = (lambda: t.held()) if piped else (lambda: 0.0)       # held collisions on the GPU are not visits
    seen = (lambda r: _completed(t, r)) if piped else (lambda r: r)
    try:
        while root.sum_n - held() < target and not tree.abort.is_set():
            if deadline is not None and time.time() >= deadline:
                opening = (tree.tm_open_spend < 1.0
                           and 2 * (board.fullmove_number - 1) + int(board.turn == chess.BLACK)
                           < tree.tm_open_plies)
                if (tree.tm_extend and not opening and hard is not None and time.time() < hard
                        and not tree._settled(seen(root), tree.tm_margin, 1.2)):
                    deadline = min(hard, max(deadline, time.time()) + budget * 0.25)
                    tree.stats["extended"] += 1
                    ext_kind = ext_kind or "close"
                    if crit is not None:
                        tree._unstable(seen(root))
                elif (crit is not None and tree.tm_extend and not opening and time.time() < crit
                        and tree._unstable(seen(root))):
                    deadline = min(crit, max(deadline, time.time()) + budget * 0.25)
                    tree.stats["extended"] += 1
                    tree.stats["unstable"] = tree.stats.get("unstable", 0) + 1
                    ext_kind = "unstable"
                else:
                    tree.stats["timed_out"] += 1
                    stop = "time" if ext_kind is None else f"time after {ext_kind} extensions"
                    break
            code = t.step(float(target), float(deadline) if deadline is not None else -1.0)
            if code == 2:
                break
            root = view(tree, rb, root.moves)
            tree.root = root
            if getattr(tree, "on_info", None) is not None:
                tree.on_info(root)
            if code == 1 and not piped:
                continue
            if (tree.tm_stop and budget and time.time() - t_start > 0.33 * budget
                    and tree._settled(seen(root), 2.0 * tree.tm_margin, 2.0)):
                tree.stats["banked"] += 1
                stop = "tm_stop"
                break
            if tree.tm_catchup > 0.0 and budget and base_end is not None and ext_kind is None:
                now = time.time()
                done = root.sum_n - held() - n_start
                if (now - t_start > 0.1 * budget and now < base_end and done >= 64
                        and len(root.moves) > 1):
                    left = done / max(now - t_start, 1e-6) * max(0.0, base_end - now)
                    top2 = np.sort(seen(root).N)[-2:]
                    if float(top2[1] - top2[0]) > tree.tm_catchup * left:
                        tree.stats["caught"] = tree.stats.get("caught", 0) + 1
                        stop = "catchup"
                        break
        if piped:
            t.finish()                    # the batch on the gpu is backed up, not thrown away
    except BaseException:
        if t.root() is None:
            tree.root = None              # a failure inside the walk dropped the tree there
            tree._cpp_live = False
        _sync(tree, cpp_before)
        raise
    root = view(tree, rb, root.moves)
    tree.root = root
    if tree.abort.is_set() and stop == "visits":
        stop = "abort"
    elif capped and root.sum_n >= target:
        stop = "memory ceiling"
    elif stop == "visits" and root.sum_n < target:
        stop = "saturated"
    if root.term is not None or not root.moves:
        _sync(tree, cpp_before)
        return None, {"visits": 0, "term": root.term}
    best = int(t.choose())
    _sync(tree, cpp_before)
    info = {
        **tree._delta(before_stats),
        "visits": int(root.sum_n),
        "carried": carried,
        "tree_nodes": int(t.tree_nodes()),
        "at_ceiling": bool(capped and root.sum_n >= target),
        "spent": round(time.time() - t_start, 3),
        "allowed": round(budget, 3) if budget is not None else None,
        "stop": stop,
        "move": root.moves[best],
        "q": float(root.W[best] / max(root.N[best], 1)),
        "pv": pv(tree, first=best),
        "totals": dict(tree.stats),
        "top": sorted(((root.moves[i].uci(), int(root.N[i]),
                        float(root.W[i] / max(root.N[i], 1)))
                       for i in range(len(root.moves))), key=lambda t_: -t_[1])[:5],
        "engine": "cpp" + ("+net" if trace_for(tree) else "+onnx" if getattr(tree, "_onnx", None) else ""),
    }
    info["rows"] = tree.explain(root)
    return root.moves[best], info


def export_trace(ckpt, out=None):
    out = out or os.path.splitext(ckpt)[0] + ".cuda.ts"
    net_dir = os.environ.get("CPP_NET_DIR", os.path.join(HERE, "cpp"))
    if net_dir not in sys.path:
        sys.path.insert(0, net_dir)
    import export_ts
    if not os.path.exists(out):
        export_ts.trace("cuda", out, ckpt)
    m = export_ts.load_v5(ckpt, "cpu")
    with open(out + ".json", "w", encoding="utf-8") as fh:
        json.dump({"fingerprint": fingerprint(m), "ckpt": os.path.abspath(ckpt),
                   "made": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1)
    return out


def _cpp_mcts():
    from mcts import MCTS

    class CppMCTS(MCTS):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.engine = "cpp"

    return CppMCTS


def __getattr__(name):           # so CppMCTS can be imported without importing mcts at module import
    if name == "CppMCTS":
        return _cpp_mcts()
    raise AttributeError(name)
