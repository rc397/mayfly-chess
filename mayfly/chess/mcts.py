import gc, os, sys, math, time, json, threading
import numpy as np
import chess
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from chess_net import board_to_ids, move_to_idx, clock_and_ep
from encode import encode_keys
import paths

E = os.environ.get

# compiled pick, same float32 numbers as _pick_fast bit for bit
NATIVE_PICK = None
if E("MCTS_NATIVE", "1") == "1":
    try:
        from mayfly_pick import pick as NATIVE_PICK
    except ImportError:
        NATIVE_PICK = None

AUTOCAST_GRAPH_OK = E("AUTOCAST_GRAPH", "0") == "1"

# no cycles in the tree so refcounting frees it all, gc only scans and can pause for a second
_GC_LOCK = threading.Lock()
_GC_HELD = [0, True]      # searches holding it off, was it on before the first


def _gc_hold():
    with _GC_LOCK:
        if _GC_HELD[0] == 0:
            _GC_HELD[1] = gc.isenabled()
            gc.disable()
        _GC_HELD[0] += 1
        gc.freeze()


def _gc_release():
    with _GC_LOCK:
        gc.freeze()
        _GC_HELD[0] -= 1
        if _GC_HELD[0] == 0 and _GC_HELD[1]:
            gc.enable()


def _bf16_copies(model):
    out = {}
    for mname, mod in model.named_modules():
        names = (("weight", "bias") if isinstance(mod, torch.nn.Linear) else
                 ("in_proj_weight", "in_proj_bias") if isinstance(mod, torch.nn.MultiheadAttention) else ())
        for pn in names:
            p = getattr(mod, pn, None)
            if p is not None:
                out[f"{mname}.{pn}" if mname else pn] = p.detach().to(torch.bfloat16)
    return out


# checked against python-chess on first load, any disagreement and we stay on python-chess
_NATIVE_MOVES = [None, False]
_NATIVE_LOCK = threading.Lock()
_NATIVE_CHECK_FENS = (
    chess.STARTING_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/8/3p4/KPp4r/1R2Pp1k/8/6P1/8 b - e3 0 1",
    "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
)


def _native_agrees(mod):
    import random
    boards = []
    for fen in _NATIVE_CHECK_FENS:
        b = chess.Board(fen)
        boards.append(b)
        for m in list(b.legal_moves):
            c = b.copy(stack=False)
            c.push(m)
            boards.append(c)
    rng, b = random.Random(20261002), chess.Board()
    for _ in range(400):
        moves = list(b.legal_moves)
        if not moves or b.halfmove_clock >= 100:
            b = chess.Board()
            continue
        b.push(rng.choice(moves))
        boards.append(b.copy(stack=False))
    for b in boards:
        key = b._transposition_key()
        mv, ix, fl = mod.legal(key)
        ref = list(b.legal_moves)
        flip = b.turn == chess.BLACK
        if (mv != ref or ix.dtype != np.int64 or list(ix) != [move_to_idx(m, flip) for m in ref]
                or bool(fl & 1) != b.is_check() or bool(fl & 2) != b.is_insufficient_material()
                or list(mod.forcing(key)) != [int(b.is_capture(m) or b.gives_check(m)) for m in ref]):
            return False
        ids, cast, hm, ep = mod.encode([key], [b.halfmove_clock])
        rids, rcast, rhm, rep = encode_keys([key], [b.halfmove_clock])
        if not (np.array_equal(ids, rids) and ids.dtype == np.asarray(rids).dtype
                and np.array_equal(cast, rcast) and cast.dtype == np.asarray(rcast).dtype
                and list(hm) == list(rhm) and list(ep) == list(rep)):
            return False
    return True


def _native_moves():
    if _NATIVE_MOVES[1]:
        return _NATIVE_MOVES[0]
    with _NATIVE_LOCK:
        if _NATIVE_MOVES[1]:
            return _NATIVE_MOVES[0]
        mod = None
        if E("MCTS_NATIVE", "1") == "1":
            try:
                import mayfly_movegen as mod
                promos = (None, None, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
                tab, iw, ib = [], [], []
                for p in range(6):                       # code = promotion * 4096 + from * 64 + to
                    for f in range(64):
                        for t in range(64):
                            m = chess.Move(f, t, promos[p])
                            tab.append(m)
                            iw.append(move_to_idx(m, False))
                            ib.append(move_to_idx(m, True))
                mod.init(tab, iw, ib, list(chess.BB_KNIGHT_ATTACKS), list(chess.BB_KING_ATTACKS),
                         list(chess.BB_PAWN_ATTACKS[0]), list(chess.BB_PAWN_ATTACKS[1]),
                         [chess.BB_RAYS[a][b] for a in range(64) for b in range(64)])
                if not _native_agrees(mod):
                    print("[mcts] the compiled move generator disagrees with python-chess; python-chess it is",
                          file=sys.stderr, flush=True)
                    mod = None
            except Exception as e:
                print(f"[mcts] no compiled move generator ({type(e).__name__}: {e}); python-chess it is",
                      file=sys.stderr, flush=True)
                mod = None
        _NATIVE_MOVES[0], _NATIVE_MOVES[1] = mod, True
        return mod


# compiled walk, only used where its exact
_NATIVE_WALK = [None, False]
_NATIVE_PRIOR = [None]


def _prior_agrees(mod):
    rng = np.random.default_rng(20261002)
    x = -np.abs(rng.standard_normal(20000)) * rng.choice([0.5, 4.0, 16.0, 60.0], 20000)
    if not np.array_equal(np.exp(x), mod.check_exp(x)):
        return False
    for n in list(range(1, 300)) + [511, 1024, 4162]:
        a = rng.standard_normal(n) * 5.0
        e = np.exp(a - a.max())
        if float(np.add.reduce(a)) != mod.check_sum(a) or float(e.sum()) != mod.check_sum(e):
            return False
    for _ in range(3000):
        k = int(rng.integers(1, 120))
        lg = (rng.standard_normal(4162) * float(rng.choice([0.5, 2.0, 6.0, 14.0]))).astype(np.float32)
        idx = rng.choice(4162, k, replace=False).astype(np.int64)
        for temp in (1.0, 0.889688):
            z = lg[idx].astype(np.float64)
            if temp != 1.0:
                z /= temp
            z -= z.max()
            p = np.exp(z)
            got = mod.expand_rows(lg, idx, temp, k)
            if (got is None or got[0].dtype != np.float32
                    or not np.array_equal(got[0], (p / p.sum()).astype(np.float32))
                    or any(r.dtype != np.float32 or r.shape != (k,) or r.any() for r in got[1:])):
                return False
    return True


def _native_walk():
    if _NATIVE_WALK[1]:
        return _NATIVE_WALK[0]
    with _NATIVE_LOCK:
        if _NATIVE_WALK[1]:
            return _NATIVE_WALK[0]
        mod = None
        if E("MCTS_NATIVE", "1") == "1":
            try:
                import mayfly_walk as mod
                mod.setup(Node)
                if _prior_agrees(mod):
                    _NATIVE_PRIOR[0] = mod.expand_rows
                else:
                    print("[mcts] the compiled prior disagrees with numpy on this machine; numpy's it is",
                          file=sys.stderr, flush=True)
            except Exception as e:
                print(f"[mcts] no compiled walk ({type(e).__name__}: {e}); the Python walk it is",
                      file=sys.stderr, flush=True)
                mod = None
                _NATIVE_PRIOR[0] = None
        _NATIVE_WALK[0], _NATIVE_WALK[1] = mod, True
        return mod

# 2.0 halves the collisions vs 1.0. move quality was flat so this is tidiness, not strength
VIRTUAL_LOSS = 2.0

# material only, just has to notice a leaf hangs something
_PIECE_VAL = {chess.PAWN: 1.0, chess.KNIGHT: 3.0, chess.BISHOP: 3.25,
              chess.ROOK: 5.0, chess.QUEEN: 9.0}


def _material(board):
    t = board.turn
    s = 0.0
    for pt, v in _PIECE_VAL.items():
        s += v * (len(board.pieces(pt, t)) - len(board.pieces(pt, not t)))
    return s


def policy_index(board, moves, flip, castle="king"):
    if castle not in ("king", "rook"):
        raise ValueError(f"unknown castle_prior {castle!r}")
    idx = np.fromiter((move_to_idx(m, flip) for m in moves), np.int64, len(moves))
    if castle == "rook" and board.castling_rights:
        for i, m in enumerate(moves):
            if board.is_castling(m):
                file = 7 if board.is_kingside_castling(m) else 0
                rook = chess.square(file, chess.square_rank(m.from_square))
                idx[i] = move_to_idx(chess.Move(m.from_square, rook), flip)
    return idx


# an edge that already agrees with the shared node within Q_EPS is left alone
Q_EPS = float(E("Q_EPS", 0.01))
# p = 1 is the plain mean, p to infinity is the max
POWER_P = float(E("POWER_P", 1.0))

# sealed per release, never changes. only settings that change which move comes back
SEARCH_KEYS = ("c_puct", "fpu", "vl", "policy_temp", "value_from_q",
               "power_p", "mcgs", "qdepth", "qweight", "adaptive", "early_stop", "calibrate",
               "tree_policy", "c1", "c2", "fpu_root", "fpu_dynamic", "fpu_gain", "time_scale",
               "gumbel_m", "gumbel_c_visit", "gumbel_c_scale",
               "root_mate", "tb_dtz", "ponder_discount",
               "lcb", "lcb_floor", "lcb_alpha", "virtual_mean", "proofs", "tb_rule50",
               "draw_plies", "q_init", "q_n0", "fpu_base", "root_check", "root_check_margin",
               "root_check_share",
               "policy_head", "q_head",
               "tm_extend", "tm_stop", "tm_margin", "tm_extend_max", "tm_parity", "tm_deep",
               "tm_open_spend", "tm_open_plies",
               "book", "book_plies",
               "open_temp", "open_plies", "open_floor", "open_margin", "collide",
               "cache_progress",
               "castle_prior", "discount_q0", "cache_clock", "prior_fallback", "fill_once",
               "use_tb",
               "tm_catchup", "r50_damp", "root_temp",
               "mlh", "mlh_threshold", "mlh_slope", "mlh_cap", "mlh_const", "mlh_lin", "mlh_sq",
               "mate_dist",
               "pipeline",
               "explore_growth", "explore_base",
               "sigma_done",
               "q_floor", "forcing", "forcing_after",
               "forcing_apart",
               "native_pick",
               "autocast_graph",
               "timing_fixes",
               "tm_short_sudden",
               "sw25_one_copy",
               "engine",
               "cuda_net",
               "cache_evict",
               "onnx_net")

class _Cut:
    __slots__ = ("row",)

    def __init__(self, row):
        self.row = row


def _oc_layout(B, L, W, sep):
    o_ids = 0
    o_cast = o_ids + B * L
    o_hm = o_cast + B * 2
    o_ep = o_hm + B
    o_I = o_ep + B
    o_Ip = o_I + B * W
    o_M = o_Ip + (B * W if sep else 0)
    return o_ids, o_cast, o_hm, o_ep, o_I, o_Ip, o_M, o_M + B * W


# quantile matching, a regression would squeeze the
# quiet band more. monotone so siblings never reorder
CALIB_FILE = os.path.join(HERE, "value_calib.json")
_CALIB = None


def calibration(path=None):
    global _CALIB
    if _CALIB is None or path:
        try:
            with open(path or CALIB_FILE, encoding="utf-8-sig") as fh:
                d = json.load(fh)
            xs = np.asarray(d["xs"], np.float64)
            ys = np.asarray(d["ys"], np.float64)
            got = (xs, ys) if len(xs) >= 2 and bool(np.all(np.diff(xs) > 0)) else ()
        except (OSError, ValueError, KeyError):
            got = ()
        if path:
            return got
        _CALIB = got
    return _CALIB

# for versions frozen before settings got recorded
PINNED = {
    1: {"vl": 1.0},
}


_T_ISF = None


def _t_quantile(alpha, df):
    global _T_ISF
    if _T_ISF is None:
        from scipy.stats import t as _student
        _T_ISF = _student.isf
    return np.asarray(_T_ISF(alpha, df), np.float64)


def versions_on_disk(vdir=None):
    vdir = vdir or E("VERSION_DIR", paths.under("versions"))
    try:
        with open(os.path.join(vdir, "versions.json"), encoding="utf-8-sig") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return []


def pinned_search(version, vdir=None):
    if version is None:
        return {}
    for r in versions_on_disk(vdir):
        if r.get("file") == version or r.get("version") == version:
            got = r.get("search")
            if got:
                return {k: v for k, v in got.items() if k in SEARCH_KEYS}
            num = int(r.get("version", 0))
            if num in PINNED:
                return dict(PINNED[num])
            print(f"  WARNING: MayFly v{num} has no sealed search and is playing today's "
                  f"defaults", file=sys.stderr, flush=True)
            return {}
    return {}


def default_search():
    return MCTS(None, "cpu").settings()


# one handle behind a lock, python-chess doesnt say its reader is thread safe
TB_PATH = E("SYZYGY_DIR", paths.under("syzygy"))
TB_PIECES = int(E("TB_PIECES", 6))
_TB = None
_TB_TRIED = False
_TB_LOCK = threading.Lock()
# raw wdl and dtz, not verdicts. versions read the fifty move counter differently
_TB_CACHE = {}
_DTZ_CACHE = {}


def tablebase():
    global _TB, _TB_TRIED
    if _TB_TRIED:
        return _TB
    with _TB_LOCK:
        if not _TB_TRIED:
            try:
                import chess.syzygy
                dirs = [d for d in TB_PATH.split(os.pathsep) if d]
                if not dirs:
                    raise FileNotFoundError("no tablebase folder is set")
                _TB = chess.syzygy.open_tablebase(dirs[0])
                for d in dirs[1:]:
                    _TB.add_directory(d)
                # stderr not stdout, under uci.py stdout is the protocol
                print(f"[mcts] syzygy open at {TB_PATH}, exact play under {TB_PIECES+1} pieces",
                      file=sys.stderr, flush=True)
            except Exception as e:
                print(f"[mcts] no syzygy ({type(e).__name__}: {e}), the network plays endgames",
                      file=sys.stderr, flush=True)
                _TB = None
            # set last so a thread reading _TB_TRIED outside the lock never sees the None
            _TB_TRIED = True
    return _TB


def set_tablebase_path(path):
    global TB_PATH, _TB, _TB_TRIED
    with _TB_LOCK:
        if _TB is not None:
            try:
                _TB.close()
            except Exception:
                pass
        TB_PATH = path or ""
        _TB, _TB_TRIED = None, False
        _TB_CACHE.clear()
        _DTZ_CACHE.clear()


class Node:
    __slots__ = ("board", "moves", "idx", "P", "N", "W", "V2", "kids", "term", "sum_n",
                 "pending", "value", "key", "lo", "hi", "Q0", "F", "X", "q0w", "tempered",
                 "m0", "ML", "MN", "FM", "IX")

    def __init__(self, board, draw_plies=150, native=None):
        self.board = board
        self.key = board._transposition_key()
        # gen the legal moves once and read the game state off them, halves movegen
        flags = None
        if native is not None:
            try:
                self.moves, self.IX, flags = native.legal(self.key)
            except (OverflowError, TypeError):
                flags = None
        if flags is None:
            self.moves = list(board.legal_moves)
            self.IX = None
        self.idx = self.P = self.N = self.W = self.kids = None
        self.FM = None
        self.V2 = None
        # F is descents waiting on the net below each edge, X the provisional values they added to W
        self.F = self.X = None
        self.Q0 = None
        self.q0w = 1.0
        self.tempered = 1.0
        self.m0 = self.ML = self.MN = None
        self.sum_n = 0
        self.pending = False
        self.value = 0.0
        if not self.moves:
            self.term = -1.0 if ((flags & 1) if flags is not None else board.is_check()) else 0.0
        # 150 plies is the seventy five move rule (v1 to
        # v3), v4 draws at 100 where a draw gets claimed
        elif (((flags & 2) if flags is not None else board.is_insufficient_material())
              or board.halfmove_clock >= draw_plies):
            self.term = 0.0
        else:
            self.term = None
        # a repetition scores 0 by convention but stays unproven
        self.lo, self.hi = (self.term, self.term) if self.term is not None else (-1.0, 1.0)

    @property
    def expanded(self):
        return self.P is not None


class MCTS:
    def __init__(self, model, device=None, visits=800, batch=48, c_puct=1.75, fpu=0.33,
                 cache_size=400_000, policy_temp=0.889688, value_from_q=True):
        self.model = model
        self.device = str(device or next(model.parameters()).device)
        self.visits, self.batch = visits, batch
        self.c_puct, self.fpu, self.policy_temp = c_puct, fpu, policy_temp
        self.value_from_q = value_from_q
        self.power_p = float(E("POWER_P", POWER_P))
        self.mcgs = int(E("MCGS", "0"))
        self.tt = {}
        self.tt_cap = int(E("TT_CAP", 400_000))
        # off by default, costs real python time per leaf
        self.qdepth = int(E("LEAF_QSEARCH", 0))
        self.qweight = float(E("LEAF_QWEIGHT", 0.5))
        self.adaptive = E("ADAPTIVE_VISITS", "0") == "1"
        self.early_stop = E("EARLY_STOP", "0") == "1"
        self.calibrate = E("CALIBRATE", "0") == "1"
        # puct_v beat plain puct by about 90 elo at 200 visits
        self.tree_policy = E("TREE_POLICY", "puct_v")
        self.c1 = float(E("C1", 1.0236))
        # v5s q head spreads the top moves about 37 percent less than v4s, so 1.70513 x 0.629
        self.c2 = float(E("C2", 1.07))
        # katago uses 0.0 at the root where every child
        # should get a look. negative means same everywhere
        self.fpu_root = float(E("FPU_ROOT", 0.0))
        self.fpu_dynamic = E("FPU_DYNAMIC", "0") == "1"
        self.fpu_gain = float(E("FPU_GAIN", 1.0))
        # control for adaptive, part of its gain is just using more clock
        self.time_scale = float(E("TIME_SCALE", 1.0))
        self.gumbel_m = int(E("GUMBEL_M", 16))
        self.gumbel_c_visit = float(E("GUMBEL_C_VISIT", 50.0))
        self.gumbel_c_scale = float(E("GUMBEL_C_SCALE", 1.0))
        self.rng = np.random.default_rng(int(E("GUMBEL_SEED", 0)) or None)
        # the policy can rank a mate in one very low
        self.root_mate = E("ROOT_MATE", "1") == "1"
        self.tb_dtz = E("TB_DTZ", "1") == "1"
        self.ponder_discount = float(E("PONDER_DISCOUNT", 0.25))
        self.lcb = E("LCB", "1") == "1"
        self.lcb_floor = float(E("LCB_FLOOR", 0.0928919))
        self.lcb_alpha = float(E("LCB_ALPHA", 0.00184487))
        # pending visit counts in N but adds the edges own value to W, doesnt pretend the move lost
        self.virtual_mean = E("VIRTUAL_MEAN", "1") == "1"
        self.proofs = E("PROOFS", "0") == "1"
        # a tablebase win only counts if it zeroes in time, abs(dtz) + clock <= 100
        self.tb_rule50 = E("TB_RULE50", "1") == "1"
        self.draw_plies = int(E("DRAW_PLIES", 100))
        # without this a refutation with a tiny prior can get no visits at all
        self.q_init = E("Q_INIT", "1") == "1"
        self.q_n0 = float(E("Q_N0", 1.45229))
        # can lift an edge above fpu but never push it
        # below, the q head is sometimes confidently wrong
        self.q_floor = E("Q_FLOOR", "0") == "1"
        # many missed refutations are captures or checks. 4
        # visits from 8 costs about 5 percent of the visits
        self.forcing = int(E("FORCING", 4))
        self.forcing_after = int(E("FORCING_AFTER", 8))
        # a forced reply is usually bad for the opponent,
        # dont let it vote for the candidate at the root
        self.forcing_apart = E("FORCING_APART", "1") == "1"
        self._forced_pick = False
        self.native_pick = True
        self.fpu_base = E("FPU_BASE", "value")
        self.root_check = E("ROOT_CHECK", "0") == "1"
        self.root_check_margin = float(E("ROOT_CHECK_MARGIN", 0.3))
        self.root_check_share = float(E("ROOT_CHECK_SHARE", 0.2))
        self.policy_head = E("POLICY_HEAD", "cls")
        self.q_head = E("Q_HEAD", "cls")
        # time management below, none of it is read at fixed visits
        self.book = E("BOOK", "0") == "1"
        self.book_plies = int(E("BOOK_PLIES", 16))
        self.open_temp = float(E("OPEN_TEMP", 0.0))
        self.open_plies = int(E("OPEN_PLIES", 12))
        # off is the old way where a pass with no new leaf ended the search
        self.cache_progress = E("CACHE_PROGRESS", "1") == "1"
        # 0 unwinds and walks again, 1 keeps the virtual loss, 2 holds like lc0
        self.collide = int(E("COLLIDE", "2"))
        self._collided = None
        self.open_floor = float(E("OPEN_FLOOR", 0.02))
        self.open_margin = float(E("OPEN_MARGIN", 0.05))
        self.tm_extend = E("TM_EXTEND", "1") == "1"
        self.tm_stop = E("TM_STOP", "1") == "1"
        self.tm_margin = float(E("TM_MARGIN", 0.05))
        self.tm_open_spend = float(E("TM_OPEN_SPEND", 0.4))
        self.tm_open_plies = int(E("TM_OPEN_PLIES", 16))
        self.tm_parity = float(E("TM_PARITY", 1.0))
        self.tm_deep = float(E("TM_DEEP", 0.5))
        self.tm_extend_max = float(E("TM_EXTEND_MAX", 0.6))
        # at 1+0 the flat price reserves most of the clock so nearly every move goes instant
        self.tm_short_sudden = float(E("TM_SHORT_SUDDEN", 0.8))
        self._force = None
        self._root_allowed = None      # per search, not per tree
        self._gumbel = None
        self.cache, self.cache_size = {}, cache_size
        self.root = None
        self.on_info = None
        self.history = set()
        self.abort = threading.Event()
        self.fast_eval = E("FAST_EVAL", "0") == "1"
        # a batch of 48 mostly launches kernels one by one,
        # a cuda graph replays the pass as one launch
        self.cuda_graph = E("CUDA_GRAPH", "0") == "1"
        self.autocast_graph = True
        # none of these change a move at a given visit count, harness.py checks each
        self.timing_fixes = True
        self.sw25_one_copy = True
        # cpp is the same search in c++, about 1.3 to 1.5 times the visits a second
        self.engine = E("ENGINE", "cpp")
        self.cuda_net = E("CUDA_NET", "0") == "1"
        self.cache_evict = E("CACHE_EVICT", "0") == "1"
        # the network through onnx runtime when the cuda net cant run. off for v1 to v7, their rows dont have it
        self.onnx_net = E("ONNX_NET", "0") == "1"
        self._cpp = None
        self._cpp_cfg = None
        self._cpp_live = False
        self._search_ptrs = None
        self._nm = None
        self._wk = self._wkb = self._wku = self._wk_params = self._wk_cb = self._wkp = None
        self.model_dtype = torch.float32
        if self.fast_eval and self.model is not None and self.device != "cpu":
            self.model.to(torch.bfloat16)
            self.model_dtype = torch.bfloat16
        self._warm()
        # set by the board during a game, None everywhere else
        self.opponent = None
        self.opp_colour = None
        self.use_tb = E("TB", "1") == "1"
        self.castle_prior = E("CASTLE_PRIOR", "king")
        # without this the ponder discount gives the q prior more weight and refuted moves reopen
        self.discount_q0 = E("DISCOUNT_Q0", "1") == "1"
        # the net reads the halfmove clock so it has to be in the cache key
        self.cache_clock = E("CACHE_CLOCK", "1") == "1"
        # zero visits means argmax picks moves[0], play the priors favourite instead
        self.prior_fallback = E("PRIOR_FALLBACK", "1") == "1"
        # off is v1s double count, more and smaller batches
        self.fill_once = E("FILL_ONCE", "1") == "1"
        # reads visits not a value margin so it also fires in flat positions
        self.tm_catchup = float(E("TM_CATCHUP", 0.0))
        # like stockfish. the net already sees the counter so this may count it twice
        self.r50_damp = float(E("R50_DAMP", 0.0))
        self.root_temp = float(E("ROOT_TEMP", 1.0))
        # self-play only, no env var reaches it
        self.root_noise = 0.0
        self.noise_alpha = 10.83
        self.noise_rng = None
        self._noised = None
        # lc0s 0.8 gate never fires on this nets value scale
        self.mlh = E("MLH", "0") == "1"
        self.mlh_threshold = float(E("MLH_THRESHOLD", 0.4))
        self.mlh_slope = float(E("MLH_SLOPE", 0.0027))
        self.mlh_cap = float(E("MLH_CAP", 0.0345))
        self.mlh_const = float(E("MLH_CONST", 0.0))
        self.mlh_lin = float(E("MLH_LIN", 1.6521))
        self.mlh_sq = float(E("MLH_SQ", -0.6521))
        self._ml = None
        # every mate used to be worth exactly 1 so mate in 2 and mate in 9 read the same
        self.mate_dist = float(E("MATE_DIST", 0.0))
        # a search alone spends over half its time on the cpu while the gpu waits
        self.pipeline = int(E("PIPELINE", "0"))
        # lc0s base does nothing below tens of thousands of visits, tuned for this engine
        self.explore_growth = float(E("EXPLORE_GROWTH", 0.205868))
        self.explore_base = float(E("EXPLORE_BASE", 207.255))
        # N and W also hold walks in flight, which pulled an edges spread towards 0
        self.sigma_done = E("SIGMA_DONE", "0") == "1"
        self.vl = float(E("VIRTUAL_LOSS", VIRTUAL_LOSS))
        self.stats = {"evals": 0, "cache_hits": 0, "collisions": 0, "batches": 0,
                      "repetitions": 0, "tablebase": 0, "transpositions": 0, "early_stop": 0,
                      "timed_out": 0, "proven": 0, "discounted": 0, "solved": 0,
                      "lcb_overrode": 0, "root_checks": 0, "extended": 0, "banked": 0,
                      "book": 0}

    @torch.inference_mode()
    def _evaluate(self, nodes):
        return self._collect(self._dispatch(self._prepare(nodes)))

    # three parts so the pipelined search can do cpu
    # work between sending a batch and reading it back
    def _prepare(self, nodes):
        # the key already holds every bit board_to_ids reads, no board touched
        if self._nm is not None:
            ids, cast, hm, ep = self._nm.encode([n.key for n in nodes], [n.board.halfmove_clock for n in nodes])
        else:
            ids, cast, hm, ep = encode_keys([n.key for n in nodes],
                                            [n.board.halfmove_clock for n in nodes])
        prep = {"nodes": nodes, "ids": ids, "cast": cast, "hm": hm, "ep": ep}
        if self.value_from_q:
            # pad to the widest, mask the padding to -inf before the softmax
            widths = [len(n.moves) for n in nodes]
            wide = max(widths)
            I = np.zeros((len(nodes), wide), np.int64)
            M = np.zeros((len(nodes), wide), bool)
            Ip = I if self.castle_prior == "king" else np.zeros_like(I)
            for i, n in enumerate(nodes):
                flip = n.board.turn == chess.BLACK
                k = widths[i]
                I[i, :k] = (n.IX if n.IX is not None
                            else np.fromiter((move_to_idx(m, flip) for m in n.moves), np.int64, k))
                if Ip is not I:
                    Ip[i, :k] = policy_index(n.board, n.moves, flip, self.castle_prior)
                M[i, :k] = True
            prep.update(widths=widths, I=I, Ip=Ip, M=M)
        if self.opponent is not None and self.opp_colour is not None:
            prep["theirs"] = [float(n.board.turn == self.opp_colour) for n in nodes]
        if self._oc_ok() and "theirs" not in prep:
            # one pinned buffer, one async copy instead of six blocking ones
            B, L = ids.shape[0], ids.shape[1]
            W = prep["I"].shape[1]
            sep = prep["Ip"] is not prep["I"]
            o = _oc_layout(B, L, W, sep)
            blob = torch.empty(o[7], dtype=torch.long, pin_memory=True)
            a = blob.numpy()
            a[o[0]:o[1]].reshape(B, L)[:] = ids
            a[o[1]:o[2]].view(np.float32).reshape(B, 4)[:] = cast
            a[o[2]:o[3]] = hm
            a[o[3]:o[4]] = ep
            a[o[4]:o[5]].reshape(B, W)[:] = prep["I"]
            if sep:
                a[o[5]:o[6]].reshape(B, W)[:] = prep["Ip"]
            a[o[6]:o[7]].reshape(B, W)[:] = prep["M"]
            prep["oc"] = (blob, B, L, W, sep)
        return prep

    def _oc_ok(self):
        if not (self.sw25_one_copy and self.value_from_q and not self.fast_eval and self.device != "cpu"
                and not self.mlh and (self.opponent is None or self.opp_colour is None)):
            return None
        if self.autocast_graph and AUTOCAST_GRAPH_OK:
            return "graph" if self.timing_fixes else None
        return "eager"

    @torch.inference_mode()
    def _dispatch(self, prep):
        nodes = prep["nodes"]
        t_pass = time.perf_counter() if self.timing_fixes else None
        if self.fast_eval and self.model_dtype is not torch.bfloat16 and self.device != "cpu":
            self.model.to(torch.bfloat16)
            self.model_dtype = torch.bfloat16
            self.model._mayfly_cast = True
        elif (not self.fast_eval and self.device != "cpu"
              and getattr(next(self.model.parameters(), None), "dtype", None) is torch.bfloat16):
            # another trees fast_eval cast this shared net to
            # bfloat16, would silently play different numbers
            raise RuntimeError("this tree's network was cast to bfloat16 by another tree's "
                               "fast_eval; give that tree its own copy of the network")
        if "oc" in prep and self._oc_ok() and "theirs" not in prep:
            return self._dispatch_one_copy(prep, t_pass)
        L = lambda a: torch.tensor(a, dtype=torch.long, device=self.device)
        ids = torch.tensor(prep["ids"], dtype=torch.long, device=self.device)
        cast = torch.tensor(prep["cast"], device=self.device)
        hm, ep = L(prep["hm"]), L(prep["ep"])
        if self.value_from_q:
            It = torch.from_numpy(prep["I"]).to(self.device)
            Ipt = It if prep["Ip"] is prep["I"] else torch.from_numpy(prep["Ip"]).to(self.device)
            Mt = torch.from_numpy(prep["M"]).to(self.device)
        theirs = (torch.tensor(prep["theirs"], device=self.device).unsqueeze(1)
                  if "theirs" in prep else None)
        if self.fast_eval:
            # fixed size so the kernels see one shape. padding
            # rows copy the last board and get thrown away
            k = ids.shape[0]
            if k < self.batch:
                pad = self.batch - k
                ids = torch.cat([ids, ids[-1:].expand(pad, -1)], 0)
                cast = torch.cat([cast, cast[-1:].expand(pad, -1)], 0)
                hm = torch.cat([hm, hm[-1:].expand(pad)], 0)
                ep = torch.cat([ep, ep[-1:].expand(pad)], 0)
            if self.cuda_graph and self.device != "cpu":
                out = self._replay(ids, cast.to(self.model_dtype), hm, ep)
            else:
                out = self.model(ids, cast.to(self.model_dtype), hm, ep)
            if k < self.batch:
                out = {name: v[:k] for name, v in out.items()}
        elif self.autocast_graph and AUTOCAST_GRAPH_OK and self.device != "cpu":
            if self.timing_fixes:
                need = {"policy", "qvalue"}
                need |= {"policy_att"} if self.policy_head == "att" else set()
                need |= {"qvalue_att"} if self.q_head == "att" else set()
                need |= {"h"} if self.opponent is not None else set()
                need |= {"mleft"} if self.mlh else set()
                need |= set() if self.value_from_q else {"value"}
                out = self._replay_autocast_fast(ids, cast, hm, ep, need)
            else:
                out = self._replay_autocast(ids, cast, hm, ep)
        else:
            with torch.autocast("cuda", torch.bfloat16, enabled=(self.device != "cpu")):
                out = self.model(ids, cast, hm, ep)
        pk = "policy_att" if (self.policy_head == "att" and "policy_att" in out) else "policy"
        qk = "qvalue_att" if (self.q_head == "att" and "qvalue_att" in out) else "qvalue"
        if theirs is not None and any(prep["theirs"]):
            out[pk] = (out[pk].float()
                       + theirs * self.opponent.delta(out["h"].float()))
        h = {"nodes": nodes, "pol": out[pk].float()}
        # chessbench barely trains the value head, the action value head sees every record
        if self.value_from_q and out.get(qk) is not None:
            q = torch.sigmoid(out[qk].float())
            pl = out[pk].float()
            # policy weighted, not the max. the max of noisy action values is biased up
            w = torch.softmax(torch.gather(pl, 1, Ipt).masked_fill(~Mt, float("-inf")), -1)
            qg = torch.gather(q, 1, It)
            h["val"] = (w * qg).sum(1) * 2.0 - 1.0
            h["qg"] = qg * 2.0 - 1.0
            h["widths"] = prep["widths"]
        else:
            h["value"] = torch.sigmoid(out["value"].float())
        h["ml"] = ((out["mleft"].float() * 100.0).clamp(min=0.0)
                   if (self.mlh and out.get("mleft") is not None) else None)
        if t_pass is not None:
            self.stats["pass_s"] = self.stats.get("pass_s", 0.0) + (time.perf_counter() - t_pass)
        return h

    def _dispatch_one_copy(self, prep, t_pass):
        nodes = prep["nodes"]
        blob, B, L, W, sep = prep["oc"]
        o = _oc_layout(B, L, W, sep)
        dev = blob.to(self.device, non_blocking=True)
        ids = dev[o[0]:o[1]].view(B, L)
        cast = dev[o[1]:o[2]].view(torch.float32).view(B, 4)
        hm = dev[o[2]:o[3]]
        ep = dev[o[3]:o[4]]
        It = dev[o[4]:o[5]].view(B, W)
        Ipt = dev[o[5]:o[6]].view(B, W) if sep else It
        Mt = dev[o[6]:o[7]].view(B, W) != 0
        need = {"policy", "qvalue"}
        need |= {"policy_att"} if self.policy_head == "att" else set()
        need |= {"qvalue_att"} if self.q_head == "att" else set()

        def tail(out):
            pk = "policy_att" if (self.policy_head == "att" and "policy_att" in out) else "policy"
            qk = "qvalue_att" if (self.q_head == "att" and "qvalue_att" in out) else "qvalue"
            q = torch.sigmoid(out[qk].float())
            pg = torch.gather(out[pk].float(), 1, Ipt)
            w = torch.softmax(pg.masked_fill(~Mt, float("-inf")), -1)
            qg = torch.gather(q, 1, It)
            val = (w * qg).sum(1) * 2.0 - 1.0
            packed = torch.cat([pg, qg * 2.0 - 1.0, val.unsqueeze(1)], 1)
            host = torch.empty(packed.shape, dtype=torch.float32, pin_memory=True)
            host.copy_(packed, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            return host, ev

        if self._oc_ok() == "graph":
            res = self._replay_autocast_fast(ids, cast, hm, ep, need, tail=tail)
            host, ev = res[1] if isinstance(res, tuple) else tail(res)
        else:
            with torch.autocast("cuda", torch.bfloat16):
                host, ev = tail(self.model(ids, cast, hm, ep))
        h = {"nodes": nodes, "oc": (host, ev), "widths": prep["widths"], "ml": None}
        if t_pass is not None:
            self.stats["pass_s"] = self.stats.get("pass_s", 0.0) + (time.perf_counter() - t_pass)
        return h

    def _replay(self, ids, cast, hm, ep):
        # trees in threads can share one net and the same static tensors, hence the lock
        lock = self.model.__dict__.setdefault("_mayfly_graph_lock", threading.Lock())
        with lock:
            graphs = self.model.__dict__.setdefault("_mayfly_graphs", {})
            ptrs = (tuple(t.data_ptr() for t in self.model.parameters())
                    + tuple(t.data_ptr() for t in self.model.buffers()))
            key = (tuple(ids.shape), tuple(cast.shape), str(self.device))
            g = graphs.get(key)
            if g is not None and g["ptrs"] != ptrs:
                del graphs[key]
                g = None
            if g is None:
                g = {"ids": ids.clone(), "cast": cast.clone(), "hm": hm.clone(), "ep": ep.clone(),
                     "ptrs": ptrs}
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(3):              # warm-up off the capture, for the allocator and cuBLAS
                        self.model(g["ids"], g["cast"], g["hm"], g["ep"])
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    g["out"] = self.model(g["ids"], g["cast"], g["hm"], g["ep"])
                g["graph"] = graph
                graphs[key] = g
            g["ids"].copy_(ids)
            g["cast"].copy_(cast)
            g["hm"].copy_(hm)
            g["ep"].copy_(ep)
            g["graph"].replay()
            return {name: v.clone() for name, v in g["out"].items()}

    def _replay_autocast(self, ids, cast, hm, ep):
        lock = self.model.__dict__.setdefault("_mayfly_graph_lock", threading.Lock())
        with lock:
            graphs = self.model.__dict__.setdefault("_mayfly_ac_graphs", {})
            ptrs = (tuple(t.data_ptr() for t in self.model.parameters())
                    + tuple(t.data_ptr() for t in self.model.buffers()))
            if graphs and next(iter(graphs.values()))["ptrs"] != ptrs:
                graphs.clear()                      # the weights moved so every graph points at the old place
                self.model.__dict__.pop("_mayfly_ac_pool", None)
            key = (tuple(ids.shape), tuple(cast.shape), str(self.device))
            g = graphs.get(key)
            if g is None and "_mayfly_ac_failed" not in self.model.__dict__:
                try:
                    pool = self.model.__dict__.get("_mayfly_ac_pool")
                    if pool is None:
                        pool = self.model.__dict__["_mayfly_ac_pool"] = torch.cuda.graph_pool_handle()
                    g = {"ids": ids.clone(), "cast": cast.clone(), "hm": hm.clone(), "ep": ep.clone(),
                         "ptrs": ptrs}
                    side = torch.cuda.Stream()
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                            for _ in range(3 if not graphs else 1):
                                self.model(g["ids"], g["cast"], g["hm"], g["ep"])
                    torch.cuda.current_stream().wait_stream(side)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool):
                        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                            g["out"] = self.model(g["ids"], g["cast"], g["hm"], g["ep"])
                    g["graph"] = graph
                    graphs[key] = g
                except Exception as e:
                    # a failed capture costs speed, never a move. eager pass from here on
                    self.model.__dict__["_mayfly_ac_failed"] = f"{type(e).__name__}: {e}"
                    g = None
            if g is None:
                with torch.autocast("cuda", torch.bfloat16):
                    return self.model(ids, cast, hm, ep)
            g["ids"].copy_(ids)
            g["cast"].copy_(cast)
            g["hm"].copy_(hm)
            g["ep"].copy_(ep)
            g["graph"].replay()
            return {name: v.clone() for name, v in g["out"].items()}

    def _replay_autocast_fast(self, ids, cast, hm, ep, need, tail=None):
        lock = self.model.__dict__.setdefault("_mayfly_graph_lock", threading.Lock())
        with lock:
            ptrs = self._search_ptrs or (tuple(t.data_ptr() for t in self.model.parameters())
                                         + tuple(t.data_ptr() for t in self.model.buffers()))
            graphs = self.model.__dict__.setdefault("_mayfly_pc_graphs", {})
            pc = self.model.__dict__.get("_mayfly_pc_weights")
            if pc is None or pc["ptrs"] != ptrs:
                graphs.clear()
                self.model.__dict__.pop("_mayfly_pc_pool", None)
                pc = self.model.__dict__["_mayfly_pc_weights"] = {"ptrs": ptrs, "w": _bf16_copies(self.model)}
            key = (tuple(ids.shape), tuple(cast.shape), str(self.device))
            g = graphs.get(key)
            if g is None and "_mayfly_pc_failed" not in self.model.__dict__:
                try:
                    pool = self.model.__dict__.get("_mayfly_pc_pool")
                    if pool is None:
                        pool = self.model.__dict__["_mayfly_pc_pool"] = torch.cuda.graph_pool_handle()
                    g = {"ids": ids.clone(), "cast": cast.clone(), "hm": hm.clone(), "ep": ep.clone()}
                    w = pc["w"]
                    run = lambda: torch.func.functional_call(self.model, w, (g["ids"], g["cast"], g["hm"], g["ep"]))  # noqa: E731
                    side = torch.cuda.Stream()
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                            for _ in range(3 if not graphs else 1):
                                run()
                    torch.cuda.current_stream().wait_stream(side)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool):
                        with torch.autocast("cuda", torch.bfloat16, cache_enabled=False):
                            g["out"] = run()
                    g["graph"] = graph
                    graphs[key] = g
                except Exception as e:
                    self.model.__dict__["_mayfly_pc_failed"] = f"{type(e).__name__}: {e}"
                    g = None
            if g is not None:
                g["ids"].copy_(ids)
                g["cast"].copy_(cast)
                g["hm"].copy_(hm)
                g["ep"].copy_(ep)
                g["graph"].replay()
                if tail is not None:
                    return ("tail", tail(g["out"]))
                return {name: v.clone() for name, v in g["out"].items() if name in need}
        # outside the lock, its not re-entrant
        return self._replay_autocast(ids, cast, hm, ep)

    @torch.inference_mode()
    def _collect(self, h):
        nodes = h["nodes"]
        t_wait = time.perf_counter() if self.timing_fixes else None
        if "oc" in h:
            # copies, a view of the pinned buffer must never reach a node or the cache
            host, ev = h["oc"]
            ev.synchronize()
            if t_wait is not None:
                self.stats["wait_s"] = self.stats.get("wait_s", 0.0) + (time.perf_counter() - t_wait)
            arr = host.numpy()
            widths = h["widths"]
            W = (arr.shape[1] - 1) // 2
            pol = [_Cut(arr[i, :widths[i]].copy()) for i in range(len(nodes))]
            val = arr[:, 2 * W].copy()
            qv = [arr[i, W:W + widths[i]].astype(np.float32) for i in range(len(nodes))]
            self._ml = None
            self.stats["evals"] += len(nodes)
            self.stats["batches"] += 1
            return pol, val, qv
        pol = h["pol"].cpu().numpy()
        if t_wait is not None:
            # this is where the cpu waits for the gpu
            self.stats["wait_s"] = self.stats.get("wait_s", 0.0) + (time.perf_counter() - t_wait)
        if "val" in h:
            val = h["val"].cpu().numpy()
            qg = h["qg"].cpu().numpy()
            widths = h["widths"]
            qv = [qg[i, :widths[i]].astype(np.float32) for i in range(len(nodes))]
        else:
            val = h["value"].cpu().numpy() * 2.0 - 1.0
            qv = [None] * len(nodes)
        self._ml = h["ml"].cpu().numpy() if h["ml"] is not None else None
        self.stats["evals"] += len(nodes)
        self.stats["batches"] += 1
        return pol, val, qv

    def _proven_move(self, board):
        b = board.copy(stack=False)
        if self.root_mate:
            for mv in b.legal_moves:
                b.push(mv)
                mate = b.is_checkmate()
                b.pop()
                if mate:
                    return mv, "mate in one"
        if self.tb_dtz and self.use_tb:
            mv = self._tb_root_move(b)
            if mv is not None:
                return mv, "tablebase win, fastest to zero"
        return None

    def _tb_root_move(self, b):
        if chess.popcount(b.occupied) > TB_PIECES or b.castling_rights:
            return None
        tb = tablebase()
        if tb is None:
            return None
        try:
            with _TB_LOCK:
                if tb.probe_wdl(b) < 2:
                    return None
                best, best_d = None, None
                for mv in b.legal_moves:
                    zeroing = b.is_zeroing(mv)
                    b.push(mv)
                    if b.is_checkmate():
                        b.pop()
                        return mv
                    theirs = tb.probe_wdl(b)
                    d = None
                    if theirs <= -2:
                        # our move zeroes the counter itself, nothing is faster
                        d = 1 if zeroing else 1 + abs(tb.probe_dtz(b))
                    b.pop()
                    if d is not None and (best_d is None or d < best_d):
                        best, best_d = mv, d
                return best
        except Exception:
            return None

    def _tb_dtz(self, board):
        tb = tablebase()
        if tb is None:
            return None
        key = board._transposition_key()
        dtz = _DTZ_CACHE.get(key)
        if dtz is None:
            try:
                with _TB_LOCK:
                    dtz = tb.probe_dtz(board)
            except Exception:
                return None
            if len(_DTZ_CACHE) < 200_000:
                _DTZ_CACHE[key] = dtz
        return abs(int(dtz))

    def _tb_value(self, board):
        if not self.use_tb or chess.popcount(board.occupied) > TB_PIECES:
            return None
        if board.castling_rights:          # syzygy positions have no castling rights
            return None
        tb = tablebase()
        if tb is None:
            return None
        key = board._transposition_key()
        wdl = _TB_CACHE.get(key)
        if wdl is None:
            try:
                with _TB_LOCK:
                    wdl = tb.probe_wdl(board)
            except Exception:
                return None
            if len(_TB_CACHE) < 200_000:
                _TB_CACHE[key] = wdl
        if abs(wdl) < 2:
            return 0.0                     # a draw, a cursed win or a blessed loss
        clock = board.halfmove_clock
        if not self.tb_rule50 or clock == 0:
            return 1.0 if wdl > 0 else -1.0
        # counter already started, a win that zeroes too late is a draw
        dtz = _DTZ_CACHE.get(key)
        if dtz is None:
            try:
                with _TB_LOCK:
                    dtz = tb.probe_dtz(board)
            except Exception:
                return None
            if len(_DTZ_CACHE) < 200_000:
                _DTZ_CACHE[key] = dtz
        if abs(dtz) + clock > 100:
            return 0.0
        return 1.0 if wdl > 0 else -1.0

    def _expand(self, node, logits, value, q0=None, sliced=False, m0=None):
        if isinstance(logits, _Cut):
            logits, sliced = logits.row, True
        board = node.board
        moves = node.moves
        flip = board.turn == chess.BLACK
        idx = (node.IX if (node.IX is not None and self.castle_prior == "king")
               else policy_index(board, moves, flip, self.castle_prior))
        rows = (self._wkp(logits, None if sliced else idx, self.policy_temp, len(moves))
                if self._wkp is not None else None)
        if rows is None:
            z = (logits if sliced else logits[idx]).astype(np.float64)
            # a finite sum proves theres no NaN or inf, skip the two scans
            if (not (self.timing_fixes and math.isfinite(float(np.add.reduce(z))))
                    and (np.isnan(z).any() or np.isposinf(z).any())):
                # one NaN logit makes every prior NaN and argmax reads NaN as the best move
                z = np.where(np.isfinite(z), z, -np.inf)
                if not np.isfinite(z).any():
                    z = np.zeros_like(z)
        if not math.isfinite(float(value)):
            value = 0.0                    # a NaN leaf value would be every ancestors best move
        if (q0 is not None and not (self.timing_fixes and math.isfinite(float(np.add.reduce(q0))))
                and not np.isfinite(q0).all()):
            q0 = np.nan_to_num(np.asarray(q0, np.float32), nan=0.0, posinf=1.0, neginf=-1.0)
        if m0 is not None and not math.isfinite(float(m0)):
            m0 = None
        node.idx = idx
        if rows is None:
            if self.policy_temp != 1.0:
                z /= self.policy_temp
            z -= z.max()
            p = np.exp(z)
            node.P = (p / p.sum()).astype(np.float32)
            node.N = np.zeros(len(moves), np.float32)
            node.W = np.zeros(len(moves), np.float32)
            node.V2 = np.zeros(len(moves), np.float32)
            node.F = np.zeros(len(moves), np.float32)
            node.X = np.zeros(len(moves), np.float32)
        else:
            node.P, node.N, node.W, node.V2, node.F, node.X = rows
        if self.r50_damp > 0.0:
            h = board.halfmove_clock
            value = float(value) * max(0.0, 1.0 - self.r50_damp * h / 199.0)
            if q0 is not None:
                hk = np.array([0 if (board.is_capture(m)
                                     or board.piece_type_at(m.from_square) == chess.PAWN)
                               else h + 1 for m in moves], np.float32)
                q0 = (np.asarray(q0, np.float32)
                      * np.maximum(0.0, 1.0 - self.r50_damp * hk / 199.0)).astype(np.float32)
        node.Q0 = q0
        node.kids = [None] * len(moves)
        node.value = float(value)
        if self.mlh:
            node.m0 = None if m0 is None else float(m0)
            node.ML = np.zeros(len(moves), np.float32)
            node.MN = np.zeros(len(moves), np.float32)
        return float(value)

    def _sigma(self, node, n, w, visited):
        sd = np.ones_like(w)
        if node.V2 is not None and visited.any():
            nn = n[visited]
            mean = w[visited] / nn
            sd[visited] = np.sqrt(np.maximum(node.V2[visited] / nn - mean * mean, 0.0))
        return sd

    def _select(self, node, parent_q, is_root=False):
        return self._pick(node, parent_q, is_root)[0]

    def _pick(self, node, parent_q, is_root=False, ply1=False):
        """returns (edge, the q that selection read for it)"""
        self._forced_pick = False
        if (ply1 and self.forcing > 0 and node.sum_n >= self.forcing_after and node.moves
                and (self._force is None or id(node) not in self._force)):
            need = self._forcing_mask(node) & (node.N < self.forcing)
            if need.any():
                cand = np.flatnonzero(need)
                a = int(cand[int(np.argmin(node.N[cand]))])
                q, _ = self._terms(node, parent_q, is_root)
                self.stats["forced"] = self.stats.get("forced", 0) + 1
                self._forced_pick = True
                return a, float(q[a])
        if self._force is not None and id(node) in self._force:
            a = int(self._force[id(node)])
            q, _ = self._terms(node, parent_q, is_root)
            return a, float(q[a])
        if is_root and self._root_allowed is not None:
            # least visited survivor goes next, puct doesnt run here
            cand = self._root_allowed
            a = int(cand[int(np.argmin(node.N[cand]))])
            q, _ = self._terms(node, parent_q, is_root)
            return a, float(q[a])
        q, u = self._terms(node, parent_q, is_root)
        a = int(np.argmax(q + u))
        return a, float(q[a])

    def _forcing_mask(self, node):
        if node.FM is None:
            if self._nm is not None:
                try:
                    node.FM = np.frombuffer(self._nm.forcing(node.key), np.bool_)
                except (OverflowError, TypeError):
                    node.FM = None
            if node.FM is None:
                b = node.board
                node.FM = np.array([b.is_capture(m) or b.gives_check(m) for m in node.moves], bool)
        return node.FM

    def _walk_term(self, path, node):
        tv = node.term
        if self.mate_dist > 0.0 and tv <= -1.0 and not node.moves and path:
            tv = -max(0.5, 1.0 - self.mate_dist * len(path))
        self._backup(path, tv, m=0.0 if (self.mlh and node.board.is_game_over()) else None)

    def _walk_fm(self, node):
        self._forcing_mask(node)

    def _walk_pick(self, node, is_root, ply1):
        a, q = self._pick_fast(node, is_root, ply1)
        return a, q, self._forced_pick

    def _pick_fast(self, node, is_root, ply1):
        n, w, p = node.N, node.W, node.P
        n0 = self.q_n0 * node.q0w
        q0 = node.Q0
        if q0 is None or n0 <= 0.0 or node.V2 is None:
            return self._pick(node, self._fpu_base(node), is_root, ply1)
        self._forced_pick = False
        if ply1 and self.forcing > 0 and node.sum_n >= self.forcing_after and node.moves:
            need = self._forcing_mask(node) & (n < self.forcing)
            if need.any():
                cand = np.flatnonzero(need)
                a = int(cand[int(np.argmin(n[cand]))])
                q = (n0 * q0 + w) / (n0 + n)
                self.stats["forced"] = self.stats.get("forced", 0) + 1
                self._forced_pick = True
                return a, q.item(a)
        if NATIVE_PICK is not None and self.native_pick:
            N = max(node.sum_n, 1)
            grow = (1.0 + self.explore_growth * math.log((N + self.explore_base) / self.explore_base)
                    if self.explore_growth > 0.0 else 0.0)
            try:
                return NATIVE_PICK(n, w, p, q0, node.V2, n0, self.c1, 2.0 * self.c2, math.sqrt(N),
                                   math.log(N + 1.0), grow)
            except TypeError:
                pass                            # not contiguous float32, numpy below handles it
        q = (n0 * q0 + w) / (n0 + n)
        seen = n > 0
        nn = np.where(seen, n, 1.0)
        mean = w / nn
        t = node.V2 / nn
        t -= mean * mean
        np.maximum(t, 0.0, out=t)
        np.sqrt(t, out=t)
        sd = np.where(seen, t, 1.0)
        N = max(node.sum_n, 1)
        d = 1.0 + n
        u = (self.c1 * p * sd * math.sqrt(N)) / d + (2.0 * self.c2 * p * math.log(N + 1.0)) / d
        if self.explore_growth > 0.0:
            u = u * (1.0 + self.explore_growth * math.log((N + self.explore_base) / self.explore_base))
        u += q
        a = int(u.argmax())
        return a, q.item(a)

    def _fpu_base(self, node):
        if self.fpu_base == "mean" and node.N is not None:
            done = float((node.N - node.F).sum())
            if done > 0:
                return (float(node.value) + float((node.W - node.X).sum())) / (1.0 + done)
        return float(node.value)

    def _gumbel_score(self, root, cand):
        g, logits = self._gumbel
        q = np.divide(root.W[cand], np.maximum(root.N[cand], 1.0))
        sigma = (self.gumbel_c_visit + float(root.N.max())) * self.gumbel_c_scale * q
        return g[cand] + logits[cand] + sigma

    def _terms(self, node, parent_q, is_root=False):
        n, w, p = node.N, node.W, node.P
        visited = n > 0
        q_init = self.q_init and node.Q0 is not None
        if q_init:
            # the moves own value from the q head, worth q_n0 visits of evidence
            n0 = self.q_n0 * node.q0w
            q0 = node.Q0
            if self.q_floor and not is_root:
                f = self.fpu
                q0 = np.maximum(q0, np.float32(parent_q - f * math.sqrt(float(p[visited].sum()) + 1e-8)))
            if n0 > 0.0:
                q = (n0 * q0 + w) / (n0 + n)
            else:
                # an unvisited edge is still its own q0, not 0/0 which argmax would read as best
                q = np.where(visited, w / np.maximum(n, 1e-12), q0).astype(np.float32)
        else:
            q = np.zeros_like(w)
            np.divide(w, n, out=q, where=visited)
        # below the parents value, or the search tries every move once before deepening anything
        if not q_init and not visited.all():
            f = self.fpu_root if (is_root and self.fpu_root >= 0.0) else self.fpu
            if self.fpu_dynamic and visited.any():
                # completed visits only, virtual losses in flight would read as a bad surprise
                nd = n - node.F
                done = nd > 0
                if done.any():
                    mq = float((w - node.X)[done].sum() / nd[done].sum())
                    f = max(0.0, f * (1.0 + self.fpu_gain * (mq - parent_q)))
            q[~visited] = parent_q - f * math.sqrt(float(p[visited].sum()) + 1e-8)
        N = max(node.sum_n, 1)
        if self.tree_policy in ("puct", "gumbel"):
            u = self.c_puct * p * math.sqrt(N) / (1.0 + n)
        else:
            # ucb-v wants rewards in [0, 1] and Q is in [-1, 1], hence the outer 2.0
            if self.sigma_done:
                nd = n - node.F
                sd_z = self._sigma(node, nd, w - node.X, nd > 0) * 0.5
                sd_z[(nd <= 0) & visited] = 0.0
            else:
                sd_z = self._sigma(node, n, w, visited) * 0.5
            lg = math.log(N + 1.0)
            if self.tree_policy == "puct_v":
                u = 2.0 * (self.c1 * p * sd_z * math.sqrt(N) / (1.0 + n)
                           + self.c2 * p * lg / (1.0 + n))
            elif self.tree_policy == "uct_v_p":
                u = 2.0 * (self.c1 * sd_z * np.sqrt(p * lg / (1.0 + n))
                           + self.c2 * p * lg / (1.0 + n))
            else:
                raise ValueError(f"unknown tree policy {self.tree_policy!r}")
        if self.explore_growth > 0.0:
            u = u * (1.0 + self.explore_growth * math.log((N + self.explore_base) / self.explore_base))
        if self.mlh and node.ML is not None and visited.any():
            u = u + self._m_utility(node, q, n)
        return q, u

    def _m_utility(self, node, q, n):
        tot_n = float(node.MN.sum())
        if tot_n <= 0:
            return 0.0
        parent_m = float(node.ML.sum()) / tot_n
        nq = float(node.W[n > 0].sum() / max(float(n[n > 0].sum()), 1.0))
        if abs(nq) <= self.mlh_threshold:
            return 0.0
        has = node.MN > 0
        child_m = np.where(has, node.ML / np.maximum(node.MN, 1.0) - 1.0, parent_m)
        mu = np.clip(self.mlh_slope * (child_m - parent_m), -self.mlh_cap, self.mlh_cap)
        mu = mu * -np.sign(q)
        aq = np.abs(q)
        mu = mu * (self.mlh_const + self.mlh_lin * aq + self.mlh_sq * q * q)
        return np.where(has, mu, 0.0)

    def explain(self, node=None, top=0):
        node = node or self.root
        if node is None or not node.expanded:
            return []
        n, w, p = node.N, node.W, node.P
        visited = n > 0
        parent_q = self._fpu_base(node)
        q, u = self._terms(node, parent_q, is_root=(node is self.root))
        rows = []
        for i, mv in enumerate(node.moves):
            rows.append({
                "move": mv.uci(),
                "san": node.board.san(mv),
                "prior": float(p[i]),
                "visits": int(n[i]),
                "q": float(q[i]),
                "u": float(u[i]),              # c_puct * P * sqrt(N) / (1+n)
                "puct": float(q[i] + u[i]),
                "unvisited": not bool(visited[i]),
            })
        rows.sort(key=lambda r: (-r["visits"], -r["puct"]))
        return rows[:top] if top else rows

    def explain_text(self, node=None, top=12):
        rows = self.explain(node, top)
        if not rows:
            return "nothing searched yet"
        out = [f"  c_puct {self.c_puct}   fpu {self.fpu}   policy_temp {self.policy_temp}   "
               f"root visits {int((node or self.root).sum_n)}",
               f"  {'move':<7} {'prior':>7} {'visits':>7} {'share':>6} {'Q':>8} {'U':>8} {'Q+U':>8}"]
        total = sum(r["visits"] for r in rows) or 1
        for r in rows:
            out.append(f"  {r['san']:<7} {100*r['prior']:>6.1f}% {r['visits']:>7,} "
                       f"{100*r['visits']/total:>5.1f}% {r['q']:>8.3f} {r['u']:>8.3f} "
                       f"{r['puct']:>8.3f}" + ("   unvisited" if r["unvisited"] else ""))
        return chr(10).join(out)

    def _descend(self, root):
        """one walk to a leaf with a virtual visit. returns (path, parent, action) or None"""
        wk = self._wk
        if wk is not None and self._force is None and self._root_allowed is None:
            return wk.descend(root, self._wk_params, self.stats, self._collided if self.collide else None,
                              *self._wk_cb)
        path = []
        node = root
        fast = (self.q_init and self.tree_policy == "puct_v" and not self.q_floor and not self.sigma_done
                and not self.mlh and self._force is None and self._root_allowed is None)
        while True:
            if node.term is not None:
                tv = node.term
                if self.mate_dist > 0.0 and tv <= -1.0 and not node.moves and path:
                    # a mate is worth less the further down it is, on every visit not only the first
                    tv = -max(0.5, 1.0 - self.mate_dist * len(path))
                self._backup(path, tv, m=0.0 if (self.mlh and node.board.is_game_over()) else None)
                return None
            if node.pending:
                self.stats["collisions"] += 1
                # _pick is deterministic so without collide the same
                # collision repeats and the batch goes out short
                if self.collide and self._collided is not None:
                    self._collided.append((path, node))
                    return None
                self._unwind(path)
                return None
            if fast:
                a, qa = self._pick_fast(node, node is root, len(path) == 1)
            else:
                a, qa = self._pick(node, self._fpu_base(node), is_root=(node is root),
                                   ply1=(len(path) == 1))
            x = qa if self.virtual_mean else -self.vl
            node.N[a] += 1.0
            node.W[a] += x
            node.sum_n += 1.0
            node.F[a] += 1.0
            node.X[a] += x
            path.append((node, a, x))
            if self.forcing_apart and self._forced_pick and len(path) == 2:
                r, ra, rx = path[0]
                r.N[ra] -= 1.0
                r.W[ra] -= rx
                r.F[ra] -= 1.0
                r.X[ra] -= rx
                path[0] = (r, ra, None)
                self.stats["forced_apart"] = self.stats.get("forced_apart", 0) + 1
            kid = node.kids[a]
            if self.mcgs:
                # under the graph a repetition belongs to the line, not the node
                if not path[1:]:
                    self._line = {root.key}
                if kid is not None:
                    ck = kid.key
                else:
                    cb = node.board.copy(stack=False)
                    cb.push(node.moves[a])
                    ck = cb._transposition_key()
                if ck in self._line or ck in self.history:
                    self.stats["repetitions"] += 1
                    self._backup(path, 0.0)
                    return None
                self._line.add(ck)
            if kid is None:
                return path, node, a
            if (self.mcgs == 1 and self.power_p == 1.0 and self.collide != 1 and kid.expanded
                    and not kid.pending and kid.term is None):
                n = float(node.N[a] - node.F[a])
                if n >= 1.0:
                    dn = float((kid.N - kid.F).sum())
                    v = (float(kid.value) + float((kid.W - kid.X).sum())) / (1.0 + dn)
                    q_edge = -float(node.W[a] - node.X[a]) / n
                    if abs(q_edge - v) > Q_EPS:
                        self.stats["corrected"] = self.stats.get("corrected", 0) + 1
                        self._backup(path, max(-1.0, min(1.0, n * (v - q_edge) + v)))
                        return None
            node = kid

    def _history_keys(self, board):
        keys = set()
        tmp = board.copy()
        while tmp.move_stack:
            tmp.pop()
            keys.add(tmp._transposition_key())
        return keys

    def _repeats(self, key, path):
        """has this exact position already occurred, in the game or higher up this line"""
        if key in self.history:
            return True
        for step in path:
            if step[0].key == key:
                return True
        return False

    def _unwind(self, path):
        if self._wku is not None and type(path) is list:
            self._wku.unwind(path)
            return
        for node, a, x in path:
            if x is None:
                node.sum_n -= 1.0
                continue
            node.N[a] -= 1.0
            node.W[a] -= x
            node.sum_n -= 1.0
            node.F[a] -= 1.0
            node.X[a] -= x

    def settings(self):
        return {k: getattr(self, k) for k in SEARCH_KEYS}

    def apply(self, opts):
        for k, v in (opts or {}).items():
            if k not in SEARCH_KEYS:
                raise KeyError(f"{k!r} is not a pinned search setting")
            cur = getattr(self, k)
            if isinstance(cur, bool) and isinstance(v, str):
                # bool("0") is True
                w = v.strip().lower()
                if w not in ("1", "0", "true", "false", "yes", "no", "on", "off"):
                    raise ValueError(f"{k}={v!r} is not an on/off value")
                v = w in ("1", "true", "yes", "on")
            setattr(self, k, type(cur)(v))
        self._warm()
        return self

    def _warm(self):
        """import everything a search needs here, on the thread
        that builds the tree, never inside a search thread
        """
        if getattr(self, "lcb", False):
            _t_quantile(1e-5, np.array([2.0], np.float64))
        if getattr(self, "timing_fixes", False):
            _native_moves()
            _native_walk()

    def _node_q(self, node):
        if node is None or node.N is None:
            return None
        # completed visits only, a walk still waiting on the net is no evidence
        n, w = node.N, node.W
        if getattr(node, "F", None) is not None:
            n, w = n - node.F, w - node.X
        m = n > 0
        if not m.any():
            return None
        nn = n[m]
        q = w[m] / nn
        if self.power_p == 1.0:
            return float(w[m].sum() / nn.sum())
        z = np.clip((q + 1.0) * 0.5, 0.0, 1.0)
        w = nn / nn.sum()
        pm = float(np.power(float((w * np.power(z, self.power_p)).sum()), 1.0 / self.power_p))
        return pm * 2.0 - 1.0

    def _merge_value(self, parent, a, shared):
        v = self._node_q(shared)
        if v is None:
            v = float(shared.value)
        n = float(parent.N[a] - parent.F[a])
        if n < 1.0:
            return v
        q_edge = -float(parent.W[a] - parent.X[a]) / n
        if abs(q_edge - v) <= Q_EPS:
            return v
        return max(-1.0, min(1.0, n * (v - q_edge) + v))

    def _qsearch(self, board, alpha, beta, depth):
        stand = _material(board)
        if depth <= 0 or stand >= beta:
            return stand if depth <= 0 else beta
        if stand > alpha:
            alpha = stand
        for m in board.generate_legal_captures():
            board.push(m)
            try:
                sc = -self._qsearch(board, -beta, -alpha, depth - 1)
            finally:
                board.pop()
            if sc >= beta:
                return beta
            if sc > alpha:
                alpha = sc
        return alpha

    def _stretch(self, v):
        c = calibration()
        if not c:
            return v
        return float(np.interp(v, c[0], c[1]))

    def _tactical(self, board, v):
        swing = self._qsearch(board, -99.0, 99.0, self.qdepth) - _material(board)
        if abs(swing) < 0.5:
            return v
        # a pawn is roughly 0.1 on the value scale
        tv = max(-1.0, min(1.0, v + 0.1 * swing))
        return v + self.qweight * (tv - v)

    def _backup(self, path, leaf_value, m=None):
        """undo the virtual loss and apply the real value, sign flips at every ply"""
        if (self._wkb is not None and type(leaf_value) is float and type(path) is list
                and (m is None or not self.mlh)):
            self._wkb.backup(path, leaf_value)
            return
        v = -leaf_value
        if m is not None and self.mlh:
            mm = float(m)
            for node, a, x in reversed(path):
                mm += 1.0
                if node.ML is not None and x is not None:
                    node.ML[a] += mm
                    node.MN[a] += 1.0
        for node, a, x in reversed(path):
            if x is None:
                v = -v
                continue
            # N and sum_n already went up on the way down
            node.W[a] += v - x
            node.V2[a] += v * v
            node.F[a] -= 1.0
            node.X[a] -= x
            # at p = 1 this is a no-op
            if self.power_p != 1.0:
                nq = self._node_q(node)
                if nq is not None:
                    v = nq
            # can sit mid path if it got proven while this visit waited on the net
            if self.proofs and node.term is not None:
                v = node.term
            v = -v

    def _bounds(self, node):
        lo, hi = -1.0, -1.0
        for kid in node.kids:
            if kid is None:
                hi = 1.0
                continue
            if -kid.hi > lo:
                lo = -kid.hi
            if -kid.lo > hi:
                hi = -kid.lo
        return lo, hi

    def _propagate(self, path):
        if not self.proofs or self.mcgs:
            return
        for i in range(len(path) - 1, -1, -1):
            node = path[i][0]
            if node.term is not None:
                return
            lo, hi = self._bounds(node)
            if self.mate_dist > 0.0 and lo > 0.5:
                # without this the proof would stop one level above the first mate
                hi = lo
            if lo == node.lo and hi == node.hi:
                return
            if lo == hi and i != 0 and self.mate_dist > 0.0 and abs(lo) > 0.5:
                # floored just above 0.5 so a long proven mate still counts as decided
                lo = hi = math.copysign(max(0.501, abs(lo) * (1.0 - self.mate_dist)), lo)
            node.lo, node.hi = lo, hi
            if lo != hi or i == 0:
                continue
            node.term = lo
            self.stats["solved"] += 1
            self._correct(path, i, lo)

    def _correct(self, path, i, t):
        if self.power_p != 1.0 or i == 0:
            return
        parent, a = path[i - 1][0], path[i - 1][1]
        done = float(parent.N[a] - parent.F[a])
        if done <= 0:
            return
        delta = done * -t - float(parent.W[a] - parent.X[a])
        dv2 = done * t * t - float(parent.V2[a])
        parent.W[a] += delta
        parent.V2[a] += dv2
        sign = -1.0
        for j in range(i - 2, -1, -1):
            node, b = path[j][0], path[j][1]
            n = float(node.N[b] - node.F[b])
            lo_w, hi_w = -n + float(node.X[b]), n + float(node.X[b])
            # the ponder discount scales the roots N, W and V2 but not its childrens
            k = 1.0
            if j == 0:
                below = path[1][0]
                seen = float(below.sum_n) - float(below.F.sum()) + 1.0
                k = min(1.0, n / seen) if seen > 0.0 else 1.0
            node.W[b] = min(hi_w, max(lo_w, float(node.W[b]) + sign * delta * k))
            node.V2[b] = min(n, max(0.0, float(node.V2[b]) + dv2 * k))
            sign = -sign

    def search(self, board, visits=None, reuse=True, clear_abort=True, seconds=None,
               hard_seconds=None, max_nodes=None, crit_seconds=None):
        if not self.timing_fixes:
            with torch.autocast("cuda", torch.bfloat16, enabled=(self.device != "cpu")):
                return self._run_search(board, visits, reuse, clear_abort, seconds, hard_seconds,
                                        max_nodes, crit_seconds)
        _gc_hold()
        try:
            self._nm = _native_moves()
            wk = _native_walk()
            if wk is not None:
                self._wku = wk
                self._wkp = _NATIVE_PRIOR[0]
                if (self.q_init and self.tree_policy == "puct_v" and not self.q_floor and not self.sigma_done
                        and not self.mlh and self.virtual_mean and not self.mcgs):
                    self._wk = wk
                    self._wk_params = (float(self.q_n0), float(self.c1), float(self.c2),
                                       float(self.explore_growth), float(self.explore_base),
                                       int(self.forcing), float(self.forcing_after), bool(self.forcing_apart))
                    self._wk_cb = (self._walk_term, self._walk_fm, self._walk_pick)
                if self.power_p == 1.0 and not self.proofs:
                    self._wkb = wk
            if self.model is not None and self.device != "cpu":
                self._search_ptrs = (tuple(t.data_ptr() for t in self.model.parameters())
                                     + tuple(t.data_ptr() for t in self.model.buffers()))
            with torch.autocast("cuda", torch.bfloat16, enabled=(self.device != "cpu")):
                return self._run_search(board, visits, reuse, clear_abort, seconds, hard_seconds,
                                        max_nodes, crit_seconds)
        finally:
            self._search_ptrs = self._nm = None
            self._wk = self._wkb = self._wku = self._wk_params = self._wk_cb = self._wkp = None
            _gc_release()

    def _run_search(self, board, visits=None, reuse=True, clear_abort=True, seconds=None,
                    hard_seconds=None, max_nodes=None, crit_seconds=None):
        if self.engine == "cpp":
            import mcts_cpp
            why = mcts_cpp.covers(self)
            if why is None:
                return mcts_cpp.run_search(self, board, visits, reuse, clear_abort, seconds, hard_seconds,
                                           max_nodes, crit_seconds)
            mcts_cpp._warn(f"engine cpp: this search runs in Python ({why})")
            self._cpp_live = False
        if self.cache_evict:
            import mcts_cpp
            mcts_cpp._warn("cache_evict runs on the C++ tree only: this Python search keeps a cache that stops when full")
        # a new search clears abort or it would do no visits
        # and play moves[0]. ponder must not clear it
        if clear_abort:
            self.abort.clear()
        visits = visits or self.visits
        self.history = self._history_keys(board)
        before_stats = dict(self.stats)
        # both drop the tree, nothing in it describes the position that follows
        if self.book and len(board.move_stack) < self.book_plies:
            from book import pick as book_pick
            bm = book_pick(board, self.rng, self.book_plies)
            if bm is not None and bm in board.legal_moves:
                self.root = None
                self.stats["book"] += 1
                return bm, {**self._delta(before_stats), "visits": 0, "carried": 0, "move": bm,
                            "q": 0.0, "pv": bm.uci(), "top": [(bm.uci(), 0, 0.0)],
                            "proof": "opening book", "rows": [], "totals": dict(self.stats)}
        proven = self._proven_move(board)
        if proven is not None:
            mv, why = proven
            self.root = None
            self.stats["proven"] += 1
            return mv, {**self._delta(before_stats), "visits": 0, "carried": 0, "move": mv,
                        "q": 1.0, "pv": mv.uci(), "top": [(mv.uci(), 0, 1.0)], "proof": why,
                        "rows": [], "totals": dict(self.stats)}
        # clock starts here so the setup counts against the deadline
        t_start = time.time()
        root = self._root_for(board) if reuse else None
        carried = int(root.sum_n) if root is not None else 0
        # the ponder gets a vote, not a veto. N and W scale together so every W/N is unchanged
        if (carried and root.expanded and self.ponder_discount < 1.0
                and root.N is not None and root.N.sum() > 0):
            d = max(0.0, float(self.ponder_discount))
            root.N *= d
            root.W *= d
            root.V2 *= d
            root.sum_n = int(round(root.sum_n * d))
            # with N and W at zero it would read 0/0
            if self.discount_q0 and d > 0.0:
                root.q0w *= d
            self.stats["discounted"] += 1
        if root is None:
            root = Node(board.copy(stack=False), self.draw_plies, self._nm)
        # the root can be a terminal of the previous tree but it still has to return a move
        if root.term is not None and root.moves:
            root.term = None
            root.lo, root.hi = self._bounds(root) if root.expanded else (-1.0, 1.0)
        self.root = root
        # old noise comes off first
        if self._noised is not None:
            node, p0 = self._noised
            node.P = p0
            self._noised = None
        if not root.expanded and root.term is None:
            pol, val, qv = self._evaluate([root])
            v0 = float(val[0])
            if self.calibrate:
                v0 = self._stretch(v0)
            if self.qdepth > 0:
                v0 = self._tactical(root.board, v0)
            self._expand(root, pol[0], v0, qv[0],
                         m0=None if self._ml is None else float(self._ml[0]))
        if (self.root_temp != 1.0 and root.P is not None and len(root.P) > 1
                and root.tempered != self.root_temp):
            # from whatever it was tempered with before, so it never compounds
            pw = root.tempered / self.root_temp
            p = np.power(np.maximum(root.P.astype(np.float64), 1e-12), pw)
            root.P = (p / p.sum()).astype(np.float32)
            root.tempered = self.root_temp
        # rebuilt for each root, its keys carry the ply counted from the root
        self.tt = self._graph_table(root) if self.mcgs else {}

        stretch = 1.0
        if self.adaptive and root.P is not None and len(root.P) > 1:
            pr = np.clip(root.P.astype(np.float64), 1e-9, 1.0)
            h = float(-(pr * np.log(pr)).sum() / math.log(len(pr)))
            stretch = 0.5 + 1.5 * h
            if seconds is None:
                visits = max(1, int(visits * stretch))
        # after the budget is set from the clean prior, so noise never buys more visits
        if self.root_noise > 0.0 and root.P is not None and len(root.P) > 1:
            p0 = root.P
            d = self.noise_rng.dirichlet(np.full(len(p0), self.noise_alpha / len(p0)))
            root.P = ((1.0 - self.root_noise) * p0.astype(np.float64)
                      + self.root_noise * d).astype(np.float32)
            self._noised = (root, p0)
        # tree_nodes() not root.sum_n, a discounted root understates its tree
        capped = False
        if max_nodes is not None:
            room = max(0, int(max_nodes) - self.tree_nodes(root))
            if room < visits:
                visits, capped = room, True
        target = root.sum_n + visits
        # zero seconds is a deadline of now, only None means no clock
        budget = (seconds * stretch * self.time_scale) if seconds is not None else None
        deadline = (t_start + budget) if budget is not None else None
        # fixed here so an extension cant extend itself
        hard = ((t_start + budget * (1.0 + max(0.0, self.tm_extend_max)))
                if budget is not None else None)
        if budget and hard_seconds:
            hard = max(hard or 0.0, t_start + float(hard_seconds))
        # a longer run for an unstable decision, never for a merely close one
        crit = (t_start + float(crit_seconds)) if (budget and crit_seconds) else None
        self._last_lead = None

        self._root_allowed = None
        self._gumbel = None
        phase_end = float("inf")
        per_phase = 0.0
        # fixed visits only, its survivors have equal visits
        # by design which tm_extend reads as close
        if (self.tree_policy == "gumbel" and root.P is not None and len(root.moves) > 1
                and budget is None):
            m = int(min(self.gumbel_m, len(root.moves)))
            logits = np.log(np.maximum(root.P.astype(np.float64), 1e-9))
            g = self.rng.gumbel(size=len(root.moves))
            self._gumbel = (g, logits)
            self._root_allowed = np.argsort(-(g + logits))[:m].astype(np.int64)
            phases = max(1, int(math.ceil(math.log2(max(m, 2)))))
            per_phase = max(1.0, visits / float(phases))
            phase_end = root.sum_n + per_phase

        self._force = None
        checked = False
        check_at = check_time = None
        if (self.root_check and self._root_allowed is None
                and 0.0 < self.root_check_share < 1.0 and root.P is not None):
            if deadline is not None:
                now = time.time()
                check_time = now + (deadline - now) * (1.0 - self.root_check_share)
            else:
                check_at = root.sum_n + visits * (1.0 - self.root_check_share)

        stop, ext_kind = "visits", None
        n_start = root.sum_n
        fly = None
        base_end = deadline
        while root.sum_n - self._held(fly) < target and not self.abort.is_set():
            if getattr(self, "on_info", None) is not None:
                self.on_info(root)
            if deadline is not None and time.time() >= deadline:
                # not in the opening, several moves are close there because they are all fine
                opening = (self.tm_open_spend < 1.0
                           and 2 * (board.fullmove_number - 1) + int(board.turn == chess.BLACK)
                           < self.tm_open_plies)
                opening = opening or self._force is not None
                seen = root
                if fly is not None:
                    # completed stats only, the batch on the gpu is not evidence yet
                    seen = Node.__new__(Node)
                    seen.N = root.N - root.F
                    seen.W = root.W - root.X
                    seen.Q0 = root.Q0
                if (self.tm_extend and not opening and hard is not None and time.time() < hard
                        and not self._settled(seen, self.tm_margin, 1.2)):
                    # from now, not the old deadline. a deadline in the
                    # past lets each gather make only one descent
                    deadline = min(hard, max(deadline, time.time()) + budget * 0.25)
                    self.stats["extended"] += 1
                    ext_kind = ext_kind or "close"
                    if crit is not None:
                        self._unstable(seen)
                elif (crit is not None and self.tm_extend and not opening and time.time() < crit
                        and self._unstable(seen)):
                    deadline = min(crit, max(deadline, time.time()) + budget * 0.25)
                    self.stats["extended"] += 1
                    self.stats["unstable"] = self.stats.get("unstable", 0) + 1
                    ext_kind = "unstable"
                else:
                    self.stats["timed_out"] += 1
                    stop = "time" if ext_kind is None else f"time after {ext_kind} extensions"
                    break
            if not checked and ((check_at is not None and root.sum_n >= check_at)
                                or (check_time is not None and time.time() >= check_time)):
                checked = True
                if fly is not None:
                    self._pipe_finish(fly)
                    fly = None
                self._arm_root_check(root)
            if self.pipeline:
                fly, saturated = self._pipe_step(root, target, deadline, fly)
                if saturated:
                    break
            else:
                pending, leaves = [], []
                collided = []
                self._collided = collided if self.collide else None
                tries = 0
                spent_before = root.sum_n
                served_before = self.stats["cache_hits"]
                # _descend already counts each pending leaf in root.sum_n
                hold = self.collide == 2
                twice = not self.fill_once
                # a failed forward pass is taken back exactly and
                # the tree survives. anything else drops the tree
                stage, done = "collect", 0
                try:
                    while (len(leaves) < self.batch and tries < 4 * self.batch
                           and root.sum_n + (len(leaves) if twice else 0)
                           - (len(collided) if hold else 0) < target):
                        if deadline is not None and tries and time.time() >= deadline:
                            break
                        tries += 1
                        got = self._descend(root)
                        if got is None:
                            continue
                        path, parent, a = got
                        self._gather(path, parent, a, pending, leaves)
                    if not leaves:
                        for cpath, _cnode in collided:
                            self._unwind(cpath)
                        collided = []
                        self._collided = None
                        # a cached leaf is work, not saturation
                        if tries >= 4 * self.batch and (not self.cache_progress
                                                        or self.stats["cache_hits"] == served_before
                                                        or root.sum_n <= spent_before):
                            break
                        continue
                    stage = "eval"
                    pol, val, qv = self._evaluate(leaves)
                    mls = self._ml if self._ml is not None else [None] * len(pending)
                    for (path, kid, key), lg, v, q0, ml in zip(pending, pol, val, qv, mls):
                        kid.pending = False
                        # here and not in _backup, exact terminal and
                        # tablebase results must not be stretched
                        v = raw = float(v)
                        if self.calibrate:
                            v = self._stretch(v)
                        if self.qdepth > 0:
                            v = self._tactical(kid.board, v)
                        ml = None if ml is None else float(ml)
                        self._backup(path, self._expand(kid, lg, v, q0, m0=ml), m=ml)
                        done += 1
                        if not hold:
                            for cpath, cnode in collided:
                                if cnode is kid:
                                    self._backup(cpath, kid.value)
                            collided = [c for c in collided if c[1] is not kid]
                        # cache keeps the raw value so nothing is corrected twice
                        if len(self.cache) < self.cache_size:
                            self.cache[key] = (self._own_row(lg, kid), raw, q0, ml)
                except BaseException:
                    if stage == "eval":
                        self._abandon(pending[done:], collided)
                    else:
                        self.root = None
                        self.tt = {}
                    self._collided = None
                    raise

                # a phantom visit cant outlive its batch
                for cpath, _cnode in collided:
                    self._unwind(cpath)
                collided = []
                self._collided = None

            if self._root_allowed is not None and root.sum_n >= phase_end:
                if fly is not None:
                    self._pipe_finish(fly)
                    fly = None
                if len(self._root_allowed) > 1:
                    cand = self._root_allowed
                    keep = max(1, len(cand) // 2)
                    order = np.argsort(-self._gumbel_score(root, cand))
                    self._root_allowed = cand[order[:keep]]
                phase_end = root.sum_n + per_phase

            # compares visit counts so it cant run under sequential halving or lcb
            if (self.early_stop and self._root_allowed is None and not self.lcb
                    and root.N is not None and len(root.N) >= 2):
                # runner up cant catch the leader even with every visit left
                rn = root.N if fly is None else root.N - self._held_edges(root, fly)
                order = np.argsort(rn)
                left = target - (root.sum_n - self._held(fly))
                got = root.sum_n - self._held(fly) - n_start
                if budget and got >= 64:
                    # under a clock this is an estimate, not the fixed visit proof
                    now = time.time()
                    end = max(x for x in (deadline, hard, crit) if x is not None)
                    left = min(left, got / max(now - t_start, 1e-6) * max(0.0, end - now))
                if float(rn[order[-1]] - rn[order[-2]]) > left:
                    self.stats["early_stop"] += 1
                    break

            if self.proofs and root.lo > 0.5:
                break

            # only under a clock, at fixed visits the saved time is wasted
            seen = root
            if fly is not None:
                seen = Node.__new__(Node)
                seen.N = root.N - root.F
                seen.W = root.W - root.X
                seen.Q0 = root.Q0
            if (self.tm_stop and budget and time.time() - t_start > 0.33 * budget
                    and self._settled(seen, 2.0 * self.tm_margin, 2.0)):
                self.stats["banked"] += 1
                stop = "tm_stop"
                break
            if self.tm_catchup > 0.0 and budget and base_end is not None and ext_kind is None:
                now = time.time()
                done = root.sum_n - self._held(fly) - n_start
                # before the base deadline only, past it any lead would read as uncatchable
                if (now - t_start > 0.1 * budget and now < base_end and done >= 64
                        and len(root.moves) > 1):
                    left = done / max(now - t_start, 1e-6) * max(0.0, base_end - now)
                    top2 = np.sort(seen.N)[-2:]
                    if float(top2[1] - top2[0]) > self.tm_catchup * left:
                        self.stats["caught"] = self.stats.get("caught", 0) + 1
                        stop = "catchup"
                        break

        if fly is not None:
            self._pipe_finish(fly)
        if self.abort.is_set() and stop == "visits":
            stop = "abort"
        elif capped and root.sum_n >= target:
            stop = "memory ceiling"
        elif stop == "visits" and root.sum_n < target:
            stop = ("proven" if (self.proofs and root.lo > 0.5)
                    else "early stop" if self.stats["early_stop"] > before_stats.get("early_stop", 0)
                    else "saturated")
        forced = self._force
        self._force = None
        if root.term is not None or not root.moves:
            return None, {"visits": 0, "term": root.term}
        if self._root_allowed is not None and len(self._root_allowed):
            # under equal visits argmax(N) is a coin flip
            cand = self._root_allowed
            best = int(cand[int(np.argmax(self._gumbel_score(root, cand)))])
        else:
            best = self._choose(root)
            if forced is not None:
                best = self._after_root_check(root, forced, best)
            # the games ply, a FEN has no move stack
            if self.open_temp > 0 and board.ply() < self.open_plies:
                best = self._sample_opening(root, best)
        info = {
            **self._delta(before_stats),
            "visits": int(root.sum_n),
            "carried": carried,
            "tree_nodes": self.tree_nodes(root),
            "at_ceiling": bool(capped and root.sum_n >= target),
            "spent": round(time.time() - t_start, 3),
            "allowed": round(budget, 3) if budget is not None else None,
            "stop": stop,
            "move": root.moves[best],
            "q": float(root.W[best] / max(root.N[best], 1)),
            "pv": self._pv(root, first=best),
            "totals": dict(self.stats),
            "top": sorted(((root.moves[i].uci(), int(root.N[i]),
                            float(root.W[i] / max(root.N[i], 1)))
                           for i in range(len(root.moves))), key=lambda t: -t[1])[:5],
        }
        info["rows"] = self.explain(root)
        return root.moves[best], info

    def _pipe_step(self, root, target, deadline, fly):
        hold = self.collide == 2
        twice = not self.fill_once
        bsz = self.batch if self.pipeline == 1 else max(1, self.batch // 2)
        pending, leaves, collided = [], [], []
        self._collided = collided if self.collide else None
        tries = 0
        spent_before = root.sum_n
        served_before = self.stats["cache_hits"]
        held = len(fly["collided"]) if (fly is not None and hold) else 0
        stage, a_open, h = "collect", fly is not None, None
        try:
            while (len(leaves) < bsz and tries < 4 * bsz
                   and root.sum_n + (len(leaves) if twice else 0)
                   - ((len(collided) + held) if hold else 0) < target):
                if deadline is not None and tries and time.time() >= deadline:
                    break
                tries += 1
                got = self._descend(root)
                if got is None:
                    continue
                path, parent, a = got
                self._gather(path, parent, a, pending, leaves)
            self._collided = None
            stage = "eval"
            prep = self._prepare(leaves) if leaves else None
            res = None
            if fly is not None:
                pol, val, qv = self._collect(fly["h"])
                res = (pol, val, qv, self._ml if self._ml is not None else [None] * len(pol))
            if prep is not None:
                h = self._dispatch(prep)
            if fly is not None:
                a_open = False
                self._pipe_complete(fly, res, collided)
        except BaseException:
            self._collided = None
            if stage == "eval":
                if a_open:
                    self._abandon(fly["pending"], fly["collided"])
                self._abandon(pending, collided)
            else:
                self.root = None
                self.tt = {}
            raise
        if h is not None:
            return {"h": h, "pending": pending, "collided": collided}, False
        for cpath, _cnode in collided:
            self._unwind(cpath)
        if fly is not None:
            return None, False
        return None, (tries >= 4 * bsz and (not self.cache_progress
                                            or self.stats["cache_hits"] == served_before
                                            or root.sum_n <= spent_before))

    # held collisions are not visits, read as visits they would end a search early
    def _held(self, fly):
        if fly is None or self.collide != 2:
            return 0.0
        return float(len(fly["collided"]))

    def _held_edges(self, root, fly):
        held = np.zeros_like(root.N)
        if self.collide == 2:
            for cpath, _cnode in fly["collided"]:
                if cpath and cpath[0][0] is root and cpath[0][2] is not None:
                    held[cpath[0][1]] += 1.0
        return held

    def _pipe_complete(self, fly, res, later):
        pending, collided = fly["pending"], fly["collided"]
        pol, val, qv, mls = res
        hold = self.collide == 2
        done = 0
        try:
            for (path, kid, key), lg, v, q0, ml in zip(pending, pol, val, qv, mls):
                kid.pending = False
                v = raw = float(v)
                if self.calibrate:
                    v = self._stretch(v)
                if self.qdepth > 0:
                    v = self._tactical(kid.board, v)
                ml = None if ml is None else float(ml)
                self._backup(path, self._expand(kid, lg, v, q0, m0=ml), m=ml)
                done += 1
                if not hold:
                    for lst in (collided, later):
                        for cpath, cnode in lst:
                            if cnode is kid:
                                self._backup(cpath, kid.value)
                        lst[:] = [c for c in lst if c[1] is not kid]
                if len(self.cache) < self.cache_size:
                    self.cache[key] = (self._own_row(lg, kid), raw, q0, ml)
        except BaseException:
            self._abandon(pending[done:], collided)
            collided.clear()
            raise
        for cpath, _cnode in collided:
            self._unwind(cpath)
        collided.clear()

    def _pipe_finish(self, fly):
        try:
            pol, val, qv = self._collect(fly["h"])
        except BaseException:
            self._abandon(fly["pending"], fly["collided"])
            raise
        mls = self._ml if self._ml is not None else [None] * len(pol)
        self._pipe_complete(fly, (pol, val, qv, mls), [])

    def _gather(self, path, parent, a, pending, leaves):
        b = parent.board.copy(stack=False)
        b.push(parent.moves[a])
        gkey = None
        if self.mcgs:
            # same position at the same ply by another move order, point at the existing node
            gkey = (b._transposition_key(), len(path))
            shared = self.tt.get(gkey)
            # never into a repetition, never across fifty move counts (the key has no clock)
            if (shared is not None and shared.expanded and not shared.pending
                    and shared.board.halfmove_clock == b.halfmove_clock
                    and not self._repeats(gkey[0], path)):
                parent.kids[a] = shared
                self.stats["transpositions"] += 1
                if self.mcgs == 2:
                    # mcgs=1 lost elo here, the early stop saves a pass
                    # the eval cache already saves and costs depth
                    self._unwind(path)
                    return
                self._backup(path, self._merge_value(parent, a, shared))
                return
        kid = Node(b, self.draw_plies, self._nm)
        parent.kids[a] = kid
        if gkey is not None and len(self.tt) < self.tt_cap:
            # a later duplicate must not replace a live merge target
            old = self.tt.get(gkey)
            if old is None or not (old.expanded or old.pending):
                self.tt[gkey] = kid
        if kid.term is None and self._repeats(kid.key, path):
            kid.term = 0.0                 # by convention, so its bounds stay open
            self.stats["repetitions"] += 1
        if kid.term is None:
            tbv = self._tb_value(kid.board)
            if tbv is not None:
                if self.mate_dist > 0.0 and tbv != 0.0:
                    # a tablebase win is a mate past the horizon, at
                    # 1 it would outrank every mate the tree finds
                    d = self._tb_dtz(kid.board)
                    tbv = math.copysign(max(0.501, (1.0 - self.mate_dist) ** (100 if d is None else d)),
                                        tbv)
                kid.term = tbv
                if self.tb_rule50:
                    kid.lo = kid.hi = tbv
                self.stats["tablebase"] += 1
        if kid.term is not None:
            tv = kid.term
            if self.mate_dist > 0.0 and tv <= -1.0 and not kid.moves:
                tv = -max(0.5, 1.0 - self.mate_dist * len(path))
            self._backup(path, tv, m=0.0 if kid.board.is_game_over() else None)
            if kid.lo == kid.hi:
                self._propagate(path)
            return
        key = self._cache_key(kid)
        hit = self.cache.get(key)
        if hit is not None:
            self.stats["cache_hits"] += 1
            hv = float(hit[1])
            if self.calibrate:
                hv = self._stretch(hv)
            if self.qdepth > 0:
                hv = self._tactical(kid.board, hv)
            hm = hit[3] if len(hit) > 3 else None
            self._backup(path, self._expand(kid, hit[0], hv, hit[2], sliced=True, m0=hm), m=hm)
            return
        kid.pending = True
        pending.append((path, kid, key))
        leaves.append(kid)

    def _cache_key(self, kid):
        if self.cache_clock:
            return (kid.key, min(int(kid.board.halfmove_clock), 100))
        return kid.key

    @staticmethod
    def _own_row(lg, kid):
        return lg.row if isinstance(lg, _Cut) else lg[kid.idx].copy()

    def _abandon(self, pending, collided):
        for cpath, _cnode in collided:
            self._unwind(cpath)
        for path, kid, _key in pending:
            kid.pending = False
            self._unwind(path)
            parent, a = path[-1][0], path[-1][1]
            if parent.kids[a] is kid:
                parent.kids[a] = None

    def _graph_table(self, root):
        tt = {}
        frontier, depth, seen = [root], 0, {id(root)}
        while frontier:
            depth += 1
            nxt = []
            for n in frontier:
                for k in (n.kids or ()):
                    if k is None or id(k) in seen:
                        continue
                    seen.add(id(k))
                    if k.expanded:
                        if len(tt) >= self.tt_cap:
                            return tt
                        tt.setdefault((k.key, depth), k)
                        nxt.append(k)
            frontier = nxt
        return tt

    def _delta(self, before):
        return {k: v - before.get(k, 0) for k, v in self.stats.items()}

    def _pv(self, root, depth=12, first=None):
        if type(root).__name__ == "RootView":
            import mcts_cpp
            return mcts_cpp.pv(self, depth, first)
        out, node = [], root
        while node is not None and node.expanded and node.sum_n > 0 and len(out) < depth:
            a = first if (node is root and first is not None) else int(np.argmax(node.N))
            if node.N[a] < 1:
                break
            out.append(node.moves[a].uci())
            node = node.kids[a]
        return " ".join(out)

    def _choose(self, root):
        n = root.N
        cand = np.arange(len(root.moves))
        if self.proofs:
            lo = np.array([-1.0 if k is None else -k.hi for k in root.kids])
            hi = np.array([1.0 if k is None else -k.lo for k in root.kids])
            if lo.max() > 0.5:
                win = np.flatnonzero(lo > 0.5)
                if self.mate_dist > 0.0:
                    best = lo[win].max()
                    win = win[lo[win] >= best - 1e-9]
                return int(win[int(np.argmax(n[win]))])
            g = float(lo.max())
            cand = np.flatnonzero(~((hi < g) | ((hi == g) & (lo < g))))
            # a proven loss is never played while another move might not lose
            alive = cand[hi[cand] > -0.5]
            if len(alive):
                cand = alive
        # argmax of zeros is index 0, thats not a choice
        if self.prior_fallback and root.P is not None and float(n[cand].sum()) <= 0.0:
            return int(cand[int(np.argmax(root.P[cand]))])
        if self.lcb:
            return self._lcb_pick(root, cand)
        return int(cand[int(np.argmax(n[cand]))])

    def _sample_opening(self, root, best):
        n = root.N.astype(np.float64)
        if n.max() < 2:
            return best
        q = root.W / np.maximum(root.N, 1)
        ok = np.flatnonzero((n >= max(2.0, self.open_floor * n.max()))
                            & (q >= q[best] - self.open_margin))
        # the move it would have played is always a candidate
        ok = np.union1d(ok, [best])
        if len(ok) < 2:
            return best
        # log space, N^(1/temp) overflows at a small temperature
        lg = np.log(n[ok]) / max(self.open_temp, 1e-3)
        w = np.exp(lg - lg.max())
        w = w / w.sum()
        pick = int(ok[int(self.rng.choice(len(ok), p=w))])
        if pick != best:
            self.stats["varied"] = self.stats.get("varied", 0) + 1
        return pick

    def _lcb_pick(self, root, cand):
        n = root.N[cand].astype(np.float64)
        top = int(cand[int(np.argmax(n))])
        ok = n >= max(2.0, self.lcb_floor * float(n.max()))
        if int(ok.sum()) < 2:
            return top
        c, nn = cand[ok], n[ok]
        mean = root.W[c].astype(np.float64) / nn
        var = np.maximum(root.V2[c].astype(np.float64) - nn * mean * mean, 0.0) / (nn - 1.0)
        lcb = mean - _t_quantile(self.lcb_alpha, nn - 1.0) * np.sqrt(var / nn)
        best = int(c[int(np.argmax(lcb))])
        if best != top:
            self.stats["lcb_overrode"] += 1
        return best

    def _unstable(self, root):
        n = root.N
        if n is None or len(n) < 2 or float(n.sum()) <= 0:
            return False
        lead = int(np.argmax(n))
        last = getattr(self, "_last_lead", None)
        moved = last is not None and lead != last
        self._last_lead = lead
        floor = max(2.0, 0.05 * float(n.sum()))
        seen = np.flatnonzero(n >= floor)
        if len(seen) < 2:
            return moved
        q = root.W[seen] / n[seen]
        return moved or int(seen[int(np.argmax(q))]) != lead

    def _settled(self, root, margin, ratio):
        n = root.N
        if n is None or len(n) < 2:
            return True
        order = np.argsort(-n)
        a, b = int(order[0]), int(order[1])
        if n[a] < 2:
            return False
        qa = float(root.W[a]) / float(n[a])
        if n[b] < 1:
            # leader has every visit, so compare with the best move the tree never tried
            q0 = getattr(root, "Q0", None)
            if q0 is None:
                return True
            return (qa - float(np.max(q0[n < 1]))) >= margin
        qb = float(root.W[b]) / float(n[b])
        return (qa - qb) >= margin and float(n[a]) >= ratio * float(n[b])

    def _arm_root_check(self, root):
        seen = self.stats["lcb_overrode"]
        best = self._choose(root)
        self.stats["lcb_overrode"] = seen
        kid = root.kids[best]
        if kid is None or not kid.expanded or kid.term is not None or kid.Q0 is None:
            return
        r = int(np.argmax(kid.Q0))
        after = -float(kid.Q0[r])
        q_tree = float(root.W[best] / max(float(root.N[best]), 1.0))
        if after >= q_tree - self.root_check_margin:
            return
        if float(kid.N[r]) >= max(4.0, 0.1 * float(kid.N.sum())):
            return
        self._force = {id(root): best, id(kid): r}
        self.stats["root_checks"] += 1

    def _after_root_check(self, root, forced, best):
        chosen = forced.get(id(root))
        if chosen is None or chosen != best or len(root.moves) < 2:
            return best
        n = root.N.astype(np.float64).copy()
        n[chosen] = -1.0
        if self.proofs:
            # proofs outrank the check
            if root.kids[chosen] is not None and root.kids[chosen].hi < -0.5:
                return best
            for i, k in enumerate(root.kids):
                if k is not None and k.lo > 0.5:
                    n[i] = -1.0
        alt = int(np.argmax(n))
        if n[alt] < 1.0:
            return best
        q = lambda i: float(root.W[i]) / max(float(root.N[i]), 1.0)
        return alt if q(chosen) < q(alt) else best

    def tree_nodes(self, root=None):
        """an upper bound on the nodes below root"""
        r = self.root if root is None else root
        if r is None:
            return 0
        if type(r).__name__ == "RootView":
            import mcts_cpp
            return mcts_cpp.tree_nodes(self)
        if not r.kids:
            return 1
        return 1 + sum(1 + int(k.sum_n) for k in r.kids if k is not None)

    def _root_for(self, board):
        r = self.root
        if r is None or not r.expanded:
            return None
        key = board._transposition_key()
        if r.board._transposition_key() == key:
            return r
        for kid in r.kids:
            if kid is None:
                continue
            if kid.board._transposition_key() == key:
                return kid
            if not kid.expanded or kid.kids is None:
                continue
            for g in kid.kids:
                if g is not None and g.board._transposition_key() == key:
                    return g
        return None

    def ponder(self, board, visits=1_000_000):
        try:
            self.search(board, visits=visits, reuse=True, clear_abort=False)
        except Exception as e:
            # stderr, a pondering engines stdout is the UCI channel
            print(f"[ponder] {type(e).__name__}: {e}", file=sys.stderr, flush=True)

    def stop(self):
        self.abort.set()

    def reset(self):
        self.abort.clear()
        self.root = None
        if self._cpp is not None:
            import mcts_cpp
            mcts_cpp.reset(self)
        self._noised = None
        self.cache.clear()
        self.tt.clear()
        for k in self.stats:
            self.stats[k] = 0
        if self.timing_fixes:
            with _GC_LOCK:
                if _GC_HELD[0] == 0:
                    gc.unfreeze()
                    gc.collect()


@torch.inference_mode()
def policy_move(model, board, device, head="cls", castle="king"):
    ids, cast, flip = board_to_ids(board)
    hm, ep = clock_and_ep(board, flip)
    wd = getattr(next(model.parameters(), None), "dtype", torch.float32)
    out = model(torch.tensor([ids], device=device), torch.tensor([cast], device=device, dtype=wd),
                torch.tensor([hm], device=device), torch.tensor([ep], device=device))
    legal = list(board.legal_moves)
    if not legal:
        return None
    key = "policy_att" if (head == "att" and out.get("policy_att") is not None) else "policy"
    idx = torch.from_numpy(policy_index(board, legal, flip, castle)).to(device)
    return legal[int(out[key][0][idx].argmax())]


def load(tag="engine", device="cuda"):
    from chess_net import ChessNet
    p = os.path.join(HERE, f"ckpt_{tag}.pt")
    ck = torch.load(p, map_location=device)
    c = ck.get("cfg", {})
    m = ChessNet(d=c.get("d", 1024), nhead=c.get("nhead", 16), layers=c.get("layers", 16),
                 dim_ff=int(c.get("ff_mult", 2.0) * c.get("d", 1024)),
                 qhead=bool(c.get("qhead", "qvalue.weight" in ck["model"])),
                 att=bool(c.get("att", "att.q.weight" in ck["model"])),
                 dist=int(c.get("dist", 64 if "vdist.weight" in ck["model"] else 0)),
                 mlh=bool(c.get("mlh", "mleft.0.weight" in ck["model"]))).to(device)
    # moves grew from 4,096 to 4,162 for underpromotions, old indices still mean the same move
    sd = dict(ck["model"])
    cur = m.state_dict()
    grown = []
    for k, v in list(sd.items()):
        if k in cur and cur[k].shape != v.shape:
            t = cur[k].clone()
            cut = tuple(slice(0, min(a, b)) for a, b in zip(t.shape, v.shape))
            t[cut] = v[cut]
            sd[k] = t
            grown.append(f"{k} {tuple(v.shape)}->{tuple(t.shape)}")
    if grown:
        print(f"  widened from an older move space: {', '.join(grown)}")
    missing, _ = m.load_state_dict(sd, strict=False)
    if missing:
        print(f"  {len(missing)} tensor(s) not in this checkpoint, left at their "
              f"zero init: {', '.join(missing)}")
    m.eval()
    return m, ck


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "bench"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load(E("TAG", "engine"), dev)
    print(f"{model.num_params()/1e6:.1f}M params, checkpoint at iter {ck.get('iter', '?')}, {dev}\n")

    if cmd == "bench":
        b = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
        print(f"{'batch':>6} {'visits':>8} {'seconds':>8} {'nodes/s':>9} {'evals':>8} "
              f"{'cached':>7} {'collide':>8}")
        for bs in (1, 8, 16, 32, 48, 64, 128, 256):
            s = MCTS(model, dev, batch=bs)
            s.search(b, visits=64)                       # warm the kernels
            s.reset()
            t0 = time.time()
            _, info = s.search(b, visits=1600, reuse=False)
            el = time.time() - t0
            print(f"{bs:>6} {info['visits']:>8,} {el:>8.2f} {info['visits']/el:>9,.0f} "
                  f"{info['evals']:>8,} {info['cache_hits']:>7,} {info['collisions']:>8,}")

    elif cmd == "repetition":
        # after 1.Nf3 Nf6 2.Ng1 Ng8 another Nf3 repeats, the tree must score it a draw
        b = chess.Board()
        for u in ("g1f3", "g8f6", "f3g1", "f6g8"):
            b.push(chess.Move.from_uci(u))
        tree = MCTS(model, dev, batch=32)
        mv, info = tree.search(b, visits=600, reuse=False)
        uci = [m.uci() for m in tree.root.moves]
        rep, new = tree.root.kids[uci.index("g1f3")], tree.root.kids[uci.index("b1c3")]
        print(f"  the game has been through {len(tree.history)} earlier positions")
        print(f"  {info['repetitions']} repetition(s) found in {info['visits']} visits, "
              f"best move {mv.uci()}")
        print(f"  Nf3, which repeats: terminal={rep is not None and rep.term is not None}, "
              f"value={None if rep is None else rep.term}")
        print(f"  Nc3, which does not: terminal={new is not None and new.term is not None}")

        fresh = chess.Board(b.fen())          # same position with no history
        t2 = MCTS(model, dev, batch=32)
        _, i2 = t2.search(fresh, visits=600, reuse=False)
        u2 = [m.uci() for m in t2.root.moves]
        rep2 = t2.root.kids[u2.index("g1f3")]
        print(f"  same position, history thrown away: Nf3 terminal="
              f"{rep2 is not None and rep2.term is not None}, "
              f"{i2['repetitions']} repetition(s) found deeper in the tree")

        ok = (rep is not None and rep.term == 0.0
              and (new is None or new.term is None)
              and (rep2 is None or rep2.term is None))
        print(f"  {'PASS' if ok else 'FAIL'}  a repeated position scores a draw, a new one does not")

    elif cmd == "tactics":
        FENS = [
            ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "back rank"),
            ("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "scholar"),
            ("rnbqkbnr/ppp2ppp/8/3pp3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq - 0 3", "fool"),
            ("7k/8/6KQ/8/8/8/8/8 w - - 0 1", "queen and king"),
            ("2rr3k/pp3pp1/1nnqbN1p/3pN3/2pP4/2P3Q1/PPB4P/R4RK1 w - - 0 1", "double knight"),
        ]
        tests = []
        for fen, name in FENS:
            b = chess.Board(fen)
            mates = set()
            for m in b.legal_moves:
                b.push(m)
                if b.is_checkmate():
                    mates.add(m.uci())
                b.pop()
            if not mates:
                print(f"  SKIP {name}: no mate in one in this position")
                continue
            tests.append((fen, mates, name))
        print(f"{len(tests)} mate in one positions\n")
        for visits in (1, 100, 400, 1600):
            hit, t0 = 0, time.time()
            got = []
            for fen, mates, name in tests:
                b = chess.Board(fen)
                if visits == 1:
                    mv = policy_move(model, b, dev)
                else:
                    s = MCTS(model, dev, batch=32)
                    mv, _ = s.search(b, visits=visits, reuse=False)
                ok = mv is not None and mv.uci() in mates
                hit += bool(ok)
                got.append(f"{name} {mv.uci() if mv else '-'}{'' if ok else ' MISS'}")
            label = "raw policy head" if visits == 1 else f"{visits} visits"
            print(f"  {label:>16}: {hit}/{len(tests)}  {time.time()-t0:5.1f}s   "
                  + " | ".join(got))
