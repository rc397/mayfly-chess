import json, math, os, sys, threading, time
import chess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402

E = os.environ.get


def version_rows(vdir):
    try:
        with open(os.path.join(vdir, "versions.json"), encoding="utf-8-sig") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return []


def on_disk(vdir, name):
    stem = os.path.splitext(name)[0]
    return any(os.path.exists(os.path.join(vdir, p)) for p in (name, stem + ".cnw", stem + ".onnx"))


def newest_version(vdir):
    rows = version_rows(vdir)
    if not rows:
        return None
    rows = [r for r in rows if r.get("file") and on_disk(vdir, r["file"])]
    rows.sort(key=lambda r: float(r.get("version", 0)))
    return rows[-1]["file"] if rows else None


# defaults from a release bundle, which keeps its versions folder
# beside or above this file. anything set in the environment wins
for _d in (os.path.join(HERE, "..", "versions"), os.path.join(HERE, "versions")):
    if "VERSION_DIR" not in os.environ and os.path.exists(os.path.join(_d, "versions.json")):
        os.environ["VERSION_DIR"] = os.path.abspath(_d)
        if "VERSION" not in os.environ:
            _v = newest_version(os.environ["VERSION_DIR"])
            if _v:
                os.environ["VERSION"] = _v
_d = os.path.join(HERE, "..", "syzygy")
if "SYZYGY_DIR" not in os.environ and os.path.isdir(_d):
    os.environ["SYZYGY_DIR"] = os.path.abspath(_d)
_d = os.path.join(HERE, "..", "cuda")
if os.path.isdir(_d):
    os.environ.setdefault("MAYFLY_CUDA_BIN", os.path.abspath(_d))
    os.environ.setdefault("MAYFLY_CUDA_INCLUDE", os.path.abspath(_d))

DEFAULT_VERSION = E("VERSION", "mayfly_v3.pt")
DEFAULT_VISITS = int(E("VISITS", 400))
SYZYGY_DEFAULT = E("SYZYGY_DIR", paths.under("syzygy"))
LOG = E("LOG", "")
# the same file the board touches, the trainer yields while its fresh
PLAYING_FILE = E("PLAYING_FILE", os.path.join(E("CKPT_DIR", paths.under("ckpt")), "playing.flag"))


# the trees memory is the limit, not its visits. a middlegame node costs
# about 8.5 KB with the real model, so 12 GB is about 1.4 million nodes
TREE_GB = float(os.environ.get("PONDER_MEM_GB", 12))
NODE_BYTES = int(os.environ.get("NODE_BYTES", 8500))
MAX_NODES = int(TREE_GB * 1e9 / NODE_BYTES)


def raise_priority():
    try:
        import ctypes
        ABOVE_NORMAL = 0x00008000
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), ABOVE_NORMAL)
    except Exception:
        pass


def row_name(version):
    for r in version_rows(E("VERSION_DIR", paths.under("versions"))):
        if r.get("file") == version and r.get("name"):
            return str(r["name"])
    return None


def load_without_torch(ver):
    from volunteer.torch_stub import install
    install()
    import mcts_cpp
    from mcts import MCTS, pinned_search, versions_on_disk
    row = next((r for r in versions_on_disk() if r.get("file") == ver), None)
    if row is None:
        raise SystemExit(f"no row for {ver} in versions.json")
    seal = pinned_search(ver)
    if seal.get("engine") != "cpp" or not (seal.get("cuda_net") or seal.get("onnx_net")):
        raise SystemExit(f"{ver} is not sealed for the CUDA net or ONNX Runtime, and without PyTorch nothing else "
                         f"can run it")
    tree = MCTS(None, "cuda", batch=48, cache_size=200000).apply(seal)
    tree.weights_fingerprint = row.get("fingerprint")
    why = mcts_cpp.covers(tree)
    if why is None and mcts_cpp.trace_for(tree) is None and mcts_cpp.onnx_for(tree) is None:
        why = "no .cnw or .onnx with this version's fingerprint was found"
    if why:
        raise SystemExit(f"{ver} cannot run without PyTorch: {why}")
    if seal.get("onnx_net"):
        # built now on the loading thread, the cuda net first as always. if it cant run, onnx runtime is imported
        # here and never on a search thread
        mcts_cpp.before_onnx = _before_onnx
        mcts_cpp._tree(tree)
    return tree, row.get("name") or os.path.splitext(ver)[0], mcts_cpp.runtime(tree) if ONNX.is_set() else "cuda"


# set only when the network goes through onnx runtime, so a working nvidia card never runs anything that
# checks it
ONNX = threading.Event()
GREETED = threading.Event()     # the first readyok is out


def _before_onnx():
    ONNX.set()
    # importing onnx runtime holds the interpreter for half a minute on a busy laptop and nothing answers the gui
    # meanwhile, so the warm-up lets uci and isready go first
    if threading.current_thread() is not threading.main_thread():
        GREETED.wait(3)


def onnx_start(ver):
    # no nvidia driver or onnx runtime asked for, and a version that can run on it. otherwise it starts as it always did
    if sys.platform != "win32":
        return False
    driver = os.path.exists(os.path.join(E("SystemRoot", "C:\\Windows"), "System32", "nvcuda.dll"))
    if driver and E("MAYFLY_NET", "auto").lower() != "onnx":
        return False
    row = next((r for r in version_rows(E("VERSION_DIR", paths.under("versions"))) if r.get("file") == ver), {})
    return bool((row.get("search") or {}).get("onnx_net"))


_LOG_LOCK = threading.Lock()


def log(line):
    """every line in and out when LOG is set, a GUI complaint cant be reproduced without it"""
    if not LOG:
        return
    text = f"{time.strftime('%H:%M:%S')} {line}\n"
    with _LOG_LOCK:
        for attempt in range(5):
            try:
                with open(LOG, "a", encoding="utf-8") as fh:
                    fh.write(text)
                return
            except OSError:
                time.sleep(0.002 * (attempt + 1))


# captured once at import. ready() redirects stdout for the whole process, so a
# background load would send uciok and bestmove to stderr where the GUI never reads them
PROTO = sys.stdout
FIRST_MOVE_CAP = float(E("FIRST_MOVE_CAP", 3.0))
# lichess-bot starts this process when the game starts and a load on a
# busy gpu can take 20 to 30 s, long enough for lichess to abort. so the
# first move goes out without the net if it isnt loaded in time
FIRST_WAIT = float(E("FIRST_WAIT", 8.0))
FIRST_REPLIES = {"": "d2d4", "e2e4": "e7e5", "d2d4": "g8f6", "c2c4": "e7e5", "g1f3": "g8f6"}
INSTANT = float(E("INSTANT", 0.25))          # an allowance below this plays the tree's move at once
EASY_SLICE = float(E("EASY_SLICE", 0.15))    # share of the allowance for the first look
EASY_FLOOR = float(E("EASY_FLOOR", 0.15))    # but never less than this, in seconds
EASY_SHARE = float(E("EASY_SHARE", 0.90))    # of the root's visits, for a move to be easy
EASY_VISITS = float(E("EASY_VISITS", 400))   # and the root must have at least this many
# what a move costs the clock beyond the search, about 0.5 s online. priced by
# its own gap, an idle pooled connection can go cold and cost a new handshake
NET_OVERHEAD = float(E("NET_OVERHEAD")) if E("NET_OVERHEAD") else None
NET_WARM = float(E("NET_WARM", 0.55))
NET_COLD = float(E("NET_COLD", 0.55))
NET_COLD_AFTER = float(E("NET_COLD_AFTER", 9.0))
# what a move costs inside the engine beyond its planned search. without it long 5+0 games flag
NET_INSIDE = float(E("NET_INSIDE", 0.15))
# no increment, nothing pays a move back, so the flat price stays
NET_SUDDEN = float(E("NET_SUDDEN", 1.25))
NET_MOVES_FLOOR = float(E("NET_MOVES_FLOOR", 25))
# at 1+0 the flat price reserves almost the whole clock so every allowance falls under INSTANT
SHORT_BASE = float(E("SHORT_BASE", 60.0))
SHORT_PLIES = int(E("SHORT_PLIES", 8))
# a decision still moving may run to CRIT_X times its share, never
# past CRIT_SHARE of the clock left (lc0 caps a move at 0.42)
CRIT_X = float(E("CRIT_X", 2.5))
CRIT_SHARE = float(E("CRIT_SHARE", 0.25))
CRIT_SHARE_SUDDEN = float(E("CRIT_SHARE_SUDDEN", 0.05))


_SAY = threading.Lock()


def say(line):
    # the search thread prints too, a line must never land inside another
    with _SAY:
        PROTO.write(line + "\n")
        PROTO.flush()
    log("< " + line)


def cp_of(q):
    p = min(max((q + 1.0) * 0.5, 1e-4), 1 - 1e-4)
    return int(max(-3000, min(3000, -400.0 * math.log10(1 / p - 1))))


class Engine:
    def __init__(self):
        self.version = DEFAULT_VERSION
        self.visits = DEFAULT_VISITS
        self.board = chess.Board()
        self.tree = None
        self.model = None
        self.label = ""
        self.searching = None
        self.pondering = None      # the thread thinking on the opponent's time
        self.ponder_opts = None    # the clock the GUI sent with `go ponder`, used on `ponderhit`
        self.last_spent = 0.0      # seconds the last real search took, to correct that clock
        self._load_lock = threading.RLock()   # one load at a time, shared by the warm-up thread and the GUI
        self._go_started = 0.0     # when the current `go` arrived, for the first-move cap
        self._bm_at = None         # when the last real bestmove went out, for the network price
        self._ov_seen = []         # this game's per-move network prices, planned on their mean
        self._start_clock = None
        self.multipv = 1
        self._live_next = 0.0
        self._live_n0 = self._live_t0 = None

    def ready(self):
        with self._load_lock:
            self._load()

    def _load(self):
        if self.tree is not None:
            return
        # everything the loader prints goes to stderr, one
        # stray line would reach the GUI as a command
        import contextlib
        with contextlib.redirect_stdout(sys.stderr):
            ver = self._loading = self.version
            try:
                import torch                           # noqa: F401, imported for its side effects
                have_torch = not getattr(torch, "__mayfly_stub__", False)
            except ImportError:
                have_torch = False
            if have_torch:
                from mcts import MCTS, pinned_search
                from play_web import load_version
                self.model, self.label, _ = load_version(ver)
                dev = str(next(self.model.parameters()).device)
                self.tree = MCTS(self.model, dev, batch=48, cache_size=200000).apply(
                    pinned_search(ver))
            else:
                self.model = None
                self.tree, self.label, dev = load_without_torch(ver)
            self.label = row_name(ver) or self.label
        log(f"# loaded {self.label} on {dev}")

    def reload(self):
        if getattr(self, "_loading", None) == self.version:
            return
        with self._load_lock:
            if getattr(self, "_loading", None) == self.version and self.tree is not None:
                return
            self.tree = self.model = None
            self._load()

    def uci(self):
        name = self.label or row_name(self.version) or self.version.replace(".pt", "")
        say("id name " + (name if name.startswith("MayFly") else "MayFly " + name))
        say("id author Ryan Chen")
        say(f"option name Version type string default {DEFAULT_VERSION}")
        say(f"option name Visits type spin default {DEFAULT_VISITS} min 1 max 10000000")
        say("option name Ponder type check default false")
        say("option name MultiPV type spin default 1 min 1 max 10")
        say(f"option name SyzygyPath type string default {SYZYGY_DEFAULT or '<empty>'}")
        ms = -1 if NET_OVERHEAD is None else int(round(NET_OVERHEAD * 1000))
        say(f"option name Move Overhead type spin default {ms} min -1 max 10000")
        say("uciok")

    def setoption(self, words):
        global NET_OVERHEAD
        try:
            i, j = words.index("name"), (words.index("value") if "value" in words else len(words))
        except ValueError:
            return
        name = " ".join(words[i + 1:j]).lower()
        value = " ".join(words[j + 1:]) if j < len(words) else ""
        if name == "version" and value:
            want = value if value.endswith(".pt") else value + ".pt"
            # a version not on disk is refused. load_version exits the process when
            # it cant find the file, so a typo in a GUI would end the engine
            vdir = E("VERSION_DIR", paths.under("versions"))
            if not on_disk(vdir, want) and not any(
                    os.path.exists(p) for p in (want if os.path.isabs(want) else os.path.join(vdir, want),
                                                os.path.join(HERE, want))):
                log(f"# no version {want} in {vdir}, keeping {self.version}")
                return
            self.version = want
            self.reload()
        elif name == "visits" and value.isdigit():
            self.visits = max(1, int(value))
        elif name == "multipv" and value.isdigit():
            self.multipv = min(10, max(1, int(value)))
        elif name == "syzygypath":
            import contextlib
            with contextlib.redirect_stdout(sys.stderr):      # the import's chatter is not protocol
                import mcts
            mcts.set_tablebase_path("" if value in ("", "<empty>") else value)
        elif name == "move overhead":
            # ms a move costs beyond the search. -1 is the lichess pricing by the gap between moves
            try:
                ms = int(value)
            except ValueError:
                return
            NET_OVERHEAD = None if ms < 0 else ms / 1000.0

    def position(self, words):
        # a new position while pondering means the GUI moved on without `stop`, so end it quietly
        self._end_ponder()
        if "startpos" in words:
            self.board = chess.Board()
            rest = words[words.index("startpos") + 1:]
        elif "fen" in words:
            i = words.index("fen") + 1
            j = words.index("moves") if "moves" in words else len(words)
            try:
                board = chess.Board(" ".join(words[i:j]))
            except ValueError as exc:
                # UCI ignores what it cannot read, and raising here would end the main loop
                log(f"# position ignored, bad FEN: {exc}")
                return
            self.board = board
            rest = words[j:]
        else:
            return
        if rest and rest[0] == "moves":
            for u in rest[1:]:
                try:
                    mv = chess.Move.from_uci(u)
                except ValueError:
                    break
                if mv not in self.board.legal_moves:
                    break
                self.board.push(mv)

    def budget(self, opts):
        import timectl
        self.crit = None
        lag = 0.0
        if ONNX.is_set():
            import mcts_cpp
            # a search stops between network calls and through onnx runtime one call can take a second
            lag = mcts_cpp.call_secs(self.tree)
            log(f"# a network call takes {lag:.2f}s")
        if "movetime" in opts:
            secs = opts["movetime"] / 1000.0
            if lag:
                secs = max(0.05, secs - lag)
            # lichess-bot asks for ten seconds on the first move and lichess aborts
            # after about twenty, so a slow load plus the full ten would abort the game
            if len(self.board.move_stack) <= 1:
                secs = max(0.2, min(secs, FIRST_MOVE_CAP) - (time.time() - self._go_started))
            return secs, None, 10 ** 7
        if "nodes" in opts:
            # a node limit beside a clock is a cap, UCI stops at whichever comes first
            clock = {k: v for k, v in opts.items() if k != "nodes"}
            if ("wtime" if self.board.turn == chess.WHITE else "btime") in clock:
                secs, hard, visits = self.budget(clock)
                return secs, hard, min(visits, max(1, int(opts["nodes"])))
            return None, None, int(opts["nodes"])
        if "infinite" in opts:
            return None, None, 10 ** 9
        mine = opts.get("wtime" if self.board.turn == chess.WHITE else "btime")
        if mine is None:
            return None, None, self.visits
        inc = opts.get("winc" if self.board.turn == chess.WHITE else "binc", 0) / 1000.0
        theirs = opts.get("btime" if self.board.turn == chess.WHITE else "wtime")
        parity = getattr(self.tree, "tm_parity", 0.0)
        # the games ply from the FEN move number, so a game set
        # up from a book position isnt planned as move one
        game_ply = 2 * (self.board.fullmove_number - 1) + int(self.board.turn == chess.BLACK)
        if self._start_clock is None and game_ply <= SHORT_PLIES:
            self._start_clock = max(mine, theirs or 0) / 1000.0
        open_spend = getattr(self.tree, "tm_open_spend", 1.0)
        open_plies = getattr(self.tree, "tm_open_plies", 16)
        def plan(ov):
            return timectl.allocate(mine / 1000.0, inc, game_ply,
                                    opp=(theirs / 1000.0 if theirs is not None else None),
                                    parity=parity,
                                    open_spend=open_spend,
                                    open_plies=open_plies,
                                    overhead=ov, floor_moves=NET_MOVES_FLOOR)
        ov = self._net_price(plan, inc)
        if lag:
            ov += lag
        secs = plan(ov)
        # the search can stretch its allowance when the top two are
        # close. the increment pays that back, sudden death doesnt
        stretch = (1.0 + max(0.0, float(getattr(self.tree, "tm_extend_max", 0.6)))
                   if getattr(self.tree, "tm_extend", False) else 1.0)
        opening = open_spend < 1.0 and game_ply < open_plies
        extends = stretch > 1.0 and not opening
        avg = timectl.EXT_AVG if extends else 1.0
        secs = timectl.search_share(secs, mine / 1000.0, inc, stretch, avg=avg,
                                    overhead=ov,
                                    avg_sudden=timectl.EXT_AVG_SUDDEN if extends else 1.0)
        # too little for one batch means move now. a batch of 48 takes 0.1 to 0.2 s on a busy gpu
        if secs is not None and secs < INSTANT:
            # v1 to v3 played root.moves[0] when the deadline passed before
            # the first visit, so they get one visit with no deadline
            return (secs if getattr(self.tree, "prior_fallback", False) else None), None, 1
        hard = (timectl.ceiling(mine / 1000.0, (theirs / 1000.0) if theirs is not None else None,
                                inc, game_ply, parity=parity,
                                deep=getattr(self.tree, "tm_deep", 0.5), base=secs * stretch)
                if parity > 0 else None)
        # no ceiling in time trouble either
        if timectl.sudden(inc, ov) or mine / 1000.0 < timectl.LOW_CLOCK:
            hard = None
        if hard is not None and extends:
            self.crit = min(CRIT_X * secs, CRIT_SHARE * mine / 1000.0)
        elif extends and inc > 0 and mine / 1000.0 >= timectl.LOW_CLOCK:
            self.crit = min(CRIT_X * secs, CRIT_SHARE_SUDDEN * mine / 1000.0)
        return secs, hard, 10 ** 7

    def _net_price(self, plan, inc):
        if NET_OVERHEAD is not None:
            return NET_OVERHEAD
        flat = NET_SUDDEN
        short = float(getattr(self.tree, "tm_short_sudden", 0.0) or 0.0)
        if short > 0.0 and self._start_clock is not None and self._start_clock <= SHORT_BASE:
            flat = short
        # the first moves are planned as if the missing ones were
        # warm, so one cold gap early cant price the plan alone
        def mean_of(seen):
            seen = seen + [NET_WARM] * max(0, 10 - len(seen))
            return sum(seen) / len(seen) + NET_INSIDE
        prior = flat if inc <= 0 else mean_of(self._ov_seen)
        since = 0.0 if self._bm_at is None else max(0.0, time.time() - self._bm_at)
        now = NET_COLD if since + plan(prior) > NET_COLD_AFTER else NET_WARM
        self._ov_seen = (self._ov_seen + [now])[-20:]
        mean = mean_of(self._ov_seen)
        price = flat + NET_INSIDE if inc <= 0 else mean
        log(f"# net {now:.2f}s after a {since:.1f}s gap, planned at {price:.2f}")
        return price

    def warm(self):
        try:
            with self._load_lock:
                self._load()
                # the onnx shapes were warmed as they were made, and a call there can take a second
                self.tree.search(chess.Board(), visits=1 if ONNX.is_set() else 96, reuse=False)
                self.tree.reset()
            log("# warmed")
        except Exception as e:                       # a failed warm-up must never stop the engine
            log(f"# warm-up failed: {type(e).__name__}: {e}")

    def _first_move_fallback(self):
        # onnx runtime loads for 30 s or more, and from a book position d2d4 or g8f6 can be legal and still lose
        if ONNX.is_set() and self.board.root().fen() != chess.STARTING_FEN:
            return False
        prev = self.board.move_stack[0].uci() if self.board.move_stack else ""
        legal = list(self.board.legal_moves)
        for u in (FIRST_REPLIES.get(prev), "g8f6", "d7d5", "d2d4"):
            if u and chess.Move.from_uci(u) in legal:
                log(f"# first move without the network: not loaded {FIRST_WAIT:.0f} s after go, "
                    f"playing {u} and loading behind it")
                say(f"bestmove {u}")
                return True
        return False

    def go(self, words):
        self._go_started = time.time()
        if (self.tree is None and len(self.board.move_stack) <= 1 and "ponder" not in words
                and FIRST_WAIT > 0):
            # the warm-up holds the load lock, wait for it but not past FIRST_WAIT
            if self._load_lock.acquire(timeout=FIRST_WAIT):
                self._load_lock.release()
            elif self._first_move_fallback():
                return
        self.ready()
        if ONNX.is_set() and not getattr(self, "_told", False):
            import mcts_cpp
            self._told = True
            say(f"info string network {mcts_cpp.runtime(self.tree)}")
        # tell the trainer somebody is playing, a live game
        # gets priority over training on the same gpu
        self._touch_playing()
        opts = self._opts(words)
        # the clock ran while go waited on the load, plan on whats left
        side = "wtime" if self.board.turn == chess.WHITE else "btime"
        if side in opts and "ponder" not in words:
            opts[side] = max(1, opts[side] - int(1000 * max(0.0, time.time() - self._go_started)))
        if "ponder" in words:
            self.ponder(opts)
            return
        self._search(opts)

    @staticmethod
    def _opts(words):
        opts, i = {}, 1
        while i < len(words):
            w = words[i]
            if w == "infinite":
                opts["infinite"] = 1
            elif w in ("wtime", "btime", "winc", "binc", "movetime", "nodes", "depth", "movestogo"):
                try:
                    opts[w] = int(words[i + 1])
                except (IndexError, ValueError):
                    pass
                i += 1
            i += 1
        return opts

    def ponder(self, opts):
        self.ponder_opts = dict(opts)
        root = self.board.copy()
        if root.move_stack:
            root.pop()
        log("# pondering on the opponent's time")
        # abort is cleared here, before the thread exists, never inside it.
        # otherwise a ponderhit landing in between would be silently undone
        self.tree.abort.clear()

        def run():
            try:
                _, info = self.tree.search(root, visits=10 ** 9, reuse=True, clear_abort=False,
                                           max_nodes=MAX_NODES)
                if info.get("at_ceiling") and not self.tree.abort.is_set():
                    log(f"# ponder stopped at the memory ceiling: {info['tree_nodes']} nodes, "
                        f"about {info['tree_nodes'] * NODE_BYTES / 1e9:.1f} GB")
            except Exception as exc:
                log(f"# ponder failed: {exc!r}")

        self.pondering = threading.Thread(target=run, daemon=True)
        self.pondering.start()

    def _end_ponder(self):
        if self.pondering is None:
            return False
        if self.tree is not None:
            self.tree.abort.set()
        self.pondering.join(timeout=10)
        if self.pondering.is_alive():
            # a ponder that hasnt stopped still owns the tree. the flag stays
            # set until its gone, or there would be two threads on one tree
            log("# ponder slow to stop, still waiting")
            self.pondering.join()
        self.pondering = None
        if self.tree is not None:
            self.tree.abort.clear()
        return True

    def ponderhit(self):
        opts = dict(self.ponder_opts or {})
        self._end_ponder()
        mine = "wtime" if self.board.turn == chess.WHITE else "btime"
        inc = "winc" if self.board.turn == chess.WHITE else "binc"
        # python-chess sends go ponder with the clock as it stands after our
        # move, increment included, so dont count the search time again
        if mine in opts:
            back = self._ov_seen[-1] if (self._ov_seen and NET_OVERHEAD is None) else 0.0
            opts[mine] = max(1, opts[mine] - int(1000 * back))
        theirs = "btime" if self.board.turn == chess.WHITE else "wtime"
        if theirs in opts and self._bm_at is not None:
            opts[theirs] = max(1, opts[theirs] - int(1000 * max(0.0, time.time() - self._bm_at)))
        self._touch_playing()
        log("# ponderhit")
        self._search(opts)

    def _touch_playing(self):
        if not PLAYING_FILE:
            return
        try:
            with open(PLAYING_FILE, "w") as fh:
                fh.write(str(int(time.time())))
        except OSError:
            pass

    def _keepalive(self):
        while True:
            time.sleep(20)
            if any(th is not None and th.is_alive() for th in (self.searching, self.pondering)):
                self._touch_playing()

    def _easy(self, mv):
        r = getattr(self.tree, "root", None)
        if mv is None or r is None or getattr(r, "N", None) is None or not len(r.moves):
            return False
        if len(r.moves) == 1:
            return True                     # forced, nothing to search
        n = r.N
        tot = float(n.sum())
        if tot < EASY_VISITS:
            return False
        i = int(n.argmax())
        return r.moves[i] == mv and float(n[i]) >= EASY_SHARE * tot

    def _search(self, opts):
        secs, hard, visits = self.budget(opts)
        # go movetime is exact. a controller that fixes the time per
        # move scores an overrun as a loss, so the stretch is off
        exact = "movetime" in opts
        self.tree.abort.clear()
        # a gui shows the eval while it thinks, not only once it has moved
        self._live_next = time.time() + 0.5
        self._live_n0 = None
        self.tree.on_info = self._live

        def run():
            sealed_ext = getattr(self.tree, "tm_extend", False)
            if exact:
                self.tree.tm_extend = False
            try:
                # an easy move is played early. tm_stop rarely fires on this nets flat evals, so the
                # search gets a short slice first and plays if one move holds nearly all the visits
                t_first = time.time()
                mv, info, easy = None, {}, False
                looked = secs is not None and secs > 2.0 * EASY_FLOOR
                if looked:
                    mv, info = self.tree.search(self.board, visits=visits,
                                                seconds=max(EASY_FLOOR, EASY_SLICE * secs),
                                                reuse=True, clear_abort=False, max_nodes=MAX_NODES)
                    easy = self._easy(mv)
                    if easy:
                        log("# easy move")
                if not easy and not self.tree.abort.is_set():
                    used = time.time() - t_first
                    # the same position continued, not a new one, so
                    # the carried visits must not be discounted here
                    sealed = getattr(self.tree, "ponder_discount", 1.0)
                    if looked:
                        self.tree.ponder_discount = 1.0
                    crit = getattr(self, "crit", None)
                    first = info
                    left = visits
                    if looked and "nodes" in opts:      # the first look counts towards go nodes
                        left = max(1, visits - max(0, int(info.get("visits", 0)) - int(info.get("carried", 0))))
                    try:
                        mv, info = self.tree.search(
                            self.board, visits=left,
                            seconds=None if secs is None else max(0.001, secs - used),
                            hard_seconds=None if hard is None else max(0.001, hard - used),
                            reuse=True, clear_abort=False, max_nodes=MAX_NODES,
                            crit_seconds=None if crit is None else max(0.001, crit - used))
                    finally:
                        self.tree.ponder_discount = sealed
                    if first:
                        info = dict(info, carried=first.get("carried", 0))
                        for k in ("spent", "allowed"):
                            if info.get(k) is not None:
                                info[k] = round(float(info[k]) + used, 3)
            except Exception as exc:                   # a crash must not hang the GUI forever
                log(f"# search failed: {exc!r}")
                mv, info = None, {}
            finally:
                if exact:
                    self.tree.tm_extend = sealed_ext
            self.tree.on_info = None
            if "infinite" in opts:
                # go infinite answers only after stop, even when
                # the tree is full or the root has no move
                self.tree.abort.wait()
            if mv is None:
                # a search that returned nothing still owes a move.
                # the bare policy head beats the first legal move
                try:
                    from mcts import pinned_search
                    from play_web import policy_move
                    dev = str(next(self.model.parameters()).device)
                    seal = pinned_search(self.version)
                    mv = policy_move(self.model, self.board.copy(), dev,
                                     seal.get("policy_head", "cls"),
                                     castle=seal.get("castle_prior", "king"))
                except Exception:
                    legal = list(self.board.legal_moves)
                    mv = legal[0] if legal else None
            if mv is None:
                say("bestmove 0000")
                return
            # GUIs want centipawns and the tree speaks in win probability.
            # capped so a proven win prints as a big number, not an infinity
            cp = cp_of(float(info.get("q", 0.0)))
            n = int(info.get("visits", 0))
            pv = info.get("pv") or mv.uci()
            # every moves time goes in the log, so a missed deadline leaves evidence
            spent, allowed = info.get("spent"), info.get("allowed")
            if spent is not None:
                self.last_spent = float(spent)
                # an extension is not an overrun
                ext = int(info.get("extended", 0) or 0)
                over = (f" extended x{ext}" if ext else
                        (" OVERRUN" if allowed and spent > allowed * 1.25 else ""))
                log(f"# spent {spent}s of {allowed}s, {n} visits, {info.get('carried', 0)} carried, "
                    f"tree {info.get('tree_nodes', 0)} nodes{over}, stop: {info.get('stop', '?')}")
            if self.multipv > 1:
                self._live(self.tree.root, last=True)
            say(f"info depth {self._depth(mv, info)} nodes {n} score cp {cp} pv {pv}")
            reply = ""
            words_pv = pv.split()
            if len(words_pv) >= 2:
                try:
                    after = self.board.copy()
                    after.push(mv)
                    guess = chess.Move.from_uci(words_pv[1])
                    # dont offer a reply that ends the game, nothing to ponder after it
                    if guess in after.legal_moves:
                        after.push(guess)
                        if not after.is_game_over():
                            reply = f" ponder {guess.uci()}"
                except ValueError:
                    pass
            self._bm_at = time.time()
            say(f"bestmove {mv.uci()}{reply}")

        self.searching = threading.Thread(target=run, daemon=True)
        self.searching.start()

    def _live(self, root, last=False):
        now = time.time()
        if root is None:
            return
        if self._live_n0 is None:
            self._live_n0, self._live_t0 = int(root.sum_n), now
        if not last and now < self._live_next:
            return
        self._live_next = now + 1.0
        try:
            if root.N is None or not root.moves:
                return
            n, w = root.N, root.W
            # visits still on the card are not results yet
            if getattr(root, "F", None) is not None and getattr(root, "X", None) is not None:
                n, w = n - root.F, w - root.X
            total = int(root.sum_n)
            ms = int(1000 * (now - self._go_started))
            nps = int((total - self._live_n0) / max(now - self._live_t0, 1e-3))
            order = sorted(range(len(root.moves)), key=lambda i: -float(n[i]))
            depth = max(1, len(self.tree._pv(root, depth=10 ** 4, first=order[0]).split()))
            for k, i in enumerate(order[:self.multipv], 1):
                if n[i] < 1:
                    break
                pv = self.tree._pv(root, first=i)
                say(f"info depth {depth} multipv {k} score cp {cp_of(float(w[i] / n[i]))} "
                    f"nodes {total} nps {nps} time {ms} pv {pv}")
        except Exception as exc:
            # a report that breaks must not take the search down with it
            log(f"# live info failed: {exc!r}")
            self.tree.on_info = None

    def _depth(self, mv, info):
        """depth is the length of the line the tree expects, in plies"""
        root = getattr(self.tree, "root", None)
        if not info.get("visits") or root is None or not root.expanded:
            return 1
        try:
            first = root.moves.index(mv)
        except ValueError:
            return 1
        return max(1, len(self.tree._pv(root, depth=10 ** 4, first=first).split()))

    def stop(self):
        if self._end_ponder():
            # a miss, they played something else. UCI still owes
            # a bestmove after stop and the GUI throws it away
            legal = list(self.board.legal_moves)
            log("# ponder miss")
            say(f"bestmove {legal[0].uci()}" if legal else "bestmove 0000")
            return
        if self.tree is not None:
            self.tree.abort.set()
        if self.searching is not None:
            self.searching.join(timeout=10)
            if self.searching.is_alive():
                # the flag stays set until the search has gone
                log("# search slow to stop, still waiting")
                self.searching.join()
            self.searching = None
        if self.tree is not None:
            self.tree.abort.clear()


_STACKS = None


def stall_dump():
    global _STACKS
    every = E("STALL_DUMP", "")
    if not every:
        return
    import faulthandler
    _STACKS = open((LOG or "uci") + ".stacks", "a", encoding="utf-8", buffering=1)
    faulthandler.dump_traceback_later(float(every), repeat=True, exit=False, file=_STACKS)


def main():
    raise_priority()
    stall_dump()
    if onnx_start(DEFAULT_VERSION):
        # a dll load on another thread waits while this one sits in the stdin read, so the warm-up only loaded
        # once the gui spoke. onnx runtime loads for half a minute, so these go first
        import numpy  # noqa: F401
        import scipy.stats  # noqa: F401
    eng = Engine()
    threading.Thread(target=eng.warm, daemon=True).start()
    threading.Thread(target=eng._keepalive, daemon=True).start()
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        log("> " + line)
        words = line.split()
        cmd = words[0]
        if cmd == "uci":
            eng.uci()
        elif cmd == "isready":
            # a warm-up in progress is not waited for here. go waits on
            # the same lock, where the first move cap can count it
            if eng._load_lock.acquire(blocking=False):
                try:
                    eng.ready()
                finally:
                    eng._load_lock.release()
            say("readyok")
            GREETED.set()
        elif cmd == "setoption":
            eng.setoption(words)
        elif cmd == "ucinewgame":
            eng._end_ponder()
            if eng._load_lock.acquire(blocking=False):
                try:
                    eng.ready()
                    eng.tree.reset()
                finally:
                    eng._load_lock.release()
            eng.board = chess.Board()
            eng._bm_at, eng._ov_seen, eng._start_clock = None, [], None
        elif cmd == "position":
            eng.position(words)
        elif cmd == "go":
            eng.go(words)
        elif cmd == "stop":
            eng.stop()
        elif cmd == "ponderhit":
            eng.ponderhit()
        elif cmd == "quit":
            eng.stop()
            break
    # EOF or quit. a search in the background still owes a bestmove, wait for it
    if eng.searching is not None:
        eng.searching.join(timeout=600)


if __name__ == "__main__":
    main()
