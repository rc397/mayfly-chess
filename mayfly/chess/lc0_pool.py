import os, sys, re, time, glob, json, queue, shutil, threading, subprocess
import requests
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fetch import fetch, load_manifest
import paths

E = os.environ.get
BASE = "https://storage.lczero.org/files/training_data"
RUNS = E("RUNS", "test91").split(",")
RAW = E("RAW", paths.under("lc0_raw"))
OUT = E("OUT", paths.under("shards"))
PREFIX = E("PREFIX", "lz")
SHARD = E("SHARD", "4000000")
WORKERS = int(E("WORKERS", 3))
# a second machines pool takes another letter, so it never adopts shards copied in from the first
TAG_PREFIX = E("TAG_PREFIX", "p")
MIN_FREE_GB = int(E("MIN_FREE_GB", 300))
AHEAD = int(E("AHEAD", 2))
# the Leela server limits each connection (about 16 Mbps when measured), but several at once add up
DOWNLOADERS = int(E("DOWNLOADERS", 1))
MAX_N = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
CONVERTER = os.path.join(HERE, "lc0_convert.py")

STATE = {"fetched": 0, "converted": 0, "failed": 0, "kept": 0, "fetch_s": 0.0, "conv_s": 0.0}
LOCK = threading.Lock()
STOP = threading.Event()


def listing(run):
    url = f"{BASE}/{run}/"
    try:
        html = requests.get(url, timeout=120).text
    except Exception as e:
        print(f"cannot list {run}: {e}", flush=True)
        return []
    names = sorted(set(re.findall(r'href="([^"]+\.tar)"', html)))
    return [n if n.startswith("http") else url + n for n in names]


def free_gb(path):
    try:
        return shutil.disk_usage(path).free / 1e9
    except Exception:
        return 1e9


def worker_tags(n):
    out = []
    for i in range(n):
        t = f"{TAG_PREFIX}{i}"
        have = sorted(glob.glob(os.path.join(OUT, f"{PREFIX}_{t}[0-9][0-9][0-9].bin")))
        out.append((t, len(have), sum(os.path.getsize(p) for p in have)))
    return out


# mark and rewind. a conversion killed partway leaves partial records and converting the archive
# again would write them twice. what is taken back goes to a quarantine folder, never deleted
MARKS = os.path.join(OUT, ".lc0_pool_marks")
QUARANTINE = os.path.join(os.path.dirname(OUT.rstrip("/\\")), "_quarantine_lc0_rewind")


def _tag_shards(tag):
    return sorted(glob.glob(os.path.join(OUT, f"{PREFIX}_{tag}[0-9][0-9][0-9].bin")))


def _mark(tag, path):
    os.makedirs(MARKS, exist_ok=True)
    with open(os.path.join(MARKS, f"{tag}.json"), "w", encoding="utf-8") as f:
        json.dump({"archive": path, "sizes": {p: os.path.getsize(p) for p in _tag_shards(tag)}}, f)


def _unmark(tag):
    try:
        os.remove(os.path.join(MARKS, f"{tag}.json"))
    except FileNotFoundError:
        pass


def _rewind(tag, wid):
    mp = os.path.join(MARKS, f"{tag}.json")
    if not os.path.exists(mp):
        return
    with open(mp, encoding="utf-8") as f:
        m = json.load(f)
    os.makedirs(QUARANTINE, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for s in _tag_shards(tag):
        base = os.path.basename(s)
        if s not in m["sizes"]:
            shutil.move(s, os.path.join(QUARANTINE, f"{base}.{stamp}"))
            print(f"  [{wid}] rewind: {base} was started by an unfinished conversion, quarantined",
                  flush=True)
        elif os.path.getsize(s) > m["sizes"][s]:
            keep = m["sizes"][s]
            tail = os.path.join(QUARANTINE, f"{base}.tail.{stamp}")
            with open(s, "r+b") as f:
                f.seek(keep)
                with open(tail, "wb") as q:
                    shutil.copyfileobj(f, q)
                try:
                    f.truncate(keep)
                except OSError:
                    os.remove(tail)
                    raise
            print(f"  [{wid}] rewind: {base} taken back to {keep:,} bytes, the tail quarantined",
                  flush=True)
    _unmark(tag)


def _try_rewind(tag, wid, name):
    try:
        _rewind(tag, wid)
        return True
    except (OSError, ValueError) as e:
        print(f"  [{wid}] cannot rewind {tag} ({type(e).__name__}: {e}); {name} left on disk "
              f"unconverted. Stop the trainer's hold on {PREFIX}_{tag} shards to clear it.",
              flush=True)
        return False


def convert(path, tag, wid):
    name = os.path.basename(path)
    if not _try_rewind(tag, wid, name):
        return 0, 0.0, False
    _mark(tag, path)
    try:
        kept, el, ok = _convert(path, tag, wid)
    except BaseException:
        _try_rewind(tag, wid, name)
        raise
    if ok:
        _unmark(tag)
    else:
        _try_rewind(tag, wid, name)
    return kept, el, ok


def _convert(path, tag, wid):
    env = dict(os.environ, OUT=OUT, PREFIX=PREFIX, SHARD=str(SHARD), TAG=tag)
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, CONVERTER, path], env=env, cwd=HERE,
                           capture_output=True, text=True)
    except Exception as e:
        print(f"  [{wid}] {os.path.basename(path)}: cannot start converter: "
              f"{type(e).__name__}: {e}", flush=True)
        return 0, time.time() - t0, False
    el = time.time() - t0
    name = os.path.basename(path)
    if r.returncode != 0:
        tail = [ln for ln in (r.stderr or r.stdout or "").strip().splitlines() if ln.strip()]
        print(f"  [{wid}] {name}: converter exited {r.returncode}: "
              f"{tail[-1][:200] if tail else 'no output'}", flush=True)
        return 0, el, False
    m = re.search(r"([\d,]+) written from ([\d,]+) records", r.stdout or "")
    kept = int(m.group(1).replace(",", "")) if m else 0
    if kept == 0:
        # keep the source. an archive that yields nothing is corrupt or a format change
        print(f"  [{wid}] {name}: kept nothing, source left on disk for inspection", flush=True)
        return 0, el, False
    return kept, el, True


def worker(wid, tag, q):
    while True:
        p = q.get()
        try:
            if p is None or STOP.is_set():
                return
            kept, el, ok = convert(p, tag, wid)
            if ok:
                try:
                    os.remove(p)
                except OSError as e:
                    print(f"  [{wid}] cannot remove {os.path.basename(p)}: {e}", flush=True)
            with LOCK:
                STATE["converted"] += int(ok)
                STATE["failed"] += int(not ok)
                STATE["kept"] += kept
                STATE["conv_s"] += el
                n, tot = STATE["converted"], STATE["kept"]
            if ok:
                print(f"  [{wid}] {os.path.basename(p)} -> {kept:,} positions in {el:.0f}s "
                      f"({kept/max(el,1):.0f}/s)   {n} converted, {tot/1e6:.1f}M positions, "
                      f"queue {q.qsize()}", flush=True)
        finally:
            q.task_done()


def downloader(todo, leftovers, q):
    for p in leftovers:
        if STOP.is_set():
            break
        q.put(p)
    while not STOP.is_set():
        with LOCK:
            url = next(todo, None)
        if url is None:
            break
        name = url.rsplit("/", 1)[-1]
        while free_gb(RAW) < MIN_FREE_GB and not STOP.is_set():
            print(f"  only {free_gb(RAW):.0f} GB free, waiting", flush=True)
            STOP.wait(300)
        if STOP.is_set():
            break
        t0 = time.time()
        try:
            p = fetch(url, os.path.join(RAW, name), quiet=True)
        except Exception as e:
            print(f"  {name}: {type(e).__name__}: {e}", flush=True)
            p = None
        el = time.time() - t0
        if not p:
            print(f"  {name}: failed, skipping", flush=True)
            continue
        mb = os.path.getsize(p) / 1e6
        with LOCK:
            STATE["fetched"] += 1
            STATE["fetch_s"] += el
            f = STATE["fetched"]
        print(f"  fetched {name} {mb:.0f} MB in {el:.0f}s ({mb*8/max(el,1):.1f} Mbps)"
              f"   {f} fetched, queue {q.qsize()}/{q.maxsize}", flush=True)
        q.put(p)
    # the last downloader to finish tells the converters to stop
    with LOCK:
        STATE["downloaders_done"] = STATE.get("downloaders_done", 0) + 1
        last = STATE["downloaders_done"] == DOWNLOADERS
    if last:
        for _ in range(WORKERS):
            q.put(None)


if __name__ == "__main__":
    os.makedirs(RAW, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)

    urls = []
    for r in RUNS:
        u = listing(r)
        print(f"{r}: {len(u)} archives")
        urls += u
    # the listing is chronological and a leela run gets stronger as
    # it goes, so the newest archives carry the best policy targets
    if E("ORDER", "old").lower() == "new":
        urls = urls[::-1][:MAX_N]
    else:
        urls = urls[:MAX_N]
    if not urls:
        raise SystemExit("no archives found")

    done = load_manifest(RAW)
    todo = [u for u in urls if u.rsplit("/", 1)[-1] not in done]
    n_done = len(urls) - len(todo)
    # archives fetched by an earlier run that died before converting them go first
    leftovers = sorted(glob.glob(os.path.join(RAW, "*.tar")))

    print(f"\n{len(urls)} archives listed, {n_done} already fetched, {len(todo)} to go")
    if leftovers:
        print(f"{len(leftovers)} archive(s) on disk but not converted, those go first")
    print(f"{WORKERS} converters behind {DOWNLOADERS} downloader(s), {free_gb(RAW):.0f} GB free")
    for t, n, sz in worker_tags(WORKERS):
        state = "new" if not n else f"resuming, {n} shard(s), {sz/1e9:.1f} GB"
        print(f"  worker tag {PREFIX}_{t}NNN.bin   {state}")
    print(f"pausing whenever free space drops below {MIN_FREE_GB} GB\n", flush=True)

    q = queue.Queue(maxsize=AHEAD + WORKERS)
    threads = [threading.Thread(target=worker, args=(i, f"{TAG_PREFIX}{i}", q), daemon=True)
               for i in range(WORKERS)]
    todo_it = iter(todo)
    threads += [threading.Thread(target=downloader, args=(todo_it, leftovers if i == 0 else [], q), daemon=True)
                for i in range(DOWNLOADERS)]
    t0 = time.time()
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(timeout=1.0)
    except KeyboardInterrupt:
        STOP.set()
        print("\nstopping: the archive in each converter is finished first", flush=True)
        for t in threads:
            t.join(timeout=1800)

    el = max(time.time() - t0, 1.0)
    print(f"\n{STATE['fetched']} fetched, {STATE['converted']} converted, "
          f"{STATE['failed']} failed, {STATE['kept']:,} positions in {el/3600:.1f}h")
    if STATE["converted"]:
        # both totals are wall-clock seconds summed over threads
        print(f"  {STATE['conv_s']/max(STATE['fetch_s'],1):.2f} converter-seconds per "
              f"downloader-second (under {WORKERS}.0 means the network is now the floor)")
        print(f"  {el/STATE['converted']/60:.1f} minutes an archive end to end")
