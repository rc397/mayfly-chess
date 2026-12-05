import os, sys, json, time

import paths

E = os.environ.get
TARGET = E("TARGET", "mayfly_v4.pt")
VDIR = E("VERSION_DIR", paths.under("versions"))
POLL = int(E("POLL", 120))
DEADLINE = time.time() + float(E("DEADLINE_HOURS", 14)) * 3600


def sealed():
    try:
        with open(os.path.join(VDIR, "versions.json"), encoding="utf-8-sig") as fh:
            rows = json.load(fh)
    except (OSError, ValueError):
        return None
    for r in rows:
        if r.get("file") == TARGET and r.get("search"):
            return r
    return None


def weights():
    try:
        st = os.stat(os.path.join(VDIR, TARGET))
        return st.st_size, st.st_mtime
    except OSError:
        return None


print(f"{time.strftime('%H:%M')} waiting for {TARGET} to be sealed in {VDIR}", flush=True)
last = None
while time.time() < DEADLINE:
    row, w = sealed(), weights()
    if row and w and w == last and time.time() - w[1] > 60:
        print(f"{time.strftime('%H:%M')} {TARGET} is frozen: sealed at {row.get('at')}, "
              f"{len(row['search'])} search settings, {w[0] / 1e6:.0f} MB, unchanged for a poll",
              flush=True)
        sys.exit(0)
    last = w
    time.sleep(POLL)
print(f"{time.strftime('%H:%M')} DEADLINE: {TARGET} was not frozen in time", flush=True)
sys.exit(1)
