import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

E = os.environ.get
CAND = E("CAND_DIR", paths.under("candidates"))
PLAN = E("RELEASE_PLAN", os.path.join(CAND, "release_plan.json"))
TRAIN_LOG = E("TRAIN_LOG", os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_mayfly.log"))
FIRST_BAR, BAR_STEP, FIRST_VERSION = 15, 3, 5
RETEST_HOURS = 336.0
NEAR_MISS = (0.40, 0.50)
HOURS_RE = re.compile(r"\s(\d+(?:\.\d+)?)h\s*$")


def bar_for(version):
    return FIRST_BAR if version == FIRST_VERSION else None


def bar_after(failed_rung):
    return None if failed_rung is None else failed_rung + BAR_STEP


def load(path=PLAN):
    return json.load(open(path, encoding="utf-8"))


def save(plan, path=PLAN):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(plan, fh, indent=1)
    os.replace(tmp, path)


def main_hours(log=TRAIN_LOG):
    try:
        with open(log, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 65536))
            tail = fh.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return None
    for line in reversed(tail):
        m = HOURS_RE.search(line)
        if m:
            return float(m.group(1))
    return None


def on_verdict(plan, candidate, passed, cut_hours, detail, failed_rung=None):
    plan.setdefault("history", []).append(
        {"version": plan["version"], "candidate": candidate, "cut_hours": cut_hours, "passed": bool(passed),
         "bar": plan["bar"], "failed_rung": failed_rung, "at": time.strftime("%Y-%m-%d %H:%M"),
         "detail": detail})
    if passed:
        plan["last_release"] = {"version": plan["version"], "cut_hours": cut_hours, "failed_rung": failed_rung}
        plan["version"] += 1
        plan["window"] = 2 * plan["window"]
        plan["bar"] = bar_after(failed_rung)
        if plan["bar"] is None:
            plan["bar_note"] = (f"v{plan['version'] - 1}'s climb failed none of its rungs, so v{plan['version']}'s "
                                f"bar (3 above the first rung v{plan['version'] - 1} fails) is not known yet")
        else:
            plan.pop("bar_note", None)
        plan["next_cut_hours"] = round(cut_hours + plan["window"], 2)
    else:
        plan["next_cut_hours"] = round(cut_hours + plan.get("retest_hours", RETEST_HOURS), 2)
    plan["state"], plan["current"] = "waiting", None
    return plan
