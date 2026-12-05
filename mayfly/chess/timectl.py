import os

E = os.environ.get
# falls with the ply but never below a floor, a long game
# isnt about to end just because the estimate says so
MOVES_EARLY = float(E("TM_MOVES_EARLY", 44.0))
MOVES_DECAY = float(E("TM_MOVES_DECAY", 0.4))
MOVES_FLOOR = float(E("TM_MOVES_FLOOR", 12.0))
# most of the increment, not all, or a long game drifts down to
# the increment and every move gets the same shallow depth
INC_SHARE = float(E("TM_INC_SHARE", 0.85))
# no single move takes more than this share of whats left. this is the whole flag guard
MAX_SHARE = float(E("TM_MAX_SHARE", 0.25))
# below this its time trouble, play on the increment alone
PANIC = float(E("TM_PANIC", 1.0))


# a move costs the clock more than its search, about 0.4 to 0.6
# s online. without it no increment games past 50 moves flagged
OVERHEAD = float(E("TM_OVERHEAD", 0.6))
# clock only draining, plan for a long game. a won ending can take thirty moves to convert
SUDDEN_FLOOR = float(E("TM_SUDDEN_FLOOR", 40.0))


def sudden(inc, overhead=None):
    """true when the increment doesnt pay for a moves overhead, so the clock only drains"""
    return INC_SHARE * float(inc or 0.0) < (OVERHEAD if overhead is None else float(overhead))


def moves_left(ply, inc=None, floor=None, overhead=None):
    n = max(MOVES_FLOOR if floor is None else float(floor), MOVES_EARLY - MOVES_DECAY * ply)
    if inc is not None and sudden(inc, overhead):
        n = max(n, SUDDEN_FLOOR)
    return n


# under this much clock the stretch is off whatever the increment
LOW_CLOCK = float(E("TM_LOW_CLOCK", 15.0))


# the stretch is paid on average, not only in the worst case.
# without this games spent about 1.4 times the plan and ran short
EXT_AVG = float(E("TM_EXT_AVG", 1.25))
EXT_AVG_SUDDEN = float(E("TM_EXT_AVG_SUDDEN", 1.16))


def search_share(secs, remaining, inc, ext=1.6, avg=1.0, overhead=None, avg_sudden=None):
    if secs is None:
        return secs
    if float(remaining) < LOW_CLOCK:
        return max(MOVE_NOW, secs / max(1.0, ext))
    if sudden(inc, overhead):
        return max(MOVE_NOW, secs / max(1.0, ext if avg_sudden is None else avg_sudden))
    if avg <= 1.0:
        return secs
    return max(MOVE_NOW, secs / float(avg))


OPEN_SPEND = float(E("TM_OPEN_SPEND", 0.4))   # share of a normal allocation on move one
OPEN_PLIES = int(E("TM_OPEN_PLIES", 16))     # ramped back to full by here


def opening_factor(ply, open_spend=1.0, open_plies=OPEN_PLIES):
    if open_spend >= 1.0 or open_plies <= 0:
        return 1.0
    t = min(1.0, max(0, ply) / float(open_plies))
    return open_spend + (1.0 - open_spend) * t


# zero must mean move now, never no clock. the search reads seconds=0.0 as no deadline
MOVE_NOW = 0.001


def allocate(remaining, inc=0.0, ply=0, floor=0.05, spend=1.0, ext=1.6, opp=None, parity=0.0,
             open_spend=1.0, open_plies=OPEN_PLIES, overhead=None, floor_moves=None):
    remaining = max(0.0, float(remaining))
    keep = max(0.15, 0.05 * remaining)
    room = max(0.0, remaining - keep) / max(1.0, ext)
    if overhead is None:
        free = INC_SHARE * inc                                   # the increment spent on thinking
        owed = max(0.0, OVERHEAD - INC_SHARE * inc)              # the overhead it leaves unpaid
    else:
        free = min(INC_SHARE * inc, max(0.0, inc - float(overhead)))
        owed = max(0.0, float(overhead) - inc)
    if remaining <= PANIC:
        # no time to think, so move on what the increment will refund, or a tenth of the rest
        return max(MOVE_NOW, min(room, remaining * 0.10 + free))
    n = moves_left(ply, inc, floor_moves, overhead)
    # no cap on the reserve. capping it at half the
    # clock flagged more 1+0 and 2+0 games in simulation
    reserve = owed * n                                           # the overhead every move still owes
    want = (max(0.0, remaining - PANIC - reserve) / n) * opening_factor(ply, open_spend, open_plies)
    want += free
    if parity > 0.0 and opp is not None:
        want += parity * max(0.0, remaining - max(0.0, float(opp))) / n
    return max(MOVE_NOW, min(floor, room), min(want * spend, remaining * MAX_SHARE, room))


SURPLUS = float(E("TM_SURPLUS", 1.0))       # all of the lead, down to parity
DEEP_SHARE = float(E("TM_DEEP_SHARE", 0.5))  # and never more than half its own clock on one move


def ceiling(remaining, opp=None, inc=0.0, ply=0, floor=0.05, spend=1.0, parity=1.0, deep=DEEP_SHARE,
            base=None):
    remaining = max(0.0, float(remaining))
    keep = max(0.15, 0.05 * remaining)
    if base is None:
        base = allocate(remaining, inc, ply, floor, spend, ext=1.0) * 1.6
    room = max(0.0, remaining - keep)
    if parity <= 0.0 or opp is None:
        return max(MOVE_NOW, min(base, room))
    lead = max(0.0, remaining - max(0.0, float(opp)))
    return max(MOVE_NOW, min(max(base, base + parity * lead), deep * remaining, room))


def describe(base, inc):
    total = base + 40 * inc
    kind = ("bullet" if total < 180 else "blitz" if total < 600
            else "rapid" if total < 3600 else "classical")
    mins = base / 60
    label = f"{mins:g}+{inc:g}" if base % 60 == 0 else f"{base:g}s+{inc:g}"
    return f"{label} {kind}"
