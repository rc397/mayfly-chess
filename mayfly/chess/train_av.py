import os, sys, json, time, math, glob
# triton-windows ships its own C compiler but under some python installs it
# finds neither by itself, so point at them before torch imports triton
COMPILE = os.environ.get("COMPILE", "0") == "1"
if COMPILE:
    import importlib.util
    _spec = importlib.util.find_spec("triton")
    if os.name == "nt" and _spec and _spec.submodule_search_locations:
        _tdir = list(_spec.submodule_search_locations)[0]
        if os.path.exists(os.path.join(_tdir, "runtime", "tcc", "tcc.exe")):
            os.environ.setdefault("CC", os.path.join(_tdir, "runtime", "tcc", "tcc.exe"))
        if os.path.exists(os.path.join(_tdir, "backends", "nvidia", "include", "cuda.h")):
            os.environ.setdefault("CUDA_PATH", os.path.join(_tdir, "backends", "nvidia"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(
        os.environ.get("CKPT_DIR") or os.path.dirname(os.path.abspath(__file__)),
        "inductor_" + os.environ.get("PRECISION", "bf16").lower()))
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from chess_net import ChessNet, N_MOVES
from data_packed import PackedLoader
from data_av import AVLoader
from precision import apply_precision, autocast_ctx
from aside import Aside
import paths

E = os.environ.get
SHARDS = E("SHARDS", paths.under("shards"))
SOURCES = None if E("SOURCES", "lz,lc").lower() == "all" else E("SOURCES", "lz,lc").split(",")
D, LAYERS = int(E("D", 1024)), int(E("LAYERS", 16))
NHEAD, FF_MULT = int(E("NHEAD", 16)), float(E("FF_MULT", 2.0))
AV_BSZ, POL_BSZ = int(E("AV_BSZ", 96)), int(E("POL_BSZ", 32))
LR = float(E("LR", 1.2e-4))
# at small batches beta2 0.95 averages the squared gradient over only a few hundred
# positions. 0.999 beat 0.95 in three arms of 100,000 steps, top-1 44.1% against 42.7%
BETA2 = float(E("BETA2", 0.999))
DP_SHARE = float(E("DP_SHARE", 0.0))
W_Q = float(E("W_Q", 1.0))
# changes the objective, so off by default. without it the head
# spent about a quarter of its mass on moves that cant be played
MASK_LEGAL = E("MASK_LEGAL", "0") == "1"
# W_V=0 leaves the term out of the loss instead of multiplying by zero, so the head gets no gradient
W_V = float(E("W_V", 0.5))
# for ATT_DETACH steps the new heads learn on a detached trunk,
# so a random heads gradient cant shake a trained trunk
ATT = E("ATT", "0") == "1"
W_ATT = float(E("W_ATT", 1.0))
ATT_DETACH = int(E("ATT_DETACH", 20000))
DIST = int(E("DIST", 0))
W_QDIST = float(E("W_QDIST", 0.3))
W_VDIST = float(E("W_VDIST", 1.0))
DIST_DETACH = int(E("DIST_DETACH", 20000))
# MLH rows are ordinary policy rows as well, so the head costs no extra
# forward pass. huber on plies / 100 with a 10 ply knee, lc0s shape
MLH = E("MLH", "0") == "1"
W_MLH = float(E("W_MLH", 0.1))
MLH_DETACH = int(E("MLH_DETACH", 30000))
MLH_SHARE = float(E("MLH_SHARE", 0.25))
MLH_SINCE = E("MLH_SINCE", "2026-09-24 19:10")
SV_SHARE = float(E("SV_SHARE", 0.0))
# these rows teach the policy only. their values are mayflys own
# search, which did worse than the other value targets when tried
SV_ROWS = 0
# the action values stopped improving at about 3M iterations (q 0.467 then,
# 0.459 at 19.3M) while the policy kept improving. W_LZQ is the share of the
# action value loss taken from the policy rows teacher values
W_LZQ = float(E("W_LZQ", 0.0))
VAL_AV_BSZ = int(E("VAL_AV_BSZ", AV_BSZ))
ACCUM = max(1, int(E("ACCUM", 1)))
LR_SCALE = float(E("LR_SCALE", 1.0))
# muon state is AdamWs own, so a run can switch either way at a checkpoint with
# nothing reset. 0.26 matches what AdamWs step measured on these matrices
OPTIM = E("OPTIM", "adamw").lower()
MUON_MOMENTUM = float(E("MUON_MOMENTUM", 0.95))
MUON_SCALE = float(E("MUON_SCALE", 0.26))
MUON_NS = int(E("MUON_NS", 5))
EMA = [float(x) for x in E("EMA", "").split(",") if x.strip()]
VAL_FIXED = E("VAL_FIXED", "0") == "1"
_VAL_HELD = None
SDPA = E("SDPA", "0") == "1"
COMPILE_STEP = E("COMPILE_STEP", "0") == "1"
FUSED_ALL = E("FUSED_ALL", "0") == "1"
SYNC_FREE = E("SYNC_FREE", "0") == "1" and FUSED_ALL
HEAD_SPLIT = E("HEAD_SPLIT", "0") == "1"
LOADER_PIN = E("LOADER_PIN", "0") == "1"
LEGAL_WORKER = E("LEGAL_WORKER", "0") == "1"
FAST_AV = {"pin": LOADER_PIN}
FAST_POL = {"pin": LOADER_PIN, "legal_worker": LEGAL_WORKER}
TAG = E("TAG", "av")
INIT = E("INIT", "")
# every validation rewrites a 1.72 GB resume checkpoint, validating often wears out an ssd
VAL_EVERY = int(E("VAL_EVERY", 10000))
# tied to STALL_MINUTES in supervise.py, which must stay above roughly two save intervals
SAVE_EVERY = int(E("SAVE_EVERY", 5000))
DROPOUT = float(E("DROPOUT", 0.0))
PLAYING_FILE = E("PLAYING_FILE", os.path.join(E("CKPT_DIR", paths.under("ckpt")), "playing.flag"))
YIELD_MS = float(E("YIELD_MS", 40))      # 0 turns the courtesy off
YIELD_FOR = float(E("YIELD_FOR", 90))    # seconds after the last request that still counts
ASIDE_FILE = E("ASIDE_FILE", os.path.join(E("CKPT_DIR", paths.under("ckpt")), "gate_aside.flag"))
VAL_BATCHES = int(E("VAL_BATCHES", 40))
MAX_HOURS = float(E("MAX_HOURS", 5000))
RESUME = E("RESUME", "1") == "1"
SEED = int(E("SEED", 0))
# the training stream must not rewind on a restart, so the loaders get a fresh
# seed every start. validation stays on SEED + 1 so the yardstick doesnt move
DATA_SEED = int(E("DATA_SEED")) if E("DATA_SEED") else None
DP_THIN = int(E("DP_THIN", 32))
DP_DOWN_KEYS = E("DP_DOWN_KEYS", "")
DP_DOWN_WEIGHT = float(E("DP_DOWN_WEIGHT", 1.0))
LV_SHARE = float(E("LV_SHARE", 0.0))
LV_THIN = int(E("LV_THIN", 8))
FS_SHARE = float(E("FS_SHARE", 0.0))
FS_THIN = int(E("FS_THIN", 8))
DH_SHARE = float(E("DH_SHARE", 0.0))
DH_THIN = int(E("DH_THIN", 4))
ST_SHARE = float(E("ST_SHARE", 0.0))
ST_THIN = int(E("ST_THIN", 4))
# castle_by_king moved every castling target onto the kings
# own square, so a best score from before it is reset
YARDSTICK = "castle-by-king"
WARMUP = int(E("WARMUP", 12000))
HEARTBEAT = int(E("HEARTBEAT", 2000))
# versions at doubling hours. improvement is roughly logarithmic in time, so
# equal spacing in log time puts roughly equal improvement between versions
VERSION_AT = [float(x) for x in E("VERSION_AT", "24,48,96,192,384,768,1536,3072").split(",")]
VERSION_EVERY = float(E("VERSION_EVERY", 3072))
# the cooldown is for a copy of the run, never the run itself. a function of
# the iteration, so a cooled copy that dies resumes on the same curve
COOL_FROM = int(E("COOL_FROM", 0))
COOL_STEPS = int(E("COOL_STEPS", 0))
COOL_FLOOR = float(E("COOL_FLOOR", 0.01))


def cool_factor(it):
    if COOL_STEPS <= 0 or it < COOL_FROM:
        return 1.0
    x = min(1.0, (it - COOL_FROM) / COOL_STEPS)
    return COOL_FLOOR + (1.0 - COOL_FLOOR) * 0.5 * (1.0 + math.cos(math.pi * x))


def save_atomic(obj, path):
    tmp = path + ".part"
    torch.save(obj, tmp)
    # on windows the rename is refused while another process
    # has the target open, so wait for the reader, dont die
    for k in range(60):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == 59:
                raise
            time.sleep(1.0)


def versions_owed(hours):
    n = sum(1 for h in VERSION_AT if hours >= h)
    if n == len(VERSION_AT) and hours >= VERSION_AT[-1]:
        n += int((hours - VERSION_AT[-1]) // VERSION_EVERY)
    return n
ITERS = int(float(sys.argv[1])) if len(sys.argv) > 1 and sys.argv[1].replace(".", "").isdigit() \
    else int(float(E("ITERS", 4_000_000)))
device = "cuda" if torch.cuda.is_available() else "cpu"

CKPT_DIR = E("CKPT_DIR", HERE)
VERSION_DIR = E("VERSION_DIR", paths.under("versions"))
os.makedirs(VERSION_DIR, exist_ok=True)
CKPT = os.path.join(CKPT_DIR, f"ckpt_{TAG}.pt")
LAST = os.path.join(CKPT_DIR, f"ckpt_{TAG}_last.pt")
FREEZE_NOW = os.path.join(CKPT_DIR, "freeze_now.flag")
HIST = os.path.join(CKPT_DIR, f"hist_{TAG}.json")
VERSIONS = os.path.join(VERSION_DIR, "versions.json")


@torch.no_grad()
def recentre_policy(model, skip=None):
    w, b = model.policy.weight, model.policy.bias
    if skip is None:
        w.sub_(w.mean(0, keepdim=True))
        b.sub_(b.mean())
    else:
        # skip is a flag on the card, a skipped step leaves the head exactly as it was
        keep = (~skip).to(w.dtype)
        w.sub_(w.mean(0, keepdim=True) * keep)
        b.sub_(b.mean() * keep)


def opt_step(model, opt, scaler, sync_free=False, muon=None):
    if scaler is not None:
        scaler.unscale_(opt)                     # true gradients before the clip, so 1.0 still means 1.0
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if sync_free:
        bad = ~torch.isfinite(gn) | (gn > 50.0)
        opt.found_inf = bad.float()              # the fused kernel leaves weights, moments and step count alone
        try:
            opt.step()
        finally:
            del opt.found_inf
        if scaler is not None:
            scaler.update()
        recentre_policy(model, bad)
        return gn, ~bad
    gn = float(gn)
    if not math.isfinite(gn) or gn > 50.0:
        opt.zero_grad()
        if scaler is not None:
            scaler.update()                      # an overflow lowers the scale, without this it skips forever
        return gn, False
    # the optimiser steps itself, never scaler.step(opt). a resumed runs older param
    # groups come back as fused=None and that path asserts found_inf is None
    if muon is not None:
        muon.step()                              # the trunks matrices, it clears their gradients for AdamW
    opt.step()
    if scaler is not None:
        scaler.update()
    recentre_policy(model)
    return gn, True


def make_fused(opt, device):
    n = 0
    for g in opt.param_groups:
        if not g.get("fused"):
            g["fused"], g["foreach"] = True, None
            n += len(g["params"])
    for st in opt.state.values():
        if "step" in st and torch.is_tensor(st["step"]) and st["step"].device.type != "cuda":
            st["step"] = st["step"].to(device, torch.float32)
    return n


def lr_at(it, hours=0.0):
    return (LR * min(1.0, (it + 1) / WARMUP) * 0.5 ** max(0, versions_owed(hours) - 2)
            * cool_factor(it))


def read_versions(tries=3):
    if not os.path.exists(VERSIONS):
        released = sorted(glob.glob(os.path.join(VERSION_DIR, "mayfly_v*.pt")))
        if released:
            raise SystemExit(
                f"{VERSIONS} is missing but {len(released)} released version(s) sit beside it "
                f"({', '.join(os.path.basename(p) for p in released[:6])}). Refusing to go on: "
                f"with no manifest the trainer would freeze over them. Restore versions.json.")
        return []
    err = None
    for k in range(tries):
        try:
            with open(VERSIONS, encoding="utf-8-sig") as f:
                rows = json.load(f)
            [int(v["version"]) for v in rows]
            return rows
        except Exception as e:
            err = e
            if k + 1 < tries:
                time.sleep(2)
    raise SystemExit(
        f"cannot read {VERSIONS} ({type(err).__name__}: {err}). Refusing to go on: an unreadable "
        f"manifest used to read as 'no versions' and would have frozen today's weights over every "
        f"released one. Fix the file; the supervisor's restart will pick the run up from its last "
        f"save.")


def sealed_search():
    import subprocess
    code = ("import json, sys; sys.path.insert(0, %r); from mcts import default_search; "
            "print('SEALED ' + json.dumps(default_search()))" % HERE)
    # the seal is mcts.py defaults, never this processes environment. some names mean different
    # things here, MLH=1 trains the head but turns on the trees moves left utility in mcts
    import re
    names = set(re.findall(r'E\("([A-Z0-9_]+)"', open(os.path.join(HERE, "mcts.py"), encoding="utf-8").read()))
    names.add("MLH")
    env = {k: v for k, v in os.environ.items() if k not in names}
    try:
        r = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True,
                           text=True, timeout=300, env=env)
        for line in reversed(r.stdout.splitlines()):
            if line.startswith("SEALED "):
                return json.loads(line[len("SEALED "):])
        raise RuntimeError(f"exit {r.returncode}: {(r.stderr or '').strip()[-400:]}")
    except Exception as e:
        print(f"  a fresh interpreter could not read the search ({type(e).__name__}: {e}); "
              f"reloading mcts in this process instead", flush=True)
    import importlib
    import mcts
    held = {k: os.environ.pop(k) for k in list(os.environ) if k in names}
    try:
        return importlib.reload(mcts).default_search()
    finally:
        os.environ.update(held)


def freeze_version(n, model, it, hours, val, corpus):
    path = os.path.join(VERSION_DIR, f"mayfly_v{n}.pt")
    # a released version is never written over
    all_v = read_versions()
    if any(int(v["version"]) == n for v in all_v) or os.path.exists(path):
        raise SystemExit(
            f"refusing to freeze MayFly v{n}: it is already released "
            f"({'in versions.json' if any(int(v['version']) == n for v in all_v) else path}). "
            f"A frozen version is never overwritten.")
    # sealed before the weights are written. the seal can take minutes and a
    # trainer that died inside it would leave mayfly_vN.pt with no manifest row
    try:
        pinned = sealed_search()
    except Exception as e:
        print(f"  could not record the search settings: {type(e).__name__}: {e}", flush=True)
        pinned = {}
    save_atomic({"model": model.state_dict(), "iter": it, "val": val,
                 "version": n, "hours": round(hours, 2), "corpus": corpus,
                 "cfg": {"d": D, "layers": LAYERS, "nhead": NHEAD, "ff_mult": FF_MULT,
                         "qhead": True, "att": ATT, "dist": DIST, "mlh": MLH,
                         "sources": SOURCES}}, path)
    entry = {"version": n, "file": os.path.basename(path), "iter": it,
             "hours": round(hours, 2), "corpus": corpus,
             "at": time.strftime("%Y-%m-%d %H:%M:%S"), **val}
    if pinned:
        entry["search"] = pinned
        print(f"  sealed MayFly v{n} at release with all {len(pinned)} search settings: "
              f"{pinned}", flush=True)
    else:
        print(f"  MayFly v{n} FROZE WITHOUT A SEALED SEARCH. It will play today's defaults, "
              f"which is wrong the moment they change. Seal it by hand.", flush=True)
    # read again before writing, so a hand edit to versions.json during the seal is not lost
    if os.path.exists(VERSIONS):
        all_v = read_versions()
        if any(int(v["version"]) == n for v in all_v):
            raise SystemExit(f"refusing to record MayFly v{n}: versions.json gained it during the seal")
    all_v.append(entry)
    all_v.sort(key=lambda v: v["version"])
    tmp = VERSIONS + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:           # closed, and so complete, before the swap
        json.dump(all_v, f, indent=1)
    for k in range(60):
        try:
            os.replace(tmp, VERSIONS)
            break
        except PermissionError:
            if k == 59:
                raise
            time.sleep(1.0)
    print(f"  FROZE MayFly_v{n} at {hours:.1f}h, iter {it:,}, q {val['q']:.4f}, "
          f"policy {val['policy']:.4f}", flush=True)


def q_loss(out, mv, q):
    logit = out["qvalue"].float().gather(1, mv.view(-1, 1)).squeeze(1)
    return F.binary_cross_entropy_with_logits(logit, q), (torch.sigmoid(logit) - q).abs().mean()


_C = None


def centres(device):
    global _C
    if _C is None or _C.device != torch.device(device):
        from chess_net import bin_centres
        _C = bin_centres(DIST, device)
    return _C


def dist_loss(logits, target, centres):
    from chess_net import hl_gauss
    logits = logits.float()
    p = hl_gauss(target, logits.shape[-1])
    ce = -(p * F.log_softmax(logits, -1)).sum(-1).mean()
    mean = (F.softmax(logits, -1) * centres).sum(-1)
    return ce, (mean - target.float()).abs().mean()


def policy_ce(logits, pol, legal=None):
    logits = logits.float()
    if legal is not None:
        # -1e9 not -inf, a fully masked row would make log_softmax produce nan
        logits = logits.masked_fill(~legal, -1e9)
    return -(pol * F.log_softmax(logits, -1)).sum(-1).mean()


def policy_losses(out, pol, val, mat, king, pawns, mob, bish, aux, legal=None):
    lp = policy_ce(out["policy"], pol, legal)
    lv = F.binary_cross_entropy_with_logits(out["value"].float(), val)
    w = aux.view(-1, 1)
    n = aux.sum().clamp(min=1.0)
    msew = lambda a, b, k: (((a.float() - b) ** 2).mean(-1, keepdim=True) * k).sum() / n
    la = (msew(out["material"], mat, w) + msew(out["king"], king, w)
          + msew(out["pawns"], pawns, w) + msew(out["mob"].unsqueeze(-1), mob.unsqueeze(-1), w)
          + (F.binary_cross_entropy_with_logits(out["bishop"].float(), bish, reduction="none")
             .mean(-1, keepdim=True) * w).sum() / n)
    total = lp + 0.2 * la
    if W_V:
        total = total + W_V * lv
    return total, lp, lv


def mleft_loss(pred, plies, valid):
    w = valid.float()
    n = w.sum().clamp(min=1.0)
    err = pred.float() - plies / 100.0
    hub = F.huber_loss(pred.float(), plies / 100.0, reduction="none", delta=0.1)
    return (hub * w).sum() / n, (err.abs() * w).sum() / n * 100.0


def step_batch(model, used, av, pol, want_parts=False, dp=None, mlh=None, lv=None, fs=None, dh=None, st=None,
               sv=None, core=None, split=False):
    a, p, ml = gather_batch(av, pol, dp=dp, mlh=mlh, lv=lv, fs=fs, dh=dh, st=st, sv=sv)
    return (core or batch_loss)(model, used, a, p, ml, want_parts=want_parts, split=split)


def gather_batch(av, pol, dp=None, mlh=None, lv=None, fs=None, dh=None, st=None, sv=None):
    a = av.next()
    if dp is not None:
        d = dp.next()
        a = tuple(torch.cat([x, y], 0) for x, y in zip(a, d))
    if lv is not None:
        e = lv.next()
        a = tuple(torch.cat([x, y], 0) for x, y in zip(a, e))
    if fs is not None:
        f = fs.next()
        a = tuple(torch.cat([x, y], 0) for x, y in zip(a, f))
    if dh is not None:
        g = dh.next()
        a = tuple(torch.cat([x, y], 0) for x, y in zip(a, g))
    if st is not None:
        h = st.next()
        a = tuple(torch.cat([x, y], 0) for x, y in zip(a, h))
    p = pol.next()
    if mlh is not None:
        p = tuple(torch.cat([x, y], 0) for x, y in zip(p, mlh.next()))
    if sv is not None:
        p = tuple(torch.cat([x, y], 0) for x, y in zip(p, sv.next()))
    ml = None
    if MLH:
        p, ml = p[:-2], p[-2:]                      # plies left and whether the row carries it
    return a, p, ml


def batch_loss(model, used, a, p, ml, want_parts=False, split=False):
    ids = torch.cat([a[0], p[0]], 0)
    cast = torch.cat([a[1], p[1]], 0)
    hm = torch.cat([a[2], p[2]], 0)
    ep = torch.cat([a[3], p[3]], 0)
    n = a[0].shape[0]
    with autocast_ctx(used):
        out = model(ids, cast, hm, ep, split=n) if split else model(ids, cast, hm, ep)
    ra = (lambda t: t) if split else (lambda t: t[:n])          # an action-value head's rows
    rp = (lambda t: t) if split else (lambda t: t[n:])          # every other head's rows
    av_out = {"qvalue": ra(out["qvalue"])}
    pol_out = {k: (v[n:] if k == "h" else rp(v)) for k, v in out.items() if k not in ("qvalue", "qvalue_att")}
    lq, mae = q_loss(av_out, a[4], a[5])
    lpol, lp, lv = policy_losses(pol_out, *p[4:])
    # every float() here is a gpu sync that stalls the cpu, so only when want_parts asks
    d = (lambda t: float(t.detach())) if want_parts else (lambda t: None)
    parts = {"q": d(lq), "mae": d(mae), "policy": d(lp), "value": d(lv)}
    vr = p[4].shape[0] - SV_ROWS
    best = p[4][:vr].argmax(-1) if W_LZQ else None
    if W_LZQ:
        lzq, _ = q_loss({"qvalue": rp(out["qvalue"])[:vr]}, best, p[5][:vr])
        parts["lzq"] = d(lzq)
        lq = (1.0 - W_LZQ) * lq + W_LZQ * lzq
    total = W_Q * lq + lpol
    if "policy_att" in out:
        lq_att, _ = q_loss({"qvalue": ra(out["qvalue_att"])}, a[4], a[5])
        if W_LZQ:
            lzq_att, _ = q_loss({"qvalue": rp(out["qvalue_att"])[:vr]}, best, p[5][:vr])
            lq_att = (1.0 - W_LZQ) * lq_att + W_LZQ * lzq_att
        lp_att = policy_ce(rp(out["policy_att"]), p[4], p[12] if len(p) > 12 else None)
        total = total + W_ATT * (W_Q * lq_att + lp_att)
        parts.update({"att_q": d(lq_att), "att_policy": d(lp_att)})
    if DIST:
        c = centres(out["h"].device)
        lqd, qd_mae = dist_loss(model.qdist_of(out["h"][:n], a[4]), a[5], c)
        lvd, vd_mae = dist_loss(rp(out["vdist"])[:vr], p[5][:vr], c)
        total = total + W_QDIST * lqd + W_VDIST * lvd
        parts.update({"qdist": d(lqd), "qdist_mae": d(qd_mae),
                      "vdist": d(lvd), "vdist_mae": d(vd_mae)})
    if ml is not None and "mleft" in out:
        lm, m_mae = mleft_loss(rp(out["mleft"]), ml[0], ml[1])
        total = total + W_MLH * lm
        parts.update({"mleft": d(lm), "mleft_mae": d(m_mae)})
    return total, parts


def keep_outside_points(hist):
    try:
        on_file = json.load(open(HIST))
    except (OSError, ValueError):
        return hist
    have = {r.get("it") for r in hist}
    extra = [r for r in on_file if "src" in r and r.get("it") not in have]
    return sorted(hist + extra, key=lambda r: r.get("it", 0)) if extra else hist


@torch.no_grad()
def validate(model, used, av, pol, n, mlv=None, lvv=None, fsv=None, dhv=None, stv=None, ema=None):
    global _VAL_HELD
    if _VAL_HELD is not None:
        main, side = _VAL_HELD
    else:
        main = [(av.next(), pol.next()) for _ in range(n)]
        side = {k: ([ld.next() for _ in range(n)] if ld is not None else None)
                for k, ld in (("ml", mlv), ("lv", lvv), ("fs", fsv), ("dh", dhv), ("st", stv))}
        if VAL_FIXED:
            _VAL_HELD = (main, side)
    model.eval()
    v = _score(model, used, main, side, n)
    if ema:
        params = list(model.parameters())
        live = [p.detach().clone() for p in params]
        v["ema"] = {}
        for name, w in ema.items():
            torch._foreach_copy_(params, w)
            v["ema"][name] = _score(model, used, main, side, n)
        torch._foreach_copy_(params, live)
        del live
    model.train()
    return v


def _score(model, used, main, side, n):
    tot = {"q": 0.0, "mae": 0.0, "policy": 0.0, "value": 0.0, "top1": 0.0}
    # both metrics every time. the _legal pair is measured on what _expand hands to
    # PUCT and is the only one that compares a masked version with an unmasked one
    for a, p in main:
        with autocast_ctx(used):
            oa = model(a[0], a[1], a[2], a[3])
            op = model(p[0], p[1], p[2], p[3])
        lq, mae = q_loss(oa, a[4], a[5])
        tot["q"] += float(lq)
        tot["mae"] += float(mae)
        tot["policy"] += float(-(p[4] * F.log_softmax(op["policy"].float(), -1)).sum(-1).mean())
        tot["value"] += float(F.binary_cross_entropy_with_logits(op["value"].float(), p[5]))
        tot["top1"] += float((op["policy"].argmax(-1) == p[4].argmax(-1)).float().mean())
        lzq, lz_mae = q_loss(op, p[4].argmax(-1), p[5])
        tot["lz_q"] = tot.get("lz_q", 0.0) + float(lzq)
        tot["lz_mae"] = tot.get("lz_mae", 0.0) + float(lz_mae)
        if len(p) > 12:
            ml = op["policy"].float().masked_fill(~p[12], -1e9)
            tot["policy_legal"] = tot.get("policy_legal", 0.0) + float(
                -(p[4] * F.log_softmax(ml, -1)).sum(-1).mean())
            tot["top1_legal"] = tot.get("top1_legal", 0.0) + float(
                (ml.argmax(-1) == p[4].argmax(-1)).float().mean())
            # top-1 is peak strength, top-3 measures general play
            tot["top3_legal"] = tot.get("top3_legal", 0.0) + float(
                (ml.topk(3, -1).indices == p[4].argmax(-1, keepdim=True)).any(-1).float().mean())
        if DIST:
            c = centres(oa["h"].device)
            lqd, qd_mae = dist_loss(model.qdist_of(oa["h"], a[4]), a[5], c)
            lvd, vd_mae = dist_loss(op["vdist"], p[5], c)
            for k, v in (("qdist", lqd), ("qdist_mae", qd_mae),
                         ("vdist", lvd), ("vdist_mae", vd_mae)):
                tot[k] = tot.get(k, 0.0) + float(v)
        if "policy_att" in op:
            lq_att, _ = q_loss({"qvalue": oa["qvalue_att"]}, a[4], a[5])
            tot["att_q"] = tot.get("att_q", 0.0) + float(lq_att)
            if len(p) > 12:
                al = op["policy_att"].float().masked_fill(~p[12], -1e9)
                tot["att_policy_legal"] = tot.get("att_policy_legal", 0.0) + float(
                    -(p[4] * F.log_softmax(al, -1)).sum(-1).mean())
                tot["att_top1_legal"] = tot.get("att_top1_legal", 0.0) + float(
                    (al.argmax(-1) == p[4].argmax(-1)).float().mean())
                tot["att_top3_legal"] = tot.get("att_top3_legal", 0.0) + float(
                    (al.topk(3, -1).indices == p[4].argmax(-1, keepdim=True)).any(-1).float().mean())
    if side["ml"] is not None:
        for q in side["ml"]:
            with autocast_ctx(used):
                oq = model(q[0], q[1], q[2], q[3])
            if "mleft" in oq:
                lm, m_mae = mleft_loss(oq["mleft"], q[-2], q[-1])
                tot["mleft"] = tot.get("mleft", 0.0) + float(lm)
                tot["mleft_mae"] = tot.get("mleft_mae", 0.0) + float(m_mae)
    for k in ("lv", "fs", "dh", "st"):
        for a in side[k] or ():
            with autocast_ctx(used):
                oa = model(a[0], a[1], a[2], a[3])
            lq, mae = q_loss(oa, a[4], a[5])
            tot[f"{k}_q"] = tot.get(f"{k}_q", 0.0) + float(lq)
            tot[f"{k}_mae"] = tot.get(f"{k}_mae", 0.0) + float(mae)
    return {k: v / n for k, v in tot.items()}


if __name__ == "__main__":
    from pidfile import claim
    claim("train_av")

    # normal priority, whoever starts it. task scheduler starts tasks below normal
    # and the trainer would starve its loader, about half the steps an hour
    if os.name == "nt":
        import ctypes
        _k32 = ctypes.WinDLL("kernel32")        # its own handle types, not windll's shared ones (64-bit handles)
        _k32.GetCurrentProcess.restype = ctypes.c_void_p
        _k32.GetPriorityClass.argtypes = [ctypes.c_void_p]
        _k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        _me = _k32.GetCurrentProcess()
        _was = _k32.GetPriorityClass(_me)
        if _was != 0x20 and _k32.SetPriorityClass(_me, 0x20):      # NORMAL_PRIORITY_CLASS
            print(f"[priority] normal (started at class 0x{_was:x})", flush=True)

    torch.manual_seed(SEED)
    # read before anything slow, so an unreadable manifest stops
    # the trainer in seconds, not at the first validation
    print(f"versions on record: {len(read_versions())} in {VERSIONS}", flush=True)
    data_seed = DATA_SEED if DATA_SEED is not None else int.from_bytes(os.urandom(4), "little")
    print(f"[data] training loaders seeded {data_seed}, fresh this start so a resume does not "
          f"replay the stream (DATA_SEED={data_seed} reproduces it); validation stays on "
          f"SEED+1={SEED + 1}", flush=True)
    if LOADER_PIN or LEGAL_WORKER:
        print(f"[loaders] one pinned copy a batch on its own stream: {'on' if LOADER_PIN else 'off'}; legality "
              f"masks in worker processes: {'on' if LEGAL_WORKER else 'off'} (loader_fast.py)", flush=True)
    dp_rows = int(round(AV_BSZ * DP_SHARE))
    dp_rows = dp_rows if dp_rows > 0 and glob.glob(os.path.join(SHARDS, "dp_*.bin")) else 0
    lv_rows = int(round(AV_BSZ * LV_SHARE))
    if lv_rows and not glob.glob(os.path.join(SHARDS, "lv_*.bin")):
        print(f"[lichess] LV_SHARE={LV_SHARE:g} but no lv_* shard in {SHARDS}; slice off", flush=True)
        lv_rows = 0
    fs_rows = int(round(AV_BSZ * FS_SHARE))
    if fs_rows and not glob.glob(os.path.join(SHARDS, "fs_*.bin")):
        print(f"[fishtest] FS_SHARE={FS_SHARE:g} but no fs_* shard in {SHARDS}; slice off", flush=True)
        fs_rows = 0
    dh_rows = int(round(AV_BSZ * DH_SHARE))
    if dh_rows and not glob.glob(os.path.join(SHARDS, "dh_*.bin")):
        print(f"[deep] DH_SHARE={DH_SHARE:g} but no dh_* shard in {SHARDS}; slice off", flush=True)
        dh_rows = 0
    st_rows = int(round(AV_BSZ * ST_SHARE))
    if st_rows and not glob.glob(os.path.join(SHARDS, "st_*.bin")):
        print(f"[search] ST_SHARE={ST_SHARE:g} but no st_* shard in {SHARDS}; slice off", flush=True)
        st_rows = 0
    av = AVLoader(SHARDS, batch=AV_BSZ - dp_rows - lv_rows - fs_rows - dh_rows - st_rows, split="train", device=device,
                  seed=data_seed, refresh=600, **FAST_AV)
    if dp_rows and DP_DOWN_KEYS and DP_DOWN_WEIGHT < 1.0 and not os.path.exists(DP_DOWN_KEYS):
        # a weight asked for and not applied is a silent change of recipe, so stop rather than guess
        raise SystemExit(f"DP_DOWN_KEYS={DP_DOWN_KEYS} does not exist; not training without it")
    dp = (AVLoader(SHARDS, batch=dp_rows, split="train", device=device, seed=data_seed + 2,
                   refresh=600, prefix="dp", thin=DP_THIN, down_keys=DP_DOWN_KEYS or None,
                   down_weight=DP_DOWN_WEIGHT, **FAST_AV) if dp_rows else None)
    if dp is not None:
        print(f"[route 1] {dp_rows} of every {AV_BSZ} action values come from dp_* shards "
              f"({100 * dp_rows / AV_BSZ:.0f}%), reads thinned {DP_THIN}x", flush=True)
        if dp.down is not None:
            print(f"[route 1] {len(dp.down):,} pre-fix self-play positions drawn at weight "
                  f"{DP_DOWN_WEIGHT:g} ({DP_DOWN_KEYS})", flush=True)
    lv = lvv = None
    if lv_rows:
        lv = AVLoader(SHARDS, batch=lv_rows, split="train", device=device, seed=data_seed + 4,
                      refresh=600, prefix="lv", thin=LV_THIN, **FAST_AV)
        lvv = AVLoader(SHARDS, batch=VAL_AV_BSZ, split="val", device=device, seed=SEED + 1,
                       refresh=600, prefix="lv", **FAST_AV)
        print(f"[lichess] {lv_rows} of every {AV_BSZ} action values come from lv_* shards "
              f"({100 * lv_rows / AV_BSZ:.0f}%), reads thinned {LV_THIN}x; ChessBench keeps "
              f"{AV_BSZ - dp_rows - lv_rows - fs_rows - dh_rows - st_rows}", flush=True)
    fs = fsv = None
    if fs_rows:
        fs = AVLoader(SHARDS, batch=fs_rows, split="train", device=device, seed=data_seed + 5,
                      refresh=600, prefix="fs", thin=FS_THIN, **FAST_AV)
        fsv = AVLoader(SHARDS, batch=VAL_AV_BSZ, split="val", device=device, seed=SEED + 1,
                       refresh=600, prefix="fs", **FAST_AV)
        print(f"[fishtest] {fs_rows} of every {AV_BSZ} action values come from fs_* shards "
              f"({100 * fs_rows / AV_BSZ:.0f}%), reads thinned {FS_THIN}x; ChessBench keeps "
              f"{AV_BSZ - dp_rows - lv_rows - fs_rows - dh_rows - st_rows}", flush=True)
    dh = dhv = None
    if dh_rows:
        dh = AVLoader(SHARDS, batch=dh_rows, split="train", device=device, seed=data_seed + 6,
                      refresh=600, prefix="dh", thin=DH_THIN, **FAST_AV)
        dhv = AVLoader(SHARDS, batch=VAL_AV_BSZ, split="val", device=device, seed=SEED + 1,
                       refresh=600, prefix="dh", **FAST_AV)
        print(f"[deep] {dh_rows} of every {AV_BSZ} action values come from dh_* shards "
              f"({100 * dh_rows / AV_BSZ:.1f}%), reads thinned {DH_THIN}x; ChessBench keeps "
              f"{AV_BSZ - dp_rows - lv_rows - fs_rows - dh_rows - st_rows}", flush=True)
    st = stv = None
    if st_rows:
        st = AVLoader(SHARDS, batch=st_rows, split="train", device=device, seed=data_seed + 7,
                      refresh=600, prefix="st", thin=ST_THIN, **FAST_AV)
        stv = AVLoader(SHARDS, batch=VAL_AV_BSZ, split="val", device=device, seed=SEED + 1,
                       refresh=600, prefix="st", **FAST_AV)
        print(f"[search] {st_rows} of every {AV_BSZ} action values come from st_* shards "
              f"({100 * st_rows / AV_BSZ:.1f}%), reads thinned {ST_THIN}x; ChessBench keeps "
              f"{AV_BSZ - dp_rows - lv_rows - fs_rows - dh_rows - st_rows}", flush=True)
    avv = AVLoader(SHARDS, batch=VAL_AV_BSZ, split="val", device=device, seed=SEED + 1, refresh=600, **FAST_AV)
    mlh_rows = int(round(POL_BSZ * MLH_SHARE)) if MLH else 0
    sv_rows = int(round(POL_BSZ * SV_SHARE))
    if sv_rows and not glob.glob(os.path.join(SHARDS, "sv_*.bin")):
        print(f"[self-play] SV_SHARE={SV_SHARE:g} but no sv_* shard in {SHARDS}; slice off", flush=True)
        sv_rows = 0
    sv = None
    SV_ROWS = sv_rows
    if sv_rows:
        sv = PackedLoader(SHARDS, batch=sv_rows, split="train", device=device, seed=data_seed + 7,
                          sources=("sv",), refresh=600, legal=MASK_LEGAL, mleft=MLH, **FAST_POL)
        print(f"[self-play] {sv_rows} of every {POL_BSZ} policy rows come from sv_* shards "
              f"({100 * sv_rows / POL_BSZ:.0f}%), {len(sv.paths)} shard(s): the search's visit spread", flush=True)
    pol = PackedLoader(SHARDS, batch=POL_BSZ - mlh_rows - sv_rows, split="train", device=device,
                       seed=data_seed + 3, sources=SOURCES, refresh=600, legal=MASK_LEGAL,
                       mleft=MLH, **FAST_POL)
    mlh = mlv = None
    if MLH:
        since = time.mktime(time.strptime(MLH_SINCE, "%Y-%m-%d %H:%M"))
        mlh = PackedLoader(SHARDS, batch=mlh_rows, split="train", device=device,
                           seed=data_seed + 5, sources=("lz",), refresh=600, legal=MASK_LEGAL,
                           mleft=True, need_flag=8, min_mtime=since, **FAST_POL)
        mlv = PackedLoader(SHARDS, batch=POL_BSZ, split="val", device=device, seed=SEED + 2,
                           sources=("lz",), refresh=0, legal=True, mleft=True, need_flag=8,
                           min_mtime=since, val_size=8192,
                           val_cache=os.path.join(CKPT_DIR, f"val_mleft_{TAG}.npy"), **FAST_POL)
        # a set drawn while few labelled records existed would be the yardstick for
        # good, so its drawn again until it holds nearly 8,192 distinct positions
        uniq = len({r.tobytes() for r in mlv.fixed})
        if uniq < 0.95 * 8192:
            try:
                os.remove(os.path.join(CKPT_DIR, f"val_mleft_{TAG}.npy"))
            except OSError:
                pass
        print(f"[moves left] {mlh_rows} of every {POL_BSZ} policy rows carry plies left, from "
              f"{len(mlh.paths)} shard(s) written since {MLH_SINCE}; validation on "
              f"{len(mlv.fixed):,} labelled positions ({uniq:,} distinct"
              f"{', not kept, drawn again next start' if uniq < 0.95 * 8192 else ''})", flush=True)
    # the validation loader always masks, so a version trained
    # without the mask still records what it would score with one
    polv = PackedLoader(SHARDS, batch=POL_BSZ, split="val", device=device, seed=SEED + 1,
                        sources=SOURCES, refresh=600, legal=True,
                        val_cache=os.path.join(CKPT_DIR, f"val_policy_{TAG}.npy"), **FAST_POL)
    print(av.describe(), flush=True)
    print(pol.describe(), flush=True)

    model = ChessNet(d=D, nhead=NHEAD, layers=LAYERS, dim_ff=int(FF_MULT * D), qhead=True,
                     dropout=DROPOUT,
                     att=ATT, dist=DIST, mlh=MLH).to(device)
    model, used = apply_precision(model)
    model.fast_attn = SDPA
    # fp16 scales its loss or five exponent bits flush the smallest gradients to
    # zero. starts at 1,024, the default 65,536 overflowed the very first step
    scaler = torch.amp.GradScaler("cuda", init_scale=2.0 ** 10) if used == "fp16acc" else None
    scaler_state = lambda: scaler.state_dict() if scaler is not None else None      # rides in every resume save
    # validation stays in bf16 whatever the training precision, thats how the search runs the net
    used_val = "bf16" if used == "fp16acc" else used
    core = torch.compile(batch_loss) if COMPILE and COMPILE_STEP else None
    fwd = torch.compile(model) if COMPILE and not COMPILE_STEP else model
    if COMPILE:
        print(f"torch.compile on: the first step compiles (about 2 minutes); inductor cache "
              f"{os.environ.get('TORCHINDUCTOR_CACHE_DIR')}", flush=True)
    if SDPA or COMPILE_STEP or FUSED_ALL or SYNC_FREE or HEAD_SPLIT:
        print(f"[kernels] SDPA={int(SDPA)} COMPILE_STEP={int(COMPILE_STEP)} FUSED_ALL={int(FUSED_ALL)} "
              f"SYNC_FREE={int(SYNC_FREE)} HEAD_SPLIT={int(HEAD_SPLIT)}", flush=True)
    # optional heads get optimizer groups of their own after the original two,
    # so a checkpoint from before they existed still loads its AdamW moments
    is_att = lambda name: name.split(".")[0] in ("ln_sq", "att", "att_q")
    is_dist = lambda name: name.split(".")[0] in ("qdist", "vdist")
    is_mlh = lambda name: name.split(".")[0] == "mleft"
    named = [(n, p) for n, p in model.named_parameters()
             if not is_att(n) and not is_dist(n) and not is_mlh(n)]
    def _adamw(**kw):
        return torch.optim.AdamW(
            [{"params": [p for _, p in named if p.ndim > 1], "weight_decay": 0.05},
             {"params": [p for _, p in named if p.ndim <= 1], "weight_decay": 0.0}],
            lr=LR, betas=(0.9, BETA2), **kw)
    try:
        opt = _adamw(fused=True)
    except (RuntimeError, ValueError, TypeError) as e:
        print(f"  fused AdamW unavailable ({e}), using the unfused one", flush=True)
        opt = _adamw()
    extra = []
    if ATT:
        extra.append({"params": [p for n, p in model.named_parameters() if is_att(n)],
                      "weight_decay": 0.05})
    if DIST:
        extra.append({"params": [p for n, p in model.named_parameters() if is_dist(n)],
                      "weight_decay": 0.05})
    if MLH:
        extra.append({"params": [p for n, p in model.named_parameters() if is_mlh(n)],
                      "weight_decay": 0.05})
    print(f"{model.num_params()/1e6:.1f}M params | d{D} x {LAYERS} | "
          f"batch {AV_BSZ} action values + {POL_BSZ} positions | {used} | {device}", flush=True)

    start, hist, best, trained, att_since, dist_since = 0, [], 1e9, 0.0, None, None
    mlh_since, ck = None, None
    # RESUME=1 with no checkpoint means something is
    # misconfigured, dont train a fresh model over the real run
    if RESUME and not os.path.exists(LAST) and E("FRESH", "0") != "1":
        raise SystemExit(
            f"RESUME is on but {LAST} does not exist. Refusing to start from scratch: check "
            f"CKPT_DIR (currently {CKPT_DIR}). Set FRESH=1 if a new run really is what you want.")
    if RESUME and os.path.exists(LAST):
        ck = torch.load(LAST, map_location=device)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        # strict except for the new heads, which a checkpoint from before them lacks
        bad = [k for k in missing if not is_att(k) and not is_dist(k) and not is_mlh(k)]
        bad += list(unexpected)
        if bad:
            raise SystemExit(f"checkpoint does not match the model: {bad[:6]}")
        if missing:
            print(f"{len(missing)} head tensor(s) NEW in this run, at their init: "
                  f"{', '.join(sorted({k.split('.')[0] for k in missing}))}", flush=True)
        # groups are matched by family, not counted. one switched on
        # later can sit between the ones the checkpoint had
        name_of = {id(p): k for k, p in model.named_parameters()}
        knew = [g for g in extra if not any(name_of[id(p)] in missing for p in g["params"])]
        first = {id(g["params"][0]): i for i, g in enumerate(extra)}
        try:
            for g in knew:                           # groups the checkpoint already knew about
                opt.add_param_group(g)
            opt.load_state_dict(ck["optim"])         # the moments every old parameter had
        except (ValueError, KeyError) as e:
            print(f"optimiser state not loadable ({type(e).__name__}); fresh moments", flush=True)
        if scaler is not None and ck.get("scaler"):
            scaler.load_state_dict(ck["scaler"])     # the loss scale it had reached, not the default again
        added = {id(g["params"][0]) for g in opt.param_groups}
        for g in extra:                              # and fresh ones for the new heads only
            if id(g["params"][0]) not in added:
                opt.add_param_group(g)
        opt.param_groups[2:] = sorted(opt.param_groups[2:], key=lambda g: first[id(g["params"][0])])
        start, hist, best = ck["iter"] + 1, ck.get("hist", []), ck.get("best", 1e9)
        # saved param groups carry the betas they were saved with and
        # override the constructor, so BETA2 is written back here
        for g in opt.param_groups:
            g["betas"] = (g["betas"][0], BETA2)
        if ck.get("yardstick") != YARDSTICK:
            print(f"validation yardstick is now '{YARDSTICK}' (the checkpoint's was "
                  f"{ck.get('yardstick')!r}): best {best:.4f} was measured the old way and is "
                  f"reset, so the best-of checkpoint follows the new numbers", flush=True)
            best = 1e9
        trained = ck.get("trained_hours", 0.0)
        att_since = ck.get("att_since")
        if ATT and att_since is None:
            att_since = start
        dist_since = ck.get("dist_since")
        if DIST and dist_since is None:
            dist_since = start
        mlh_since = ck.get("mlh_since")
        if MLH and mlh_since is None:
            mlh_since = start
        print(f"RESUMED at iter {start:,}, best {best:.4f}, "
              f"{trained:.1f}h of training behind it", flush=True)
        off = float(model.policy.weight.mean(0) @ model.policy.weight.mean(0)) ** 0.5
        recentre_policy(model)
        print(f"policy head centred (mean-row norm was {off:.3f})", flush=True)
    elif INIT:
        p = os.path.join(HERE, f"ckpt_{INIT}.pt")
        ck = torch.load(p, map_location=device)
        missing, unexpected = model.load_state_dict(ck["model"], strict=False)
        print(f"started from {os.path.basename(p)} at iter {ck.get('iter', '?')}; "
              f"{len(missing)} new tensor(s) left at init: {', '.join(missing) or 'none'}",
              flush=True)

    params = list(model.parameters())
    pnames = [n for n, _ in model.named_parameters()]
    ema = {}
    for dec in EMA:
        got = ((ck or {}).get("ema") or {}).get(f"{dec:g}") or {}
        ema[f"{dec:g}"] = [got[n].to(device).float() if n in got else p.detach().clone().float()
                           for n, p in zip(pnames, params)]
        print(f"[ema] {dec:g}: weights averaged over about {1 / (1 - dec):,.0f} steps, "
              f"{'carried on from the checkpoint' if got else 'starting at the live weights'}", flush=True)
    ema_state = lambda: ({k: dict(zip(pnames, w)) for k, w in ema.items()} if ema else None)
    # keeping the dict would hold a second copy of the weights on the card for the whole run
    ck = None
    for g in extra[len(opt.param_groups) - 2:]:
        opt.add_param_group(g)                       # a fresh run, or one started from INIT
    muon = None
    if OPTIM == "muon":
        from muon import Muon, is_trunk_matrix
        mats = [(n, p) for n, p in model.named_parameters() if is_trunk_matrix(n)]
        muon = Muon(opt, mats, momentum=MUON_MOMENTUM, scale=MUON_SCALE, steps=MUON_NS)
        warm = sum(1 for _, p in mats if "exp_avg" in opt.state[p])
        print(f"[optim] muon on {len(mats)} trunk matrices ({sum(p.numel() for _, p in mats) / 1e6:.0f}M params), "
              f"momentum {MUON_MOMENTUM}, step RMS {MUON_SCALE}, {MUON_NS} Newton-Schulz steps; {warm} carry on "
              f"from AdamW's own momentum; the rest stays on AdamW", flush=True)
    elif OPTIM != "adamw":
        raise SystemExit(f"OPTIM={OPTIM}: adamw or muon")
    if FUSED_ALL and device == "cuda":
        n = make_fused(opt, device)
        if n:
            print(f"[kernels] {n} parameter tensors moved from the multi-tensor AdamW onto the fused one", flush=True)
    if SYNC_FREE and (muon is not None or ema):
        raise SystemExit("SYNC_FREE takes a plain AdamW run: it has no skip flag for Muon or the averages")
    if W_LZQ and HEAD_SPLIT:
        raise SystemExit("W_LZQ reads the action-value head on the policy rows, and HEAD_SPLIT runs it only on the "
                         "action-value rows")
    if W_LZQ:
        print(f"[leela evals] {100 * W_LZQ:.0f}% of the action-value loss from the {POL_BSZ} policy rows' own values "
              f"of their best move, {100 * (1 - W_LZQ):.0f}% from the {AV_BSZ} action-value rows", flush=True)
    if ATT and att_since is None:
        att_since = start
    if DIST and dist_since is None:
        dist_since = start
    if MLH and mlh_since is None:
        mlh_since = start
    n_of = lambda pred: sum(p.numel() for n, p in model.named_parameters() if pred(n))
    if MLH:
        print(f"moves-left head: {n_of(is_mlh)/1e3:.0f}K params, own optimiser group, on a "
              f"detached trunk until iter {mlh_since + MLH_DETACH:,}, then end to end at "
              f"weight {W_MLH}", flush=True)
    if ATT:
        print(f"attention heads: {n_of(is_att)/1e6:.2f}M params, own optimiser group, on a "
              f"detached trunk until iter {att_since + ATT_DETACH:,}, then end to end at "
              f"weight {W_ATT}", flush=True)
    if DIST:
        print(f"distributional heads: {n_of(is_dist)/1e6:.2f}M params, {DIST} buckets; qdist "
              f"detached until iter {dist_since + DIST_DETACH:,} then at weight {W_QDIST}; "
              f"vdist is a read-out and never reaches the trunk", flush=True)

    if COOL_STEPS > 0:
        print(f"COOLDOWN: the rate falls by a half cosine to {COOL_FLOOR:g} of itself over iterations "
              f"{COOL_FROM:,} to {COOL_FROM + COOL_STEPS:,}: {lr_at(max(start, COOL_FROM), trained):.3g} now, "
              f"{lr_at(COOL_FROM + COOL_STEPS, trained):.3g} at the end", flush=True)
    t0 = time.time()
    gnorm, skipped = 1.0, 0
    if SYNC_FREE:
        gnorm_t = torch.ones((), device=device)
        skipped_t = torch.zeros((), dtype=torch.long, device=device)
    aside = Aside(ASIDE_FILE, os.path.join(CKPT_DIR, "train_heartbeat")) if ASIDE_FILE else None
    model.train()
    for it in range(start, ITERS + 1):
        if SYNC_FREE and (it % VAL_EVERY == 0 or (HEARTBEAT and it % HEARTBEAT == 0)):
            was, gnorm, skipped = skipped, float(gnorm_t), int(skipped_t)       # read only when printed
            if skipped > was:
                print(f"  {skipped - was} step(s) skipped before it {it:,} ({skipped} so far"
                      f"{f', loss scale {scaler.get_scale():g}' if scaler is not None else ''})", flush=True)
        if it % VAL_EVERY == 0:
            v = validate(model, used_val, avv, polv, VAL_BATCHES, mlv=mlv, lvv=lvv, fsv=fsv, dhv=dhv, stv=stv,
                         ema=ema or None)
            el = time.time() - t0
            hours = trained + el / 3600
            rate = (it - start) * (AV_BSZ + POL_BSZ) / max(el, 1)
            hist.append({"it": it, **v, "t": round(el, 1), "pos_s": round(rate),
                         "av_corpus": len(av), "pol_corpus": len(pol),
                         "grad": round(gnorm, 3), "skipped": skipped})
            hist = keep_outside_points(hist)
            json.dump(hist, open(HIST, "w"), indent=1)
            # select on the objective actually being trained. with MASK_LEGAL on the
            # unmasked policy may drift up and freeze the best-of checkpoint at old weights
            score = v["q"] + v.get("policy_legal", v["policy"])
            if score < best:
                best = score
                save_atomic({"model": model.state_dict(), "iter": it, "val": v,
                             "yardstick": YARDSTICK,
                             "cfg": {"d": D, "layers": LAYERS, "nhead": NHEAD,
                                     "ff_mult": FF_MULT, "qhead": True, "att": ATT,
                                     "dist": DIST, "mlh": MLH, "sources": SOURCES,
                                     "dropout": DROPOUT}}, CKPT)
            save_atomic({"model": model.state_dict(), "optim": opt.state_dict(), "iter": it,
                         "hist": hist, "best": best, "trained_hours": hours,
                         "att_since": att_since, "dist_since": dist_since, "mlh_since": mlh_since,
                         "yardstick": YARDSTICK, "data_seed": data_seed, "scaler": scaler_state(),
                         "ema": ema_state()}, LAST)
            # a version is owed whenever the clock has passed another
            # multiple, so a restart picks up the count from the hours
            want = versions_owed(hours)
            have = max([int(v["version"]) for v in read_versions()] or [0])
            if os.path.exists(FREEZE_NOW):
                want = max(want, have + 1)
                print(f"  freeze_now: cutting version {want} on request", flush=True)
                try:
                    os.remove(FREEZE_NOW)
                except OSError:
                    pass
            for n in range(have + 1, want + 1):
                freeze_version(n, model, it, hours, {k: x for k, x in v.items() if k != "ema"}, len(av))
            print(f"  it {it:8,}  lr {lr_at(it, hours):.3g}  "
                  f"q {v['q']:.4f}  mae {v['mae']:.4f}  "
                  f"policy {v['policy']:.4f}  top1 {v['top1']:.4f}"
                  + (f"  top1L {v['top1_legal']:.4f}" if "top1_legal" in v else "")
                  + (f"  attL {v['att_policy_legal']:.4f}  att1L {v['att_top1_legal']:.4f}"
                     f"  attq {v['att_q']:.4f}" if "att_policy_legal" in v else "")
                  + (f"  qdist {v['qdist']:.4f}/{v['qdist_mae']:.4f}"
                     f"  vdist {v['vdist']:.4f}/{v['vdist_mae']:.4f}" if "qdist" in v else "")
                  + (f"  lvq {v['lv_q']:.4f}/{v['lv_mae']:.4f}" if "lv_q" in v else "")
                  + (f"  fsq {v['fs_q']:.4f}/{v['fs_mae']:.4f}" if "fs_q" in v else "")
                  + (f"  dhq {v['dh_q']:.4f}/{v['dh_mae']:.4f}" if "dh_q" in v else "")
                  + (f"  stq {v['st_q']:.4f}/{v['st_mae']:.4f}" if "st_q" in v else "")
                  + (f"  lzq {v['lz_q']:.4f}/{v['lz_mae']:.4f}" if "lz_q" in v else "")
                  + f"  value {v['value']:.4f}  "
                  f"{rate:.0f} pos/s  grad {gnorm:.2f}  "
                  f"av {len(av)/1e9:.2f}B  {hours:.2f}h", flush=True)
            for k, e in v.get("ema", {}).items():
                print(f"    ema {k}: q {e['q']:.4f}  policyL {e.get('policy_legal', e['policy']):.4f}"
                      f"  top1L {e.get('top1_legal', e['top1']):.4f}"
                      + (f"  lvq {e['lv_q']:.4f}" if "lv_q" in e else "")
                      + (f"  dhq {e['dh_q']:.4f}" if "dh_q" in e else "")
                      + (f"  lzq {e['lz_q']:.4f}" if "lz_q" in e else ""), flush=True)
            if el / 3600 > MAX_HOURS:
                print("time cap reached", flush=True)
                break
        if it == ITERS:
            if it % VAL_EVERY != 0 and it != start:
                # the run ends between validations, so keep what was trained since the last save
                save_atomic({"model": model.state_dict(), "optim": opt.state_dict(), "iter": it,
                             "hist": hist, "best": best,
                             "trained_hours": trained + (time.time() - t0) / 3600,
                             "att_since": att_since, "dist_since": dist_since,
                             "mlh_since": mlh_since, "yardstick": YARDSTICK,
                             "data_seed": data_seed, "scaler": scaler_state(), "ema": ema_state()}, LAST)
            break
        if SAVE_EVERY and it % SAVE_EVERY == 0 and it != start and it % VAL_EVERY != 0:
            save_atomic({"model": model.state_dict(), "optim": opt.state_dict(), "iter": it,
                         "hist": hist, "best": best,
                         "trained_hours": trained + (time.time() - t0) / 3600,
                         "att_since": att_since, "dist_since": dist_since, "mlh_since": mlh_since,
                         "yardstick": YARDSTICK, "data_seed": data_seed, "scaler": scaler_state(),
                         "ema": ema_state()}, LAST)
        if HEARTBEAT and it % HEARTBEAT == 0 and it != start:
            print(f"    {it:,}  {(it-start)*(AV_BSZ+POL_BSZ)/max(time.time()-t0,1):.0f} pos/s  "
                  f"grad {gnorm:.1f}  {trained + (time.time()-t0)/3600:.2f}h", flush=True)
        for g in opt.param_groups:
            g["lr"] = LR_SCALE * lr_at(it, trained + (time.time() - t0) / 3600)
        if ATT:
            model.att_detach = (it - att_since) < ATT_DETACH
        if DIST:
            model.dist_detach = (it - dist_since) < DIST_DETACH
        if MLH:
            model.mlh_detach = (it - mlh_since) < MLH_DETACH
        # t0 moves on by the wait, so the trained hours and the pace leave it out
        if aside is not None:
            t0 += aside.wait(it, lambda m: print(m, flush=True))
        # give the gpu back while somebody is playing, a live games
        # few ms of work would queue behind a training step
        if YIELD_MS:
            try:
                playing = time.time() - os.stat(PLAYING_FILE).st_mtime < YIELD_FOR
            except OSError:
                playing = False
            if playing:
                time.sleep(YIELD_MS / 1000.0)
        loss, _ = step_batch(fwd, used, av, pol, dp=dp, mlh=mlh, lv=lv, fs=fs, dh=dh, st=st, sv=sv,
                             core=core, split=HEAD_SPLIT)
        micro = (it - start) % ACCUM                # which of the ACCUM batches this is
        if micro == 0:
            opt.zero_grad()
        if ACCUM > 1:
            loss = loss / ACCUM
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if micro != ACCUM - 1:
            continue                                 # still adding up the step's batches
        gn, ok = opt_step(model, opt, scaler, SYNC_FREE, muon)
        if SYNC_FREE:
            skipped_t += (~ok).long()
            gnorm_t = torch.where(ok, 0.98 * gnorm_t + 0.02 * gn, gnorm_t)
        elif not ok:
            skipped += 1
            if skipped % 20 == 1:
                print(f"  skipped a batch at it {it:,}, grad norm {gn:.1f} ({skipped} so far"
                      f"{f', loss scale {scaler.get_scale():g}' if scaler is not None else ''})", flush=True)
        else:
            gnorm = 0.98 * gnorm + 0.02 * gn
            if ema:
                with torch.no_grad():
                    for k, w in ema.items():
                        torch._foreach_lerp_(w, params, 1.0 - float(k))

    print(f"\nDONE {TAG}  best {best:.4f}  {(time.time()-t0)/3600:.2f}h", flush=True)
    av.close(); avv.close(); pol.close(); polv.close()
