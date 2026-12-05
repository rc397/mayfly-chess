import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
E = os.environ.get
A_KEYS = ("ids", "cast", "hm", "ep", "mv", "q")
P_KEYS = ("ids", "cast", "hm", "ep", "pol", "val", "mat", "king", "pawns", "mob", "bish", "aux")
INTS = {"ids", "hm", "ep", "mv"}


def slices(total_av, total_pol):
    import train_av as T
    S = T.SHARDS
    has = lambda p: any(f.startswith(p + "_") for f in os.listdir(S))  # noqa: E731
    dp = int(round(total_av * T.DP_SHARE)) if T.DP_SHARE and has("dp") else 0
    lv = int(round(total_av * T.LV_SHARE)) if T.LV_SHARE and has("lv") else 0
    dh = int(round(total_av * T.DH_SHARE)) if T.DH_SHARE and has("dh") else 0
    mlh = int(round(total_pol * T.MLH_SHARE)) if T.MLH else 0
    return total_av - dp - lv - dh, dp, lv, dh, total_pol - mlh, mlh


def make_loaders(seed, sizes):
    import train_av as T
    from data_av import AVLoader
    from data_packed import PackedLoader
    S = T.SHARDS
    av_n, dp_n, lv_n, dh_n, pol_n, mlh_n = sizes
    jitter = np.random.default_rng(seed + 99)
    pool = lambda: int(16_000 * jitter.uniform(0.75, 1.25))  # noqa: E731
    mk = lambda **kw: AVLoader(S, split="train", device="cpu", refresh=0, pool_size=pool(), **kw)  # noqa: E731
    avs = [mk(batch=av_n, seed=seed)]
    if dp_n:
        avs.append(mk(batch=dp_n, seed=seed + 2, prefix="dp", thin=T.DP_THIN, down_keys=T.DP_DOWN_KEYS or None,
                      down_weight=T.DP_DOWN_WEIGHT))
    if lv_n:
        avs.append(mk(batch=lv_n, seed=seed + 4, prefix="lv", thin=T.LV_THIN))
    if dh_n:
        avs.append(mk(batch=dh_n, seed=seed + 6, prefix="dh", thin=T.DH_THIN))
    pols = [PackedLoader(S, batch=pol_n, split="train", device="cpu", seed=seed + 3, sources=T.SOURCES, refresh=0,
                         legal=T.MASK_LEGAL, mleft=T.MLH, pool_size=pool())]
    if mlh_n:
        pols.append(PackedLoader(S, batch=mlh_n, split="train", device="cpu", seed=seed + 5, sources=("lz",),
                                 refresh=0, legal=T.MASK_LEGAL, mleft=True, need_flag=8, pool_size=pool()))
    p_keys = P_KEYS + (("legal",) if T.MASK_LEGAL else ()) + (("mleft", "mlv") if T.MLH else ())
    return avs, pols, p_keys


def next_batch(avs, pols, p_keys):
    a = [np.concatenate(z) for z in zip(*[[t.numpy() for t in L.next()] for L in avs])]
    p = [np.concatenate(z) for z in zip(*[[t.numpy() for t in L.next()] for L in pols])]
    batch = {"a_" + k: (v.astype(np.int32) if k in INTS else v) for k, v in zip(A_KEYS, a)}
    batch.update({"p_" + k: (v.astype(np.int32) if k in INTS else v) for k, v in zip(p_keys, p)})
    return batch


def loader_worker(seed, sizes, out_q, stop):
    import torch
    torch.set_num_threads(int(E("LOADER_THREADS", 1)))     # sixteen workers each with a thread a core crowd out
    avs, pols, p_keys = make_loaders(seed, sizes)
    while not stop.is_set():
        batch = next_batch(avs, pols, p_keys)
        while not stop.is_set():
            try:
                out_q.put(batch, timeout=5)
                break
            except Exception:
                continue


def to_chips(batch, nd):
    out = {}
    for k in ("ids", "cast", "hm", "ep"):
        a, p = batch["a_" + k], batch["p_" + k]
        ra, rp = len(a) // nd, len(p) // nd
        out["x_" + k] = np.concatenate([a.reshape(nd, ra, *a.shape[1:]), p.reshape(nd, rp, *p.shape[1:])],
                                       axis=1).reshape(nd * (ra + rp), *a.shape[1:])
    for k, v in batch.items():
        if k[2:] not in ("ids", "cast", "hm", "ep"):
            out[k] = v
    return out


def make_loss(cfg, dtype="bfloat16"):
    import jax
    import jax.numpy as jnp
    from moves import IDX_PROMO, N_FROMTO, UNDERPROMOTIONS
    f32 = jnp.float32
    cdt = jnp.bfloat16 if dtype == "bfloat16" else f32
    d, nhead, L, nd = cfg["d"], cfg["nhead"], cfg["layers"], cfg["nd"]
    att, dist, mlh, legal_on = cfg["att"], cfg["dist"], cfg["mlh"], cfg["legal"]
    W = cfg["weights"]
    ftp = [IDX_PROMO[N_FROMTO + i] for i in range(len(IDX_PROMO))]
    PF = np.array([f for f, _, _ in ftp])
    PT = np.array([t for _, t, _ in ftp])
    PP = np.array([UNDERPROMOTIONS.index(p) for _, _, p in ftp])
    sg = jax.lax.stop_gradient

    def mm(x, w):
        return jnp.matmul(x.astype(cdt), w.astype(cdt), preferred_element_type=f32)

    def lin(P, name, x):
        y = mm(x, P[name + ".weight"].T)
        return y + P[name + ".bias"] if name + ".bias" in P else y

    def ln(P, name, x, eps=1e-5):
        x = x.astype(f32)
        mu = x.mean(-1, keepdims=True)
        var = ((x - mu) ** 2).mean(-1, keepdims=True)
        return (x - mu) * jax.lax.rsqrt(var + eps) * P[name + ".weight"] + P[name + ".bias"]

    gelu = lambda x: jax.nn.gelu(x, approximate=False)  # noqa: E731

    def layer(P, i, x):
        k = f"enc.layers.{i}."
        B, S, _ = x.shape
        dh = d // nhead
        h = ln(P, k + "norm1", x)
        qkv = mm(h, P[k + "self_attn.in_proj_weight"].T) + P[k + "self_attn.in_proj_bias"]
        q, kk, v = (t.reshape(B, S, nhead, dh).transpose(0, 2, 1, 3) for t in jnp.split(qkv, 3, axis=-1))
        s = mm(q, kk.transpose(0, 1, 3, 2)) * (dh ** -0.5)
        o = mm(jax.nn.softmax(s, axis=-1), v).transpose(0, 2, 1, 3).reshape(B, S, d)
        x = x + lin(P, k + "self_attn.out_proj", o)
        h = gelu(lin(P, k + "linear1", ln(P, k + "norm2", x)))
        return x + lin(P, k + "linear2", h)

    def trunk(P, ids, cast, hm, ep):
        x = P["piece.weight"][ids] + P["pos.weight"][None]
        mark = jax.nn.one_hot(jnp.clip(ep - 1, 0, 63), 64, dtype=f32) * (ep > 0).astype(f32)[:, None]
        x = x + mark[:, :, None] * P["ep_mark"]
        cls = P["cls"].reshape(1, d) + lin(P, "cast", cast) + P["hm.weight"][hm]
        x = jnp.concatenate([cls[:, None, :], x], axis=1)
        for i in range(L):
            x = layer(P, i, x)
        return x

    def attn_head(P, name, s):
        q, k = lin(P, name + ".q", s), lin(P, name + ".k", s)
        ft = mm(q, k.transpose(0, 2, 1)) * (k.shape[-1] ** -0.5)
        under = ft[:, PF, PT] + lin(P, name + ".promo", k)[:, PT, PP]
        return jnp.concatenate([ft.reshape(ft.shape[0], -1), under], 1)

    def bce(x, y):
        return jnp.maximum(x, 0) - x * y + jnp.log1p(jnp.exp(-jnp.abs(x)))

    def q_loss(qv, mv, q):
        return bce(jnp.take_along_axis(qv, mv[:, None], 1)[:, 0], q).mean()

    def policy_ce(logits, pol, legal):
        if legal is not None:
            logits = jnp.where(legal, logits, -1e9)
        return -(pol * jax.nn.log_softmax(logits, -1)).sum(-1).mean()

    def hl_gauss(t, bins):
        sigma = 0.75 / bins
        edges = jnp.linspace(0.0, 1.0, bins + 1, dtype=f32)
        cdf = jax.scipy.special.erf((edges[None, :] - t.astype(f32)[:, None]) / (sigma * (2.0 ** 0.5)))
        p = cdf[:, 1:] - cdf[:, :-1]
        return p / jnp.maximum(p.sum(-1, keepdims=True), 1e-9)

    def dist_loss(logits, t):
        return -(hl_gauss(t, logits.shape[-1]) * jax.nn.log_softmax(logits, -1)).sum(-1).mean()

    def keep(flag, x):
        return flag * sg(x) + (1.0 - flag) * x

    def loss(P, X, flags):
        z = trunk(P, X["x_ids"], X["x_cast"], X["x_hm"], X["x_ep"])
        ra = X["a_mv"].shape[0] // nd
        z = z.reshape(nd, -1, *z.shape[1:])
        za, zp = z[:, :ra].reshape(-1, *z.shape[2:]), z[:, ra:].reshape(-1, *z.shape[2:])
        ha, hp = ln(P, "ln", za[:, 0]), ln(P, "ln", zp[:, 0])
        legal = X.get("p_legal") if legal_on else None
        parts = {"q": q_loss(lin(P, "qvalue", ha), X["a_mv"], X["a_q"])}
        parts["policy"] = policy_ce(lin(P, "policy", hp), X["p_pol"], legal)
        w = X["p_aux"][:, None]
        n = jnp.maximum(X["p_aux"].sum(), 1.0)
        msew = lambda a, b: ((((a - b) ** 2).mean(-1, keepdims=True)) * w).sum() / n  # noqa: E731
        la = (msew(lin(P, "h_material", hp), X["p_mat"]) + msew(lin(P, "h_king", hp), X["p_king"])
              + msew(lin(P, "h_pawns", hp), X["p_pawns"]) + msew(lin(P, "h_mob", hp), X["p_mob"][:, None])
              + (bce(lin(P, "h_bishop", hp), X["p_bish"]).mean(-1, keepdims=True) * w).sum() / n)
        total = W["q"] * parts["q"] + parts["policy"] + 0.2 * la
        parts["aux"] = la
        if W["v"]:
            parts["value"] = bce(lin(P, "value", hp)[:, 0], X["p_val"]).mean()
            total = total + W["v"] * parts["value"]
        if att:
            sa = ln(P, "ln_sq", keep(flags["att"], za[:, 1:]))
            sp = ln(P, "ln_sq", keep(flags["att"], zp[:, 1:]))
            parts["att_q"] = q_loss(attn_head(P, "att_q", sa), X["a_mv"], X["a_q"])
            parts["att_policy"] = policy_ce(attn_head(P, "att", sp), X["p_pol"], legal)
            total = total + W["att"] * (W["q"] * parts["att_q"] + parts["att_policy"])
        if dist:
            hq = keep(flags["dist"], ha)
            e = P["qdist.mv.weight"][X["a_mv"]]
            qd = lin(P, "qdist.net.2", gelu(lin(P, "qdist.net.0", jnp.concatenate([hq, e], -1))))
            parts["qdist"] = dist_loss(qd, X["a_q"])
            parts["vdist"] = dist_loss(lin(P, "vdist", sg(hp)), X["p_val"])
            total = total + W["qdist"] * parts["qdist"] + W["vdist"] * parts["vdist"]
        if mlh:
            pred = lin(P, "mleft.2", gelu(lin(P, "mleft.0", keep(flags["mlh"], hp))))[:, 0]
            valid = X["p_mlv"]
            err = pred - X["p_mleft"] / 100.0
            a = jnp.abs(err)
            hub = jnp.where(a < 0.1, 0.5 * err * err, 0.1 * (a - 0.05))
            parts["mleft"] = (hub * valid).sum() / jnp.maximum(valid.sum(), 1.0)
            total = total + W["mlh"] * parts["mleft"]
        return total, parts

    return loss


def frozen_names(names, weights):
    return {n for n in names if n.startswith("value.")} if not weights["v"] else set()


def make_step(loss, wd, betas, eps, frozen=()):
    import jax
    import jax.numpy as jnp
    b1, b2 = betas

    def step(state, X, lr, flags):
        (total, parts), g = jax.value_and_grad(loss, has_aux=True)(state["p"], X, flags)
        gn = jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(g)))
        coef = jnp.minimum(1.0, 1.0 / (gn + 1e-6))
        bad = ~jnp.isfinite(gn) | (gn > 50.0)
        P, M, V, S = {}, {}, {}, {}
        for k, p in state["p"].items():
            m, v, s = state["m"][k], state["v"][k], state["s"][k]
            if k in frozen:
                P[k], M[k], V[k], S[k] = p, m, v, s
                continue
            gk = g[k] * coef
            s2 = s + 1.0
            p2 = p * (1.0 - lr * wd[k])
            m2 = m + (gk - m) * (1.0 - b1)
            v2 = v * b2 + (1.0 - b2) * gk * gk
            denom = jnp.sqrt(v2) / jnp.sqrt(1.0 - b2 ** s2) + eps
            p2 = p2 - (lr / (1.0 - b1 ** s2)) * m2 / denom
            P[k], M[k], V[k], S[k] = (jnp.where(bad, a, b) for a, b in ((p, p2), (m, m2), (v, v2), (s, s2)))
        for k in ("policy.weight", "policy.bias"):
            w = P[k]
            P[k] = jnp.where(bad, w, w - w.mean(0, keepdims=True))
        gnorm = jnp.where(bad, state["gnorm"], 0.98 * state["gnorm"] + 0.02 * gn)
        new = {"p": P, "m": M, "v": V, "s": S, "gnorm": gnorm, "skipped": state["skipped"] + bad.astype(jnp.float32)}
        return new, {"loss": total, "gn": gn, "bad": bad, **parts}

    return step


def layout(ck, cfg_env):
    import torch
    from chess_net import ChessNet
    c = cfg_env
    model = ChessNet(d=c["d"], nhead=c["nhead"], layers=c["layers"], dim_ff=c["dim_ff"], qhead=True,
                     dropout=0.0, att=c["att"], dist=c["dist"], mlh=c["mlh"])
    model.load_state_dict(ck["model"], strict=True)
    is_att = lambda n: n.split(".")[0] in ("ln_sq", "att", "att_q")  # noqa: E731
    is_dist = lambda n: n.split(".")[0] in ("qdist", "vdist")  # noqa: E731
    is_mlh = lambda n: n.split(".")[0] == "mleft"  # noqa: E731
    named = [(n, p) for n, p in model.named_parameters() if not (is_att(n) or is_dist(n) or is_mlh(n))]
    groups = [[n for n, p in named if p.ndim > 1], [n for n, p in named if p.ndim <= 1]]
    for on, pred in ((c["att"], is_att), (c["dist"], is_dist), (c["mlh"], is_mlh)):
        if on:
            groups.append([n for n, _ in model.named_parameters() if pred(n)])
    og = ck["optim"]["param_groups"]
    if [len(g) for g in groups] != [len(g["params"]) for g in og]:
        raise SystemExit(f"the checkpoint's optimizer groups {[len(g['params']) for g in og]} are not ChessNet's "
                         f"{[len(g) for g in groups]}")
    sd = {n: p.detach() for n, p in model.named_parameters()}
    st = ck["optim"]["state"]
    P, M, V, S, WD, had = {}, {}, {}, {}, {}, set()
    for g, names in zip(og, groups):
        for i, n in zip(g["params"], names):
            s = st.get(i, {})
            if s:
                had.add(n)
            P[n] = sd[n].float().numpy().copy()
            M[n] = (s["exp_avg"].float().numpy().copy() if "exp_avg" in s else np.zeros_like(P[n]))
            V[n] = (s["exp_avg_sq"].float().numpy().copy() if "exp_avg_sq" in s else np.zeros_like(P[n]))
            if M[n].shape != P[n].shape:
                raise SystemExit(f"{n}: moment {M[n].shape} against parameter {P[n].shape}")
            S[n] = np.float32(float(s["step"]) if "step" in s else 0.0)
            WD[n] = float(g["weight_decay"])
    return P, M, V, S, WD, groups, had


def to_checkpoint(ck, groups, P, M, V, S, lr, keep_state):
    import torch
    model = {}
    for k, v in ck["model"].items():
        model[k] = torch.from_numpy(np.asarray(P[k], np.float32).copy()) if k in P else v
    state, og = {}, ck["optim"]["param_groups"]
    for g, names in zip(og, groups):
        for i, n in zip(g["params"], names):
            if n not in keep_state:
                continue
            state[i] = {"step": torch.tensor(float(S[n]), dtype=torch.float32),
                        "exp_avg": torch.from_numpy(np.asarray(M[n], np.float32).copy()),
                        "exp_avg_sq": torch.from_numpy(np.asarray(V[n], np.float32).copy())}
    groups_out = [dict(g, lr=lr) for g in og]
    return model, {"state": state, "param_groups": groups_out}


def cpus():
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 8)
    try:
        quota, period = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return n


def get_batch(q, workers):
    import queue as _q
    while True:
        try:
            return q.get(timeout=30)
        except _q.Empty:
            dead = [w for w in workers if not w.is_alive()]
            if len(dead) == len(workers):
                raise RuntimeError(f"every loader process has died (exit codes {[w.exitcode for w in dead]})")


def run():
    import multiprocessing as mp
    import torch
    import train_av as T
    t_start = time.time()
    budget = float(E("XLA_SECONDS", 3600))
    dtype = E("XLA_DTYPE", "bfloat16")
    if T.DROPOUT:
        raise SystemExit("train_jax has no dropout (train_av's DROPOUT is set)")

    def say(msg):
        print(time.strftime("%H:%M:%S ") + msg, flush=True)

    # the loaders first, spawned (fresh interpreters with no TPU runtime), while the checkpoint loads
    import jax
    devs = jax.devices()
    nd = len(devs)
    batch_x = int(E("XLA_BATCH_X", 1))
    av_tot, pol_tot = T.AV_BSZ * batch_x * nd, T.POL_BSZ * batch_x * nd
    sizes = slices(av_tot, pol_tot)
    if sizes[0] % 1 or av_tot % nd or pol_tot % nd:
        raise SystemExit(f"a step's {av_tot} + {pol_tot} rows do not split over {nd} chips")
    data_seed = int(E("DATA_SEED") or int.from_bytes(os.urandom(4), "little"))
    # one worker makes about 2,800 samples a second. eight were enough on average but
    # not through their pool refills, so sixteen and a queue of four batches a worker
    nw = int(E("LOADERS") or max(2, min(16, cpus() // 3)))
    ctx = mp.get_context("spawn")
    q = ctx.Queue(maxsize=max(8, 4 * nw))
    stop = ctx.Event()
    workers = [ctx.Process(target=loader_worker, args=(data_seed + 1000 * w, sizes, q, stop), daemon=True)
               for w in range(nw)]
    for w in workers:
        w.start()

    if E("XLA_CACHE_DIR"):                      # a restart in the session loads its compiled step
        jax.config.update("jax_compilation_cache_dir", os.path.join(E("XLA_CACHE_DIR"), "jax"))
    # check the chips answer with a sum over all of them, then write xla_started for kaggle_train.py
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as PS
    mesh = Mesh(np.array(devs), ("d",))
    rep, dat = NamedSharding(mesh, PS()), NamedSharding(mesh, PS("d"))
    t_init = time.time()
    got = float(jax.jit(lambda x: x.sum(), out_shardings=rep)(jax.device_put(np.ones(nd, np.float32), dat)))
    if round(got) != nd:
        raise SystemExit(f"the sum over {nd} chips came to {got}")
    with open(os.path.join(T.CKPT_DIR, "xla_started"), "w") as fh:
        json.dump({"mode": "jax", "world": nd, "devices": nd, "seconds": round(time.time() - t_init, 1),
                   "jax": jax.__version__, "kind": devs[0].device_kind}, fh)
    say(f"jax {jax.__version__}: {nd} {devs[0].device_kind} chip(s) answer; a step is {nd} x {batch_x} GPU batches: "
        f"{av_tot} action values (rest {sizes[0]}, route 1 {sizes[1]}, Lichess {sizes[2]}, deep {sizes[3]}) + "
        f"{pol_tot} positions (moves left {sizes[5]}); {nw} loader processes; {dtype} products")

    ck = torch.load(T.LAST, map_location="cpu", weights_only=False)
    cfg = {"d": T.D, "nhead": T.NHEAD, "layers": T.LAYERS, "dim_ff": int(T.FF_MULT * T.D), "att": bool(T.ATT),
           "dist": int(T.DIST), "mlh": bool(T.MLH), "legal": bool(T.MASK_LEGAL), "nd": nd,
           "weights": {"q": T.W_Q, "v": T.W_V, "att": T.W_ATT, "qdist": T.W_QDIST, "vdist": T.W_VDIST,
                       "mlh": T.W_MLH}}
    P, M, V, S, WD, groups, had = layout(ck, cfg)
    frozen = frozen_names(P, cfg["weights"])
    keep_state = had | (set(P) - frozen)
    for k in ("policy.weight", "policy.bias"):          # train_av recentres at resume too
        P[k] = P[k] - P[k].mean(0, keepdims=True)
    og = ck["optim"]["param_groups"]
    betas, eps = (float(og[0]["betas"][0]), float(T.BETA2)), float(og[0].get("eps", 1e-8))
    it = int(ck["iter"]) + 1
    hist, best, trained = ck.get("hist", []), ck.get("best", 1e9), float(ck.get("trained_hours", 0.0))
    att_since, dist_since, mlh_since = ck.get("att_since"), ck.get("dist_since"), ck.get("mlh_since")
    yard = ck.get("yardstick", T.YARDSTICK)
    lr_scale = float(E("XLA_LR_SCALE") or math.sqrt(nd * batch_x))
    rig_sph = float(E("RIG_POS_PER_HOUR", 972000))
    step_it = nd * batch_x
    per = T.AV_BSZ + T.POL_BSZ
    state = jax.device_put({"p": P, "m": M, "v": V, "s": S, "gnorm": np.float32(1.0), "skipped": np.float32(0.0)},
                           rep)
    P = M = V = S = None
    loss = make_loss(cfg, dtype)
    jstep = jax.jit(make_step(loss, WD, betas, eps, frozen), donate_argnums=(0,),
                    in_shardings=(rep, dat, rep, rep), out_shardings=(rep, rep))
    say(f"RESUMED the main run at iter {it:,} ({trained:.1f}h); rate x{lr_scale:.3g} "
        f"({T.lr_at(it, trained) * lr_scale:.3g}); {budget / 3600:.2f}h budget; {sum(map(len, groups))} parameters "
        f"in {len(groups)} groups; left alone as in train_av: {sorted(frozen) or 'none'}")

    samples = 0
    cooled_path = os.path.join(T.CKPT_DIR, "ckpt_cooled_last.pt")
    cool_s = float(E("XLA_COOL_MIN", 0)) * 60

    def save(final=False, path=None, extra=None):
        path = path or T.LAST
        h = jax.device_get(state)
        model_sd, osd = to_checkpoint(ck, groups, h["p"], h["m"], h["v"], h["s"], T.lr_at(it, trained) * lr_scale,
                                      keep_state)
        obj = {"model": model_sd, "optim": osd, "iter": it - 1, "hist": hist, "best": best,
               "trained_hours": trained + samples / rig_sph, "att_since": att_since, "dist_since": dist_since,
               "mlh_since": mlh_since, "yardstick": yard, "data_seed": data_seed, "scaler": None,
               "xla": {"sessions": 1, "samples": samples, "world": nd, "lr_scale": lr_scale, "mode": "jax",
                       "devices": nd, "final": final, **(extra or {})}}
        torch.save(obj, path + ".part")
        os.replace(path + ".part", path)

    # a point on the curve every XLA_VAL_MIN minutes, the weights
    # alone. a gpu machine runs val_point.py on each later
    val_dir = os.path.join(T.CKPT_DIR, "val_pts")

    def snapshot():
        p = jax.device_get(state["p"])
        model_sd = {k: torch.from_numpy(np.asarray(p[k], np.float32).copy()) if k in p else v
                    for k, v in ck["model"].items()}
        os.makedirs(val_dir, exist_ok=True)
        path = os.path.join(val_dir, f"ckpt_it{it - 1}.pt")
        torch.save({"model": model_sd, "iter": it - 1, "trained_hours": trained + samples / rig_sph}, path + ".part")
        os.replace(path + ".part", path)

    def put(b):
        return jax.device_put(to_chips(b, nd), dat)

    # a thread takes each batch off the queue and copies it to the chips while
    # the current step runs, so the step loop only picks up a batch thats there
    import queue as _queue
    import threading
    ready = _queue.Queue(maxsize=int(E("PREFETCH", 3)))
    feed_err = []

    def feed():
        try:
            while True:
                ready.put(put(get_batch(q, workers)))
        except BaseException as ex:  # noqa: BLE001
            feed_err.append(ex)
            ready.put(None)

    threading.Thread(target=feed, daemon=True).start()

    def next_ready():
        b = ready.get()
        if b is None:
            raise feed_err[0]
        return b

    def depth():
        try:
            return f"queue {q.qsize()}/{q._maxsize}, ready {ready.qsize()}"
        except (NotImplementedError, AttributeError):
            return f"ready {ready.qsize()}"

    phase, k, el, last_save_el, saved_k = "main", 0, 0.0, 0.0, -1
    k_r0 = el_r0 = None
    log_every = int(E("XLA_LOG_EVERY", 200))
    save_every = float(E("XLA_SAVE_MIN", 30)) * 60
    val_every, last_val_el = float(E("XLA_VAL_MIN", 30)) * 60, 0.0
    proof_at = int(E("XLA_PROOF_STEP", 40))
    min_sps, paced, slow = float(E("XLA_MIN_SPS", 500)), False, None
    max_steps = int(E("XLA_MAX_STEPS", 0))
    t0 = last_log = time.time()
    last_beat, wait_s, host_s = 0.0, 0.0, 0.0
    tot = {"wait": 0.0, "host": 0.0, "steps": 0}
    nxt = next_ready()
    m = None
    while True:
        if max_steps and k >= max_steps:
            break
        if phase == "cool" and it >= T.COOL_FROM + T.COOL_STEPS:
            break
        ta = time.time()
        lr = np.float32(T.lr_at(it, trained) * lr_scale)
        flags = {"att": np.float32((it - att_since) < T.ATT_DETACH) if T.ATT else np.float32(0),
                 "dist": np.float32((it - dist_since) < T.DIST_DETACH) if T.DIST else np.float32(0),
                 "mlh": np.float32((it - mlh_since) < T.MLH_DETACH) if T.MLH else np.float32(0)}
        X = nxt
        state, m = jstep(state, X, lr, flags)       # dispatched, the chips run it while the next batch comes in
        tb = time.time()
        nxt = next_ready()
        tc = time.time()
        host_s, wait_s = host_s + (tb - ta), wait_s + (tc - tb)
        it += step_it
        samples += step_it * per
        k += 1
        if k > 20:
            tot["host"] += tb - ta
            tot["wait"] += tc - tb
            tot["steps"] += 1
        if k == 1:
            jax.block_until_ready(m["loss"])
            say(f"  first step done {time.time() - t0:.0f}s after the start (the compile)")
        if k <= 3 or time.time() - last_beat > 30:
            with open(os.path.join(T.CKPT_DIR, "xla_heartbeat"), "w") as fh:
                fh.write(f"{it} {k} {time.time():.0f}\n")
            last_beat = time.time()
        if k % log_every == 0:
            mh = jax.device_get(m)
            gnorm, skipped = float(jax.device_get(state["gnorm"])), int(jax.device_get(state["skipped"]))
            now = time.time()
            say(f"  it {it:,}  loss {float(mh['loss']):.4f}  q {float(mh['q']):.4f}  policy {float(mh['policy']):.4f}  "
                f"grad {gnorm:.2f}  lr {float(lr):.3g}  {log_every * step_it * per / (now - last_log):,.0f} samples/s  "
                f"{samples / rig_sph:.1f} GPU-trainer hours this session  (a step: {1000 * host_s / log_every:.0f} ms to "
                f"dispatch, {1000 * wait_s / log_every:.0f} ms waiting for data; {depth()}"
                + (f"; {skipped} skipped" if skipped else "") + ")")
            last_log, host_s, wait_s = now, 0.0, 0.0
        if k % 25 == 0:
            el = time.time() - t_start
            if el_r0 is None and k >= 20:
                k_r0, el_r0 = k, el
            if el >= budget:
                break
            if phase == "main" and cool_s and el >= budget - cool_s:
                save(final=True)
                saved_k = k
                say(f"  main run saved at it {it - 1:,} ({samples / rig_sph:.1f} GPU-trainer hours this session)")
                pace = (k - k_r0) / max(el - el_r0, 1.0) if el_r0 is not None and k > k_r0 else k / max(el, 1.0)
                steps = int(pace * max(60.0, budget - el - 300))
                T.COOL_FROM, T.COOL_STEPS = it, max(step_it, steps * step_it)
                phase = "cool"
                say(f"  cooling a copy: the rate falls to {T.COOL_FLOOR:g} of itself over iterations {T.COOL_FROM:,} to "
                    f"{T.COOL_FROM + T.COOL_STEPS:,} ({steps:,} steps at {pace:.2f} a second)")
            elif phase == "main" and el - last_save_el >= save_every:
                save()
                saved_k, last_save_el = k, el
                say(f"  saved at it {it - 1:,}")
            if phase == "main" and val_every and el - last_val_el >= val_every:
                snapshot()
                last_val_el = el
                say(f"  weights for the curve saved at it {it - 1:,}")
            if not paced and el_r0 is not None and phase == "main" and min_sps and el - el_r0 > 1800:
                paced = True
                sps = (k - k_r0) * step_it * per / (el - el_r0)
                say(f"  pace past the compile: {sps:,.0f} samples/s")
                if sps < min_sps:
                    slow = round(sps)
                    say(f"  SLOWER THAN THE GPU TRAINER ({slow:,} < {min_sps:,.0f} samples/s): saving and stopping")
                    break
        if k == proof_at and phase == "main" and saved_k != k:
            save()
            saved_k, last_save_el = k, el
            say(f"  first save done at step {k} (it {it - 1:,})")
    if m is not None:
        jax.block_until_ready(m["loss"])
    skipped = int(jax.device_get(state["skipped"]))
    if phase == "cool":
        save(final=True, path=cooled_path, extra={"cool_from": T.COOL_FROM, "cool_steps": T.COOL_STEPS,
                                                  "cool_floor": T.COOL_FLOOR})
        say(f"  cooled copy saved at it {it - 1:,} ({os.path.basename(cooled_path)})")
    else:
        save(final=True)
    took = time.time() - t0
    say(f"DONE: {samples:,} samples ({k:,} steps, {skipped} skipped) in {took / 3600:.2f}h, "
        f"{samples / max(took, 1):,.0f} samples/s, {samples / rig_sph:.1f} GPU-trainer hours; ends at it {it - 1:,}")
    with open(os.path.join(T.CKPT_DIR, "xla_summary.json"), "w") as fh:
        json.dump({"samples": samples, "steps": k, "skipped": skipped, "seconds": round(took),
                   "samples_per_s": round(samples / max(took, 1)), "rig_hours": round(samples / rig_sph, 2),
                   "iter_end": it - 1, "mode": "jax", "world": nd, "devices": nd, "lr_scale": lr_scale,
                   "batch_x": batch_x, "loaders": nw, "stopped_slow": slow,
                   "ms_per_step": {n: round(1000 * tot[n] / max(tot["steps"], 1), 1) for n in ("host", "wait")},
                   "cooled": phase == "cool", "cool_from": T.COOL_FROM if phase == "cool" else None,
                   "cool_steps": T.COOL_STEPS if phase == "cool" else None}, fh, indent=1)
    stop.set()
    for w in workers:
        w.terminate()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    run()
