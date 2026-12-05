import os
import contextlib
import torch
import torch.nn as nn

E = os.environ.get
PRECISION = E("PRECISION", "bf16").lower()
FP8_MIN_DIM = 16


def fp8_eligible(mod, name=""):
    return (isinstance(mod, nn.Linear)
            and mod.in_features % FP8_MIN_DIM == 0
            and mod.out_features % FP8_MIN_DIM == 0)


def fp8_available():
    if not torch.cuda.is_available():
        return False, "no cuda"
    major = torch.cuda.get_device_capability(0)[0]
    if major < 9:
        return False, f"compute capability {major}.x, FP8 needs 9.0 or newer"
    try:
        from torchao.float8 import convert_to_float8_training  # noqa: F401
    except Exception as e:
        return False, f"torchao unusable: {type(e).__name__}"
    return True, "ok"


def apply_precision(model, precision=None, verbose=True):
    p = (precision or PRECISION).lower()
    if p == "fp16acc":
        if not hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
            if verbose:
                print(f"fp16acc requested but this torch ({torch.__version__}) has no fp16 accumulation "
                      f"(it needs 2.7 or newer); using bf16", flush=True)
            p = "bf16"
        else:
            # process-wide, every fp16 matmul from here on accumulates in fp16, which is where the speed is
            torch.backends.cuda.matmul.allow_fp16_accumulation = True
    if p == "fp8":
        ok, why = fp8_available()
        if not ok:
            if verbose:
                print(f"FP8 requested but unavailable ({why}); using bf16", flush=True)
            p = "bf16"
        else:
            from torchao.float8 import convert_to_float8_training
            n_before = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
            convert_to_float8_training(model, module_filter_fn=fp8_eligible)
            n_fp8 = sum(1 for m in model.modules()
                        if type(m).__name__.lower().startswith("float8"))
            if verbose:
                print(f"FP8: {n_fp8} of {n_before} linear layers converted, "
                      f"the rest stay bf16 for shape reasons", flush=True)
    if verbose and p != "fp8":
        print(f"precision: {p}", flush=True)
    return model, p


def autocast_ctx(mode=None):
    p = (mode or PRECISION).lower()
    if p == "fp32":
        return contextlib.nullcontext()
    if p == "fp16acc":
        return torch.autocast("cuda", dtype=torch.float16)
    return torch.autocast("cuda", dtype=torch.bfloat16)


def check_numerics(build, steps=120, seed=0, device="cuda"):
    import torch.nn.functional as F
    out = {}
    for mode in ("fp32", PRECISION):
        torch.manual_seed(seed)
        m = build().to(device)
        m, used = apply_precision(m, mode, verbose=False)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)
        g = torch.Generator(device="cpu").manual_seed(seed)
        losses = []
        for i in range(steps):
            ids = torch.randint(0, 13, (64, 64), generator=g).to(device)
            cast = torch.rand(64, 4, generator=g).to(device)
            tgt = torch.rand(64, m.policy.out_features, generator=g).to(device)
            tgt = tgt / tgt.sum(-1, keepdim=True)
            with autocast_ctx(used):
                o = m(ids, cast)
                l = -(tgt * F.log_softmax(o["policy"].float(), -1)).sum(-1).mean()
            opt.zero_grad(); l.backward(); opt.step()
            losses.append(float(l))
        out[mode] = losses
        del m, opt
        torch.cuda.empty_cache()
    return out


if __name__ == "__main__":
    import sys, time, gc
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from chess_net import ChessNet
    import torch.nn.functional as F

    ok, why = fp8_available()
    print(f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
    print(f"FP8 available: {ok} ({why})\n")

    D, L = int(E("D", 1024)), int(E("LAYERS", 16))
    build = lambda: ChessNet(d=D, nhead=16, layers=L, dim_ff=2 * D)

    print(f"speed, d{D} x {L} layers, batch 128, minimum of five bursts")
    print(f"{'mode':8s} {'ms/step':>9s} {'pos/s':>8s} {'GB':>6s}")
    res = {}
    for mode in ("fp32", "bf16", "fp8"):
        try:
            torch.cuda.empty_cache(); gc.collect(); torch.cuda.reset_peak_memory_stats()
            m, used = apply_precision(build().to("cuda"), mode, verbose=False)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            ids = torch.randint(0, 13, (128, 64), device="cuda")
            cast = torch.rand(128, 4, device="cuda")
            tgt = torch.rand(128, m.policy.out_features, device="cuda"); tgt = tgt / tgt.sum(-1, keepdim=True)

            def step():
                with autocast_ctx(used):
                    o = m(ids, cast)
                    l = -(tgt * F.log_softmax(o["policy"].float(), -1)).sum(-1).mean()
                opt.zero_grad(); l.backward(); opt.step()

            for _ in range(6):
                step()
            best = 1e9
            for _ in range(5):
                torch.cuda.synchronize(); t0 = time.time()
                for _ in range(6):
                    step()
                torch.cuda.synchronize(); best = min(best, (time.time() - t0) / 6)
            res[mode] = 128 / best
            print(f"{mode:8s} {best*1000:9.1f} {128/best:8.0f} "
                  f"{torch.cuda.max_memory_allocated()/1e9:6.1f}")
            del m, opt; torch.cuda.empty_cache(); gc.collect()
        except Exception as e:
            print(f"{mode:8s} failed: {str(e)[:70]}")
    if "fp32" in res:
        for k in ("bf16", "fp8"):
            if k in res:
                print(f"  {k} is {res[k]/res['fp32']:.2f}x fp32")
