import math

import torch

# the quintic from the Muon paper, pushes every singular value
# of a matrix with spectral norm <= 1 into about 0.7 to 1.2
NS_COEF = (3.4445, -4.7750, 2.0315)


@torch.no_grad()
def orthogonalise(G, steps=5):
    X = G.bfloat16()
    tall = X.size(-2) > X.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    a, b, c = NS_COEF
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.mT if tall else X


def is_trunk_matrix(name):
    return name.startswith("enc.layers.") and name.endswith(
        ("self_attn.in_proj_weight", "self_attn.out_proj.weight", "linear1.weight", "linear2.weight"))


class Muon:
    def __init__(self, opt, named, momentum=0.95, scale=0.2, steps=5):
        self.opt, self.momentum, self.scale, self.steps = opt, momentum, scale, steps
        self.params = [p for _, p in named]
        self.group = {id(p): g for g in opt.param_groups for p in g["params"]}
        missing = [n for n, p in named if id(p) not in self.group]
        if missing:
            raise ValueError(f"Muon weights must sit in an AdamW group: {missing[:3]}")
        # the attention's in_proj stacks three square matrices (q, k, v), each orthogonalised on its own
        self.blocks = {id(p): (3 if n.endswith("in_proj_weight") else 1) for n, p in named}

    def _state(self, p):
        st = self.opt.state[p]
        if "exp_avg" not in st:                        # a fresh run uses AdamWs own layout, so its saves match
            g = self.group[id(p)]
            on_dev = g.get("fused") or g.get("capturable")
            st["step"] = torch.zeros((), dtype=torch.float32, device=p.device if on_dev else "cpu")
            st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
            st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
        return st

    @torch.no_grad()
    def step(self):
        live = [p for p in self.params if p.grad is not None]
        if not live:
            return
        mu = self.momentum
        grads = [p.grad.float() for p in live]
        sts = [self._state(p) for p in live]
        m = [s["exp_avg"] for s in sts]
        v = [s["exp_avg_sq"] for s in sts]
        torch._foreach_lerp_(m, grads, 1.0 - mu)
        # AdamW's second moment, kept current so a switch back to AdamW finds it ready
        b2 = self.group[id(live[0])]["betas"][1]
        torch._foreach_mul_(v, b2)
        torch._foreach_addcmul_(v, grads, grads, value=1.0 - b2)
        for s in sts:
            s["step"] += 1
        # nesterov, the gradient pulled towards the momentum
        u = torch._foreach_lerp(grads, m, mu)
        # blocks of one shape go through Newton-Schulz together, one batched matmul chain a shape
        by_shape = {}
        for i, (p, x) in enumerate(zip(live, u)):
            k = self.blocks[id(p)]
            blk = x.view(k, x.shape[0] // k, x.shape[1])
            by_shape.setdefault(tuple(blk.shape[1:]), []).append((i, blk))
        out = [None] * len(live)
        for shape, items in by_shape.items():
            o = orthogonalise(torch.cat([b for _, b in items], 0), self.steps)
            o = o * (self.scale * math.sqrt(max(shape)))
            j = 0
            for i, b in items:
                out[i] = o[j:j + b.shape[0]].reshape(live[i].shape)
                j += b.shape[0]
        for p, o in zip(live, out):
            g = self.group[id(p)]
            if g.get("weight_decay"):
                p.mul_(1.0 - g["lr"] * g["weight_decay"])
            p.add_(o.to(p.dtype), alpha=-g["lr"])
            p.grad = None                              # AdamW skips a weight with no gradient
