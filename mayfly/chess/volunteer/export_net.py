import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from onnx_net import write_tag  # noqa: E402
from selfplay_remote import W_FIX, _torch_net, load_weights  # noqa: E402

NAMES = ["ids", "cast", "hm", "ep", "I", "Ip", "M"]


class Served(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, ids, cast, hm, ep, I, Ip, M):
        pol, qv = self.net(ids, cast, hm, ep)
        pg = torch.gather(pol.float(), 1, Ip)
        qg = torch.gather(torch.sigmoid(qv.float()), 1, I)
        w = torch.softmax(pg.masked_fill(~M, float("-inf")), -1)
        val = (w * qg).sum(1) * 2.0 - 1.0
        return pg, qg * 2.0 - 1.0, val


def example(b, half, dev):
    rng = np.random.default_rng(0)
    ids = torch.from_numpy(rng.integers(0, 13, (b, 64)))
    cast = torch.zeros(b, 4, dtype=torch.float16 if half else torch.float32)
    z = torch.zeros(b, dtype=torch.long)
    I = torch.from_numpy(rng.integers(0, 4000, (b, W_FIX)))
    Ip = torch.from_numpy(rng.integers(0, 1800, (b, W_FIX)))
    M = torch.ones(b, W_FIX, dtype=torch.bool)
    return tuple(a.to(dev) for a in (ids, cast, z, z.clone(), I, Ip, M))


def store_half(path):
    # weights kept in fp16 on disk and cast back once when the session opens, so half the file and fp32 maths
    import onnx
    from onnx import helper, numpy_helper
    m = onnx.load(path)
    g = m.graph
    casts, keep = [], []
    for w in g.initializer:
        a = numpy_helper.to_array(w)
        if a.dtype == np.float32 and a.size >= 4096:
            keep.append(numpy_helper.from_array(a.astype(np.float16), w.name + "_h"))
            casts.append(helper.make_node("Cast", [w.name + "_h"], [w.name], to=onnx.TensorProto.FLOAT))
        else:
            keep.append(w)
    del g.initializer[:]
    g.initializer.extend(keep)
    nodes = casts + list(g.node)
    del g.node[:]
    g.node.extend(nodes)
    onnx.save(m, path)


def fingerprint(ckpt):
    # the one mcts_cpp checks, taken from the full network the way export_cudanet takes it
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "cudanet"))
    from export_cudanet import build_model, load_state
    from mcts_cpp import fingerprint as of
    return of(build_model(*load_state(ckpt)))


def main():
    # no default. fp16 is the volunteer app's network, fp16w the engine's, fp32 a reference
    if len(sys.argv) != 4 or sys.argv[3] not in ("fp16", "fp32", "fp16w"):
        raise SystemExit("export_net.py CKPT OUT fp16|fp32|fp16w")
    ckpt, out, kind = sys.argv[1:4]
    half = kind == "fp16"
    cfg, params = load_weights(ckpt=ckpt)
    if kind == "fp16w":
        # the engine's file. written op by op rather than traced, the same maths in a quarter of the nodes
        import onnx
        from volunteer.net_graph import build
        onnx.save(build(cfg, params, W_FIX), out)
        store_half(out)
    else:
        # a half-precision trace runs on the card when there is one, the cpu can do it too
        dev = torch.device("cuda" if half and torch.cuda.is_available() else "cpu")
        model = Served(_torch_net(cfg, params)).eval().to(dev)
        if half:
            model.net.half()
        # the fused encoder layer has no ONNX form, same maths unfused
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad():
            torch.onnx.export(model, example(8, half, dev), out, input_names=NAMES, output_names=["pg", "q", "val"],
                              dynamic_axes={n: {0: "batch"} for n in NAMES + ["pg", "q", "val"]},
                              opset_version=17, dynamo=False)
    fp = fingerprint(ckpt)
    write_tag(out, "fingerprint", fp)
    write_tag(out, "kind", kind)
    print(f"{out}: {os.path.getsize(out) / 1e6:.0f} MB, {kind}, {int(cfg['layers'])} layers of {int(cfg['d'])}, "
          f"fingerprint {fp}")


if __name__ == "__main__":
    main()
