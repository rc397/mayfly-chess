import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

TOKENS = 65


class Graph:
    def __init__(self, half):
        self.nodes, self.consts, self.count = [], [], 0
        self.ft = np.float16 if half else np.float32

    def name(self, stem):
        self.count += 1
        return f"{stem}_{self.count}"

    def const(self, a, stem="c"):
        n = self.name(stem)
        self.consts.append(numpy_helper.from_array(np.ascontiguousarray(a), n))
        return n

    def w(self, a, stem="w"):
        return self.const(np.asarray(a, np.float32).astype(self.ft), stem)

    def dims(self, *v):
        return self.const(np.array(v, np.int64), "dims")

    def op(self, kind, ins, out=None, **attrs):
        out = out or self.name(kind.lower())
        self.nodes.append(helper.make_node(kind, ins, [out], **attrs))
        return out

    def linear(self, x, w, b, stem):
        return self.op("Add", [self.op("MatMul", [x, self.w(w, stem + "_w")]), self.w(b, stem + "_b")])

    def norm(self, x, g, b):
        return self.op("LayerNormalization", [x, self.w(g, "g"), self.w(b, "b")], axis=-1, epsilon=1e-5)

    def first(self, x):
        return self.op("Slice", [x, self.dims(0), self.dims(1), self.dims(1)])

    def heads(self, x, rows, nhead, wide, perm):
        return self.op("Transpose", [self.op("Reshape", [x, self.dims(-1, rows, nhead, wide)])], perm=perm)

    def layer(self, x, q, nhead, last):
        # only the first token is read after the last layer, so there the query and what follows run on that row
        d = q["out_w"].shape[0]
        rows = 1 if last else TOKENS
        h = self.norm(x, q["n1_g"], q["n1_b"])
        hq = self.first(h) if last else h
        if last:
            x = self.first(x)
        # the attention scale is a power of two here, so it goes into the query's weights without rounding
        hd = d // nhead
        s = 1.0 / np.sqrt(hd)
        qq = self.linear(hq, q["in_w"][:, :d] * s, q["in_b"][:d] * s, "q")
        kk = self.linear(h, q["in_w"][:, d:2 * d], q["in_b"][d:2 * d], "k")
        vv = self.linear(h, q["in_w"][:, 2 * d:], q["in_b"][2 * d:], "v")
        att = self.op("Softmax", [self.op("MatMul", [self.heads(qq, rows, nhead, hd, [0, 2, 1, 3]),
                                                     self.heads(kk, TOKENS, nhead, hd, [0, 2, 3, 1])])], axis=-1)
        o = self.op("Transpose", [self.op("MatMul", [att, self.heads(vv, TOKENS, nhead, hd, [0, 2, 1, 3])])],
                    perm=[0, 2, 1, 3])
        x = self.op("Add", [x, self.linear(self.op("Reshape", [o, self.dims(-1, rows, d)]), q["out_w"], q["out_b"],
                                           "o")])
        f = self.linear(self.norm(x, q["n2_g"], q["n2_b"]), q["l1_w"], q["l1_b"], "f1")
        erf = self.op("Erf", [self.op("Div", [f, self.w(np.sqrt(2.0))])])
        f = self.op("Mul", [self.op("Mul", [f, self.op("Add", [erf, self.w(1.0)])]), self.w(0.5)])
        return self.op("Add", [x, self.linear(f, q["l2_w"], q["l2_b"], "f2")])


def build(cfg, p, width, half=False):
    # the network of selfplay_remote._torch_net and export_net.Served, written out op by op. a trace of the
    # same maths carries some two thousand shape and copy nodes, which directml runs slower
    g = Graph(half)
    d, nhead = int(cfg["d"]), int(cfg["nhead"])
    if 1.0 / np.sqrt(d // nhead) != 2.0 ** round(np.log2(1.0 / np.sqrt(d // nhead))):
        raise SystemExit(f"{d // nhead} wide heads, the scale is not a power of two")
    tok = g.op("Add", [g.op("Gather", [g.w(p["piece"]), "ids"], axis=0), g.w(p["pos"])])
    # row 0 is no en passant square, row k marks square k - 1
    marks = np.concatenate([np.zeros((1, 64), np.float32), np.eye(64, dtype=np.float32)])
    ep = g.op("Unsqueeze", [g.op("Gather", [g.w(marks), "ep"], axis=0), g.dims(2)])
    tok = g.op("Add", [tok, g.op("Mul", [ep, g.w(np.asarray(p["ep_mark"]).reshape(d))])])
    cls = g.op("Gemm", ["cast", g.w(p["cast_w"]), g.w(np.asarray(p["cls"]).reshape(d) + p["cast_b"])])
    cls = g.op("Add", [cls, g.op("Gather", [g.w(p["hm"]), "hm"], axis=0)])
    x = g.op("Concat", [g.op("Unsqueeze", [cls, g.dims(1)]), tok], axis=1)
    for i, q in enumerate(p["layers"]):
        x = g.layer(x, q, nhead, i == len(p["layers"]) - 1)
    h = g.norm(g.op("Reshape", [x, g.dims(-1, d)]), p["ln_g"], p["ln_b"])
    pol = g.op("Gemm", [h, g.w(p["pol_w"]), g.w(p["pol_b"])])
    qv = g.op("Gemm", [h, g.w(p["q_w"]), g.w(p["q_b"])])
    if half:
        pol, qv = (g.op("Cast", [a], to=TensorProto.FLOAT) for a in (pol, qv))
    one, two = g.const(np.float32(1.0)), g.const(np.float32(2.0))
    g.op("GatherElements", [pol, "Ip"], "pg", axis=1)
    qg = g.op("GatherElements", [g.op("Sigmoid", [qv]), "I"], axis=1)
    share = g.op("Softmax", [g.op("Where", ["M", "pg", g.const(np.float32(-np.inf))])], axis=-1)
    g.op("Sub", [g.op("Mul", [qg, two]), one], "q")
    val = g.op("ReduceSum", [g.op("Mul", [share, qg]), g.dims(1)], keepdims=0)
    g.op("Sub", [g.op("Mul", [val, two]), one], "val")
    ft = TensorProto.FLOAT16 if half else TensorProto.FLOAT
    info = helper.make_tensor_value_info
    ins = [info("ids", TensorProto.INT64, ["batch", 64]), info("cast", ft, ["batch", 4]),
           info("hm", TensorProto.INT64, ["batch"]), info("ep", TensorProto.INT64, ["batch"]),
           info("I", TensorProto.INT64, ["batch", width]), info("Ip", TensorProto.INT64, ["batch", width]),
           info("M", TensorProto.BOOL, ["batch", width])]
    outs = [info("pg", TensorProto.FLOAT, ["batch", width]), info("q", TensorProto.FLOAT, ["batch", width]),
            info("val", TensorProto.FLOAT, ["batch"])]
    graph = helper.make_graph(g.nodes, "mayfly", ins, outs, g.consts)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)


def save(cfg, p, width, out, half=False):
    onnx.save(build(cfg, p, width, half), out)
