import io
import os
import sys
import time

import numpy as np

E = os.environ.get


def _varint(n):
    out = bytearray()
    while n >= 0x80:
        out.append(n & 0x7F | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _read_varint(fh):
    n = shift = 0
    while True:
        b = fh.read(1)
        if not b:
            raise EOFError("the file ends inside a number")
        n |= (b[0] & 0x7F) << shift
        if b[0] < 0x80:
            return n
        shift += 7


def _field(num, data):
    return _varint(num << 3 | 2) + _varint(len(data)) + data


def write_tag(path, key, value):
    # metadata_props is field 14 of the onnx ModelProto. appended at the end it is still the same message
    entry = _field(1, key.encode("utf-8")) + _field(2, value.encode("utf-8"))
    with open(path, "ab") as fh:
        fh.write(_field(14, entry))


def read_tags(path):
    # only the top level is walked and the graph is seeked past, so a big file costs a few reads
    tags = {}
    with open(path, "rb") as fh:
        end = os.fstat(fh.fileno()).st_size
        while fh.tell() < end:
            key = _read_varint(fh)
            num, kind = key >> 3, key & 7
            if kind == 0:
                _read_varint(fh)
            elif kind in (1, 5):
                fh.seek(8 if kind == 1 else 4, 1)
            elif kind == 2:
                n = _read_varint(fh)
                if num != 14:
                    fh.seek(n, 1)
                    continue
                sub, kv = io.BytesIO(fh.read(n)), {}
                while sub.tell() < n:
                    k = _read_varint(sub)
                    if k & 7 != 2:
                        raise ValueError(f"{path}: a metadata entry that is not two strings")
                    kv[k >> 3] = sub.read(_read_varint(sub)).decode("utf-8")
                tags[kv.get(1, "")] = kv.get(2, "")
            else:
                raise ValueError(f"{path} is not an onnx model")
            if fh.tell() > end:
                raise ValueError(f"{path} is cut short")
    return tags


def fingerprint(path):
    try:
        return read_tags(path).get("fingerprint")
    except (OSError, ValueError, EOFError, UnicodeDecodeError):
        return None


def adapters():
    if sys.platform != "win32":
        return []
    try:
        from volunteer.gpus import list_gpus
        return list_gpus()
    except Exception:              # no dxgi, the cpu is all there is
        return []


def pick(gpus):
    want = E("MAYFLY_GPU", "")
    if want.isdigit():
        return next((g for g in gpus if g["index"] == int(want)), None)
    # the most memory of its own, so a card in a slot before the graphics in the processor
    return max(gpus, key=lambda g: (g["vram_gb"], -g["index"])) if gpus else None


def _session(ort, path, batch, gpu):
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if gpu is None:
        # ort 1.24 crashed building a float16 network for the cpu with every optimisation on
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    # one batch shape lets directml build the whole graph once
    opts.add_free_dimension_override_by_name("batch", int(batch))
    # without enable_fallback=0 onnx runtime would quietly move a failed directml session to the cpu
    return ort.InferenceSession(path, opts, providers=[("DmlExecutionProvider", {"device_id": gpu["index"]})],
                                enable_fallback=0)


def cover(cost, top):
    # the cheapest run of fixed shapes for every count of rows up to top, from what each shape took on this card
    best = [(0.0, ())]
    for b in range(1, top + 1):
        best.append(min((best[max(0, b - n)][0] + c, best[max(0, b - n)][1] + (n,)) for n, c in cost.items()))
    return [tuple(sorted(p, reverse=True)) for _, p in best]


class _Shape:
    def __init__(self, sess, n, top):
        ins = {i.name: i for i in sess.get_inputs()}
        self.sess, self.n, self.top, self.secs = sess, n, top, 0.0
        self.width = int(ins["I"].shape[1])
        self.cast = np.float16 if ins["cast"].type == "tensor(float16)" else np.float32
        # the cpu takes any number of rows, so nothing is padded there
        self.feed = self.blank(n) if n else None

    def blank(self, n):
        w = self.width
        f = {"ids": np.zeros((n, 64), np.int64), "cast": np.zeros((n, 4), self.cast), "hm": np.zeros(n, np.int64),
             "ep": np.zeros(n, np.int64), "I": np.zeros((n, w), np.int64), "M": np.zeros((n, w), bool)}
        f["Ip"] = f["I"]
        return f

    def run(self, k, wide, ids, cast, hm, ep, I, M):
        f = self.feed or self.blank(k)
        f["ids"][:k], f["cast"][:k], f["hm"][:k], f["ep"][:k] = ids, cast, hm, ep
        f["I"][:] = 0
        f["I"][:k, :wide] = I
        f["M"][:] = False
        f["M"][:k, :wide] = M
        f["M"][k:, 0] = True       # rows past the batch get one move so their softmax stays finite
        t = time.perf_counter()
        out = self.sess.run(None, f)
        took = (time.perf_counter() - t) * (1.0 if self.n else self.top / k)
        self.secs = took if not self.secs else 0.8 * self.secs + 0.2 * took
        return out

    def warm(self):
        z = np.zeros
        for i in range(3):
            # the first run builds the graph, so the time is of the last two
            if i == 1:
                self.secs = 0.0
            self.run(1, 1, z((1, 64), np.int64), z((1, 4), self.cast), z(1, np.int64), z(1, np.int64),
                     z((1, 1), np.int64), np.ones((1, 1), bool))
        return self.secs


# fixed shapes beside the search's batch, so a root or a small batch is not padded to the whole of it. each one
# holds its own copy of the weights, 1.3 GB on the iris xe, so only one by default
SHAPES = tuple(int(x) for x in E("MAYFLY_SHAPES", "8").split(",") if x.strip())
# and only where a whole batch is slow enough for the padding to matter
SMALL_AFTER = float(E("MAYFLY_SMALL_AFTER", 0.1))


class OnnxNet:
    def __init__(self, path, want, batch):
        got = fingerprint(path)
        if got != want:
            raise ValueError(f"{path} is another network ({got}, the version wants {want})")
        import onnxruntime as ort
        from concurrent.futures import ThreadPoolExecutor
        self.batch = int(batch)
        gpu, why = None, None
        if E("MAYFLY_GPU") != "cpu":
            gpu = pick(adapters())
            if gpu is None:
                why = f"no DirectX adapter {E('MAYFLY_GPU')}" if E("MAYFLY_GPU") else "no DirectX 12 adapter"
            elif "DmlExecutionProvider" not in ort.get_available_providers():
                gpu, why = None, "no DirectML in this onnx runtime"
        if gpu is not None:
            try:
                top = _Shape(_session(ort, path, self.batch, gpu), self.batch, self.batch)
                cost = {top.n: top.warm()}
            except Exception as e:
                gpu, why = None, f"directml on {gpu['name']} failed ({type(e).__name__}: {e})"
        if gpu is None:
            if why:
                print(f"[onnx_net] {why}, so the network runs on the cpu, many times slower", file=sys.stderr,
                      flush=True)
            top = _Shape(_session(ort, path, self.batch, None), 0, self.batch)
            cost = {0: top.warm()}
        on_gpu = gpu is not None
        self.where = f"DirectML on {gpu['name']}" if on_gpu else "the CPU"
        self.width = top.width
        self.shapes = {top.n: top}
        small = [n for n in SHAPES if 0 < n < self.batch] if on_gpu and cost[top.n] > SMALL_AFTER else []

        def make(n):
            try:
                s = _Shape(_session(ort, path, n, gpu), n, self.batch)
                return s, s.warm()
            except Exception as e:           # a card short of memory for one more copy runs on what it has
                print(f"[onnx_net] no shape of {n} ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
                return None, None

        with ThreadPoolExecutor(max(1, len(small))) as pool:
            for s, c in pool.map(make, small):
                if s is not None:
                    self.shapes[s.n], cost[s.n] = s, c
        self.plan = cover(cost, self.batch) if on_gpu else [(0,)] * (self.batch + 1)
        self.where += f", shapes {sorted(self.shapes)}" if on_gpu else ""

    @property
    def secs(self):
        # a whole batch, the most a search can run past its time by
        return sum(self.shapes[n].secs for n in self.plan[self.batch])

    def __call__(self, B, wide, ids, cast, hm, ep, I, M, widths):
        if B > self.batch or wide > self.width:
            raise ValueError(f"a batch of {B} by {wide} moves, the network takes {self.batch} by {self.width}")
        ids = np.frombuffer(ids, np.int64).reshape(B, 64)
        cast = np.frombuffer(cast, np.float32).reshape(B, 4)
        hm, ep = np.frombuffer(hm, np.int64), np.frombuffer(ep, np.int64)
        I = np.frombuffer(I, np.int64).reshape(B, wide)
        M = np.frombuffer(M, np.uint8).reshape(B, wide) != 0
        pol, qv = np.zeros((B, wide), np.float32), np.zeros((B, wide), np.float32)
        val = np.empty(B, np.float32)
        a = 0
        for n in self.plan[B]:
            k = min(n, B - a) if n else B
            s = slice(a, a + k)
            pg, q, v = self.shapes[n].run(k, wide, ids[s], cast[s], hm[s], ep[s], I[s], M[s])
            pol[s] = np.where(M[s], pg[:k, :wide], 0.0)
            qv[s] = np.where(M[s], q[:k, :wide], 0.0)
            val[s] = v[:k]
            a += k
        return pol.tobytes(), val.tobytes(), qv.tobytes()
