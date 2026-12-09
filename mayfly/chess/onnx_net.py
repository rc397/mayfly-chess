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
    # one batch shape lets directml build the whole graph once
    opts.add_free_dimension_override_by_name("batch", int(batch))
    if gpu is None:
        # ort 1.24 crashed building a float16 network for the cpu with every optimisation on
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    return ort.InferenceSession(path, opts, providers=[("DmlExecutionProvider", {"device_id": gpu["index"]}),
                                                       "CPUExecutionProvider"])


class OnnxNet:
    def __init__(self, path, want, batch):
        import onnxruntime as ort
        gpu = None if E("MAYFLY_GPU") == "cpu" else pick(adapters())
        if "DmlExecutionProvider" not in ort.get_available_providers():
            gpu = None
        try:
            self.sess = _session(ort, path, batch, gpu)
        except Exception as e:
            if gpu is None:
                raise
            print(f"[onnx_net] directml on {gpu['name']} failed ({type(e).__name__}: {e}), the cpu instead",
                  file=sys.stderr, flush=True)
            gpu = None
            self.sess = _session(ort, path, batch, gpu)
        on_gpu = gpu is not None and self.sess.get_providers()[0] == "DmlExecutionProvider"
        self.where = f"DirectML on {gpu['name']}" if on_gpu else "the CPU"
        got = self.sess.get_modelmeta().custom_metadata_map.get("fingerprint")
        if got != want:
            raise ValueError(f"{path} is another network ({got}, the version wants {want})")
        ins = {i.name: i for i in self.sess.get_inputs()}
        self.batch, self.width = int(batch), int(ins["I"].shape[1])
        n, w = self.batch, self.width
        cast = np.float16 if ins["cast"].type == "tensor(float16)" else np.float32
        self.feed = {"ids": np.zeros((n, 64), np.int64), "cast": np.zeros((n, 4), cast),
                     "hm": np.zeros(n, np.int64), "ep": np.zeros(n, np.int64),
                     "I": np.zeros((n, w), np.int64), "M": np.zeros((n, w), bool)}
        self.feed["Ip"] = self.feed["I"]
        # seconds one call takes, a search can run past its allowance by that much
        self.secs = 0.0

    def __call__(self, B, wide, ids, cast, hm, ep, I, M, widths):
        if B > self.batch or wide > self.width:
            raise ValueError(f"a batch of {B} by {wide} moves, the network takes {self.batch} by {self.width}")
        t0 = time.perf_counter()
        f = self.feed
        f["ids"][:B] = np.frombuffer(ids, np.int64).reshape(B, 64)
        f["cast"][:B] = np.frombuffer(cast, np.float32).reshape(B, 4)
        f["hm"][:B] = np.frombuffer(hm, np.int64)
        f["ep"][:B] = np.frombuffer(ep, np.int64)
        f["I"][:] = 0
        f["I"][:B, :wide] = np.frombuffer(I, np.int64).reshape(B, wide)
        f["M"][:] = False
        f["M"][:B, :wide] = np.frombuffer(M, np.uint8).reshape(B, wide) != 0
        f["M"][B:, 0] = True       # rows past the batch get one move so their softmax stays finite
        pg, q, val = self.sess.run(None, f)
        m = f["M"][:B, :wide]
        pol = np.where(m, pg[:B, :wide], 0.0).astype(np.float32)
        qv = np.where(m, q[:B, :wide], 0.0).astype(np.float32)
        took = time.perf_counter() - t0
        self.secs = took if not self.secs else 0.8 * self.secs + 0.2 * took
        return pol.tobytes(), np.ascontiguousarray(val[:B], np.float32).tobytes(), qv.tobytes()
