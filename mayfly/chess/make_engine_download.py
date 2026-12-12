import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
NVIDIA_DLLS = ("cublasLt64_12.dll", "cudart64_12.dll", "nvrtc64_120_0.dll", "nvrtc-builtins64_*.dll")
NVIDIA_HEADERS = ("cuda_fp16.h", "cuda_fp16.hpp")
# 1.24 scans every device when imported, 12 to 30 s on a laptop before uci gets an answer. 1.21.1 takes under a
# second and gave the same outputs to the bit
ORT_VERSION = "1.21.1"
EULA = "https://docs.nvidia.com/cuda/eula/index.html"

README = """\
{name}
{line}

MayFly is a chess engine: a transformer network of about 146 million parameters searched with a batched PUCT
tree. This folder is MayFly as a UCI engine for Windows, with the search this version was sealed with.{beta}

Source code, results and the licence: https://github.com/rc397/mayfly-chess

What you need
- Windows 10 or 11, 64-bit.
{need}
- Nothing to install. Python and PyTorch are not needed.

Using it
- Point a chess GUI or a match runner at mayfly.exe (Cute Chess, Banksia, Arena, cutechess-cli).
{first}
- UCI options: Visits (used only when the host gives no clock and no node count), Ponder, SyzygyPath (one or more
  tablebase folders; a folder named syzygy beside mayfly.exe is used by itself), Move Overhead (milliseconds a
  move costs beyond the search; -1 prices it by the gap between moves, as on Lichess), Version (this folder
  holds one).
- go with a clock, go movetime, go nodes (visits), go infinite and pondering are supported.

What is in the folder
- mayfly.exe and _internal: the engine. versions: this version's sealed search and its weights ({weights}).
{parts}
Licence
MayFly is free software under the GNU General Public License, version 3 or later (LICENSE.txt){licence}
"""

NEED_CUDA = """\
- An NVIDIA graphics card with a current driver. The network runs on the card through MayFly's own CUDA code.
  There is no fallback: without an NVIDIA card the engine does not start a search."""

NEED_BOTH = """\
- A graphics card with a current driver that runs DirectX 12, a card of its own or the graphics built into the
  processor. On an NVIDIA RTX 30 series card or newer the network runs through MayFly's own CUDA code. On any other
  card it runs through ONNX Runtime with DirectML, which is slower, most of all on graphics built into the
  processor. The engine picks by itself, and on DirectML it says so in an info string at the first go. It has
  been tested on NVIDIA cards and on Intel Iris Xe graphics, never on an AMD card."""

NEED_ONNX = """\
- A graphics card with a current driver that runs DirectX 12, a card of its own or the graphics built into the
  processor. The network runs on it through ONNX Runtime with DirectML. It has been tested on NVIDIA cards and on
  Intel Iris Xe graphics, never on an AMD card."""

FIRST_CUDA = """\
- The first search takes a few seconds longer: the network's GPU code is compiled once and then kept in
  %LOCALAPPDATA%\\mayfly_cudanet."""

LOADING = """ If the engine is still loading 8 seconds after the first go of a game, it
  plays a standard first move (1.d4, or the usual reply) and goes on loading behind it."""

FIRST_ONNX = """\
- With DirectML the network is made ready for the card at every start, while the GUI waits for the game: 30 to 40
  seconds on a busy laptop with Intel Iris Xe graphics, most of it ONNX Runtime starting up, and longer the first
  time after unpacking. A game started sooner pays for the rest on its first move. With more than one card it takes
  the one with the most memory of its own; the environment variable MAYFLY_GPU=1 picks the second DirectX adapter
  instead, and so on. On Intel Iris Xe graphics it takes about 3.3 GB of the computer's memory."""

LOADING_ONNX = """
- If the engine is still loading 8 seconds after the first go of a game from the starting position, it plays a
  standard first move (1.d4, or the usual reply) and goes on loading behind it. From any other position it waits."""

LOADING_BOTH = """
- On DirectML that standard first move is played only from the starting position. From any other position it
  waits for the network."""

PART_CUDA = """\
- cuda: four NVIDIA CUDA libraries and two NVIDIA headers, unchanged. They are NVIDIA's, under NVIDIA's licence,
  and are here only so MayFly can run. See THIRD_PARTY.txt.
"""

PART_ONNX = """\
- ONNX Runtime and DirectML.dll, inside _internal: Microsoft's, unchanged, here only so MayFly can run on any
  DirectX 12 card. See THIRD_PARTY.txt.
"""

LICENCE_CUDA = """, with the
additional permission under section 7 to combine it with NVIDIA's CUDA libraries, as stated in the repository's
README. The NVIDIA files in cuda are not under the GPL."""

LICENCE_ONNX = """
ONNX Runtime (MIT licence) and DirectML.dll are Microsoft's and are not under the GPL."""

THIRD_PARTY_HEAD = """\
Third-party files in this folder
================================

"""

THIRD_PARTY_CUDA = """\
The folder "cuda" holds files that are not part of MayFly and are not under MayFly's licence:

{files}

They are NVIDIA Corporation's. They come from the NVIDIA CUDA Toolkit {cuda} as published in NVIDIA's own pip
packages (nvidia-cublas-cu12, nvidia-cuda-runtime-cu12, nvidia-cuda-nvrtc-cu12 and the toolkit's headers) and are
copied here unmodified. They are distributed under the NVIDIA CUDA Toolkit End User License Agreement:
{eula}
which lists these libraries and the CUDA floating point headers as distributable with an application.
They are used only by MayFly, from MayFly's own folder: MayFly's network code loads the libraries at run time
and compiles its GPU kernels with them. They are not covered by the GNU General Public License.

MayFly itself is free software under the GNU General Public License, version 3 or later (LICENSE.txt). Its
copyright holders give this additional permission under section 7 of the GPL version 3: if you modify this
program, or any covered work, by linking or combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
Toolkit, including cuBLAS, cuBLASLt and NVRTC (or a modified version of those libraries), containing parts covered
by the terms of the respective license agreement, the licensors of this program grant you additional permission
to convey the resulting work.

"""

THIRD_PARTY_ONNX = """\
The folder _internal holds ONNX Runtime {ort} (onnxruntime.dll, onnxruntime_providers_shared.dll and its Python
module) and DirectML.dll, as published in Microsoft's onnxruntime-directml package and copied unmodified. They
are Microsoft Corporation's. ONNX Runtime is under the MIT licence (ONNXRUNTIME_LICENSE.txt, its own third-party
notices in ONNXRUNTIME_NOTICES.txt). DirectML.dll is Microsoft's DirectX Machine Learning library, which that
package carries. MayFly uses them only when its own CUDA code cannot run, to run the network on any DirectX 12
graphics card. They are not covered by the GNU General Public License.

"""

THIRD_PARTY_TAIL = """\
The engine folder also contains Python and the Python packages numpy, scipy and python-chess, each under its own
licence (the Python Software Foundation licence, BSD licences and the GPL version 3). Their licence texts are in
their source distributions.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", required=True)
    ap.add_argument("--versions-dir", required=True)
    ap.add_argument("--module-dir", default=os.path.join(HERE, "cpp", "build_notorch"))
    ap.add_argument("--cuda-bin")
    ap.add_argument("--cuda-include")
    ap.add_argument("--cuda-version", default="12.8")
    # a version sealed with onnx_net can go out without the cuda net and NVIDIA's files
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-zip", action="store_true")
    a = ap.parse_args()

    rows = json.load(open(os.path.join(a.versions_dir, "versions.json"), encoding="utf-8-sig"))
    row = next((r for r in rows if r.get("file") == a.version), None)
    if row is None:
        raise SystemExit(f"no row for {a.version} in {a.versions_dir}")
    seal = row.get("search") or {}
    cuda, onnx = bool(seal.get("cuda_net")) and not a.no_cuda, bool(seal.get("onnx_net"))
    if seal.get("engine") != "cpp" or not (cuda or onnx):
        raise SystemExit(f"{a.version} is not sealed for the CUDA net or ONNX Runtime, so it cannot run without "
                         f"PyTorch")
    if not row.get("fingerprint") or not row.get("name"):
        raise SystemExit("the row needs a name and the weights' fingerprint (mcts_cpp.fingerprint)")
    stem = os.path.splitext(a.version)[0]
    sys.path.insert(0, HERE)
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        from volunteer.torch_stub import install
        install()
        from mcts_cpp import cnw_fingerprint
        from onnx_net import fingerprint as onnx_fingerprint, read_tags
    weights, dlls, heads = [], [], []
    if cuda:
        cnw = os.path.join(a.versions_dir, stem + ".cnw")
        if cnw_fingerprint(cnw) != row["fingerprint"]:
            raise SystemExit(f"{cnw} does not carry the row's fingerprint")
        weights.append(cnw)
        if not a.cuda_bin or not a.cuda_include:
            raise SystemExit("the CUDA net needs --cuda-bin and --cuda-include, or --no-cuda for a folder without it")
        dlls = [p for pat in NVIDIA_DLLS for p in sorted(glob.glob(os.path.join(a.cuda_bin, pat)))]
        heads = [os.path.join(a.cuda_include, h) for h in NVIDIA_HEADERS]
        if len(dlls) != len(NVIDIA_DLLS) or not all(os.path.exists(h) for h in heads):
            raise SystemExit("the four CUDA libraries or the two headers were not found")
    if onnx:
        net = os.path.join(a.versions_dir, stem + ".onnx")
        if onnx_fingerprint(net) != row["fingerprint"]:
            raise SystemExit(f"{net} does not carry the row's fingerprint (volunteer/export_net.py writes it)")
        # an fp16 network picks another move on about one position in a hundred
        kind = read_tags(net).get("kind")
        if kind not in ("fp16w", "fp32"):
            raise SystemExit(f"{net} is {kind or 'untagged'}, the engine takes fp16w (export_net.py CKPT OUT fp16w)")
        weights.append(net)
        try:
            import onnxruntime as ort
        except ImportError:
            ort = None
        if ort is None or "DmlExecutionProvider" not in ort.get_available_providers():
            raise SystemExit("run this with a Python that has onnxruntime-directml, so the folder gets DirectML")
        if ort.__version__ != ORT_VERSION:
            raise SystemExit(f"onnxruntime-directml {ort.__version__} here, the download takes {ORT_VERSION} "
                             f"(pip install onnxruntime-directml=={ORT_VERSION})")
        ort_dir = os.path.dirname(ort.__file__)
    pyd = glob.glob(os.path.join(a.module_dir, "mayfly_cppsearch*.pyd"))
    kernels = sorted(glob.glob(os.path.join(a.module_dir, "kernels_*.cu")))
    if len(pyd) != 1 or not kernels:
        raise SystemExit(f"{a.module_dir} needs one mayfly_cppsearch .pyd and its kernels_*.cu (cpp/build_notorch.bat)")

    name = row["name"]
    folder = name.replace(" ", "-")
    work = os.path.join(a.out, "work")
    dist = os.path.join(a.out, "dist")
    args = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--console", "--name", "mayfly",
            "--distpath", dist, "--workpath", work, "--specpath", work, "--paths", HERE,
            "--collect-submodules", "numpy", "--add-binary", f"{pyd[0]};."]
    for k in kernels:
        args += ["--add-data", f"{k};."]
    for p in sorted(glob.glob(os.path.join(HERE, "mayfly_*.cp313-win_amd64.pyd"))):
        if "cppsearch" not in p:
            args += ["--add-binary", f"{p};."]
    for mod in ("mcts", "mcts_cpp", "chess_net", "encode", "moves", "lc0_moves", "book", "timectl", "paths",
                "volunteer.torch_stub", "scipy.stats", "scipy._cyutility", "chess.syzygy"):
        args += ["--hidden-import", mod]
    if onnx:
        args += ["--hidden-import", "onnx_net", "--hidden-import", "volunteer.gpus", "--hidden-import", "onnxruntime"]
    for mod in ("torch", "torchvision", "jax", "jaxlib", "chessnet_jax", "matplotlib", "tkinter", "IPython", "pandas",
                "sympy", "PIL", "tensorflow", "cv2", "cupy", "cupyx", "cupy_backends", "numba", "llvmlite",
                "onnxruntime", "webview", "PyQt5", "PyQt6", "PySide2", "PySide6", "qtpy", "gi", "triton"):
        if not (onnx and mod == "onnxruntime"):
            args += ["--exclude-module", mod]
    args.append(os.path.join(HERE, "uci.py"))
    if subprocess.call(args) != 0:
        raise SystemExit("PyInstaller failed")

    pkg = os.path.join(a.out, folder)
    if os.path.exists(pkg):
        raise SystemExit(f"{pkg} exists already; move it away first")
    shutil.copytree(os.path.join(dist, "mayfly"), pkg)
    os.makedirs(os.path.join(pkg, "versions"))
    json.dump([row], open(os.path.join(pkg, "versions", "versions.json"), "w", encoding="utf-8"), indent=1)
    for p in weights:
        shutil.copy2(p, os.path.join(pkg, "versions", os.path.basename(p)))
    third = THIRD_PARTY_HEAD
    if cuda:
        os.makedirs(os.path.join(pkg, "cuda"))
        for p in dlls + heads:
            shutil.copy2(p, os.path.join(pkg, "cuda", os.path.basename(p)))
        files = "\n".join(f"  cuda\\{os.path.basename(p)}" for p in dlls + heads)
        third += THIRD_PARTY_CUDA.format(files=files, cuda=a.cuda_version, eula=EULA)
    if onnx:
        shutil.copy2(os.path.join(ort_dir, "LICENSE"), os.path.join(pkg, "ONNXRUNTIME_LICENSE.txt"))
        shutil.copy2(os.path.join(ort_dir, "ThirdPartyNotices.txt"), os.path.join(pkg, "ONNXRUNTIME_NOTICES.txt"))
        third += THIRD_PARTY_ONNX.format(ort=ort.__version__)
    with open(os.path.join(pkg, "README.txt"), "w", encoding="utf-8", newline="\r\n") as fh:
        beta = "\nIt is a beta, not an official release." if "beta" in name.lower() else ""
        if not onnx:
            first = FIRST_CUDA + LOADING
        elif cuda:
            first = FIRST_CUDA + LOADING + "\n" + FIRST_ONNX + LOADING_BOTH
        else:
            first = FIRST_ONNX + LOADING_ONNX
        fh.write(README.format(name=name, line="=" * len(name), beta=beta,
                               need=NEED_BOTH if cuda and onnx else NEED_CUDA if cuda else NEED_ONNX, first=first,
                               weights=" and ".join(os.path.splitext(p)[1] for p in weights),
                               parts=(PART_CUDA if cuda else "") + (PART_ONNX if onnx else ""),
                               licence=(LICENCE_CUDA if cuda else ".") + (LICENCE_ONNX if onnx else "")))
    with open(os.path.join(pkg, "THIRD_PARTY.txt"), "w", encoding="utf-8", newline="\r\n") as fh:
        fh.write(third + THIRD_PARTY_TAIL)
    shutil.copy2(os.path.join(REPO, "LICENSE"), os.path.join(pkg, "LICENSE.txt"))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(pkg) for f in fs)
    print(f"folder {pkg}: {size / 1e6:,.0f} MB")
    if not a.no_zip:
        z = os.path.join(a.out, folder + ".zip")
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for r, _, fs in os.walk(pkg):
                for f in sorted(fs):
                    p = os.path.join(r, f)
                    zf.write(p, os.path.join(folder, os.path.relpath(p, pkg)))
        print(f"zip {z}: {os.path.getsize(z) / 1e6:,.0f} MB")


if __name__ == "__main__":
    main()
