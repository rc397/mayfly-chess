import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("MAYFLY_DATA", os.path.join(ROOT, "data"))


def under(*parts):
    return os.path.join(DATA, *parts)


CKPT = os.environ.get("CKPT_DIR", under("ckpt"))
SHARDS = os.environ.get("SHARDS", under("shards"))
VERSIONS = os.environ.get("VERSION_DIR", under("versions"))
SELFPLAY = os.environ.get("SELFPLAY_DIR", under("selfplay"))
