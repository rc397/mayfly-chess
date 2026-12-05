import os

HERE = os.path.dirname(os.path.abspath(__file__))


def path_for(name):
    # PID_SUFFIX keeps a throwaway copy from overwriting the real jobs pid file
    return os.path.join(HERE, ".pid_" + name + os.environ.get("PID_SUFFIX", "") + ".txt")


def claim(name):
    try:
        with open(path_for(name), "w") as f:
            f.write(str(os.getpid()))
    except OSError:
        pass
    return os.getpid()


def read(name):
    try:
        return int(open(path_for(name)).read().strip())
    except Exception:
        return None
