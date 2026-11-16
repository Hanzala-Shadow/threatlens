"""Register a tool group before execution and bind it to its request worker."""
import ctypes
import json
import os
from pathlib import Path
import signal
import sys

import psutil


def main():
    registry, parent, *command = sys.argv[1:]
    if sys.platform == "linux":
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "Cannot bind tool lifetime to worker")
    if os.getppid() != int(parent):
        raise SystemExit(1)
    record = {"pid": os.getpid(), "created": psutil.Process().create_time()}
    with Path(registry).open("a") as output:
        output.write(json.dumps(record) + "\n")
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
