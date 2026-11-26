"""Run local tools without a shell; bound combined output and wall time."""
import os
import selectors
import signal
import subprocess
import sys
import time
from pathlib import Path
from dataclasses import dataclass

PROCESS_LOG = None


@dataclass(frozen=True)
class RunResult:
    status: str
    code: int | None = None
    output: str = ""


def run_tool(args, *, cwd, timeout=60, max_output=256 * 1024, include_stderr=True, env=None):
    command = args
    if PROCESS_LOG is not None:
        command = [sys.executable, str(Path(__file__).with_name("tool_process.py")),
            str(PROCESS_LOG), str(os.getpid()), *args]
    try:
        process = subprocess.Popen(
            command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, start_new_session=True,
            env={"PATH": os.defpath, "HOME": str(cwd), "TMPDIR": str(cwd), "LC_ALL": "C", **(env or {})},
        )
    except OSError:
        return RunResult("unavailable")
    output = bytearray()
    total = 0
    deadline = time.monotonic() + timeout
    status = "ok"
    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            selector.register(process.stderr, selectors.EVENT_READ)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    status = "timeout"
                    break
                for key, _ in selector.select(min(remaining, 0.1)):
                    chunk = os.read(key.fd, min(65536, max_output - total + 1))
                    if not chunk:
                        selector.unregister(key.fileobj)
                    else:
                        total += len(chunk)
                        if include_stderr or key.fileobj is process.stdout:
                            output.extend(chunk)
                        if total > max_output:
                            status = "output_limit"
                            break
                if status != "ok":
                    break
            if status == "ok":
                try:
                    process.wait(timeout=max(0.001, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    status = "timeout"
    finally:
        # Also remove descendants that inherited output descriptors.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            if process.poll() is None:
                process.kill()
                status = "unavailable"
        process.wait()
        process.stdout.close()
        process.stderr.close()
    if status != "ok":
        return RunResult(status)
    return RunResult(status, process.returncode, output.decode("utf-8", errors="replace"))
