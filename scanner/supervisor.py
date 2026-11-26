"""Bound request processes, their tool groups, output and private scratch space."""
import asyncio
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import time

import psutil

REQUEST_SECONDS = 300
MAX_RESPONSE = 2 * 1024 * 1024


def kill_group(pid, created):
    try:
        if psutil.Process(pid).create_time() != created:
            return
    except psutil.NoSuchProcess:
        pass
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def terminate_tree(pid, created, process_log):
    children = {}
    registered = {}
    try:
        root = psutil.Process(pid)
        if root.create_time() == created:
            root.suspend()
            for _ in range(4):
                found = root.children(recursive=True)
                new = [p for p in found if p.pid not in children]
                if not new:
                    break
                for child in new:
                    children[child.pid] = child
                    try:
                        child.suspend()
                    except psutil.NoSuchProcess:
                        pass
    except (psutil.NoSuchProcess, psutil.AccessDenied, PermissionError):
        pass
    if process_log.exists():
        for line in process_log.read_text()[:32768].splitlines():
            try:
                record = json.loads(line)
                try:
                    tool = psutil.Process(record["pid"])
                    if tool.create_time() == record["created"]:
                        registered[tool.pid] = tool
                except psutil.NoSuchProcess:
                    pass
                kill_group(record["pid"], record["created"])
            except (ValueError, KeyError, psutil.NoSuchProcess):
                continue
    for child in reversed(list(children.values())):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    kill_group(pid, created)
    # SIGKILL delivery is asynchronous. Confirm termination before releasing the
    # worker slot or removing scratch. Zombies have exited and await init reaping.
    pending = {**children, **registered}
    deadline = time.monotonic() + .5
    while pending and time.monotonic() < deadline:
        for identifier, process in list(pending.items()):
            try:
                if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                    pending.pop(identifier)
            except psutil.NoSuchProcess:
                pending.pop(identifier)
        if pending:
            time.sleep(.005)


async def supervise(request, deadline):
    from scanner.app import error_response
    from scanner.schemas import ScanResponse

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="threatlens-request-") as scratch:
        directory = Path(scratch)
        process_log = directory / "processes.jsonl"
        process = None
        created = None
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "scanner.worker", str(directory),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL, start_new_session=True,
                cwd=Path(__file__).resolve().parents[1],
            )
            created = psutil.Process(process.pid).create_time()

            async def communicate():
                process.stdin.write(request.model_dump_json().encode())
                await process.stdin.drain()
                process.stdin.close()

                async def read_output():
                    output = bytearray()
                    while chunk := await process.stdout.read(65536):
                        output.extend(chunk)
                        if len(output) > MAX_RESPONSE:
                            raise ValueError("Worker response limit")
                    return output

                reader = asyncio.create_task(read_output())
                try:
                    while not reader.done():
                        if process.returncode not in (None, 0):
                            raise ValueError("Worker failed")
                        await asyncio.wait({reader}, timeout=.05)
                    output = await reader
                finally:
                    if not reader.done():
                        reader.cancel()
                    await asyncio.gather(reader, return_exceptions=True)
                await process.wait()
                if process.returncode != 0:
                    raise ValueError("Worker failed")
                envelope = json.loads(output)
                body = ScanResponse.model_validate(envelope["body"])
                if body.job_id != request.job_id or body.request_id != request.request_id:
                    raise ValueError("Worker response identity mismatch")
                if envelope["http"] not in (200, 413, 422):
                    raise ValueError("Worker response status")
                from fastapi.responses import JSONResponse
                return JSONResponse(body.model_dump(), status_code=envelope["http"])

            return await asyncio.wait_for(communicate(), max(0.001, deadline - time.monotonic() - 1))
        except asyncio.TimeoutError:
            return error_response(request.job_id, request.request_id, "TIMEOUT",
                "Scanner exceeded the whole-request time limit.",
                duration=int((time.monotonic() - started) * 1000))
        except (OSError, ValueError, KeyError, TypeError, psutil.Error):
            return error_response(request.job_id, request.request_id, "INTERNAL_ERROR",
                "Scanner worker failed.", duration=int((time.monotonic() - started) * 1000))
        finally:
            if process is not None:
                if created is not None:
                    terminate_tree(process.pid, created, process_log)
                elif process.returncode is None:
                    process.kill()
                await process.wait()
