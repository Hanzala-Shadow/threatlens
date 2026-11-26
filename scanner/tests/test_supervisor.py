import asyncio
import json
from pathlib import Path
import sys
import time

import httpx
import psutil
import pytest
from fastapi.testclient import TestClient

from scanner import app as scanner_app
from scanner import request_limits, supervisor
from scanner.schemas import ScanRequest
from scanner.tests.test_phase1 import payload


def test_real_worker_returns_contract_and_removes_scratch(tmp_path, monkeypatch):
    monkeypatch.setenv("JOBS_ROOT", str(tmp_path / "missing"))
    request = ScanRequest.model_validate(payload())
    response = asyncio.run(supervisor.supervise(request, time.monotonic() + 10))
    body = json.loads(response.body)
    assert body["error"]["code"] == "ARTIFACT_NOT_FOUND"
    assert body["job_id"] == request.job_id


@pytest.mark.parametrize("cancel", [False, True])
def test_deadline_and_cancel_kill_detached_tools(tmp_path, monkeypatch, cancel):
    marker = tmp_path / "child.pid"
    scratch = []
    original = asyncio.create_subprocess_exec

    async def fake_worker(*args, **kwargs):
        scratch.append(Path(args[-1]))
        program = ("import subprocess,sys,time; from pathlib import Path; "
            "sys.stdin.buffer.read(); "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True); "
            f"Path({str(marker)!r}).write_text(str(p.pid)); time.sleep(60)")
        return await original(sys.executable, "-c", program, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_worker)

    async def run():
        request = ScanRequest.model_validate(payload())
        task = asyncio.create_task(supervisor.supervise(request, time.monotonic() + (10 if cancel else 2)))
        for _ in range(100):
            if marker.exists():
                break
            await asyncio.sleep(.01)
        assert marker.exists()
        if cancel:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            response = await task
            assert json.loads(response.body)["error"]["code"] == "TIMEOUT"

    asyncio.run(run())
    pid = int(marker.read_text())
    try:
        assert psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        pass
    assert scratch and not scratch[0].exists()


def test_oversized_request_is_contract_error():
    response = TestClient(scanner_app.app).post("/v1/scanner/scan", content=b"x" * 17000)
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "LIMIT_EXCEEDED"


def test_crashed_worker_cleans_registered_tool_groups(tmp_path, monkeypatch):
    marker = tmp_path / "orphan.pid"
    original = asyncio.create_subprocess_exec

    async def fake_worker(*args, **kwargs):
        registry = str(Path(args[-1]) / "processes.jsonl")
        program = ("import subprocess,sys,os,json,psutil; from pathlib import Path; "
            "sys.stdin.buffer.read(); "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],start_new_session=True); "
            f"Path({str(marker)!r}).write_text(str(p.pid)); "
            f"Path({registry!r}).write_text(json.dumps(dict(pid=p.pid,created=psutil.Process(p.pid).create_time()))+chr(10)); "
            "os._exit(3)")
        return await original(sys.executable, "-c", program, **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_worker)
    response = asyncio.run(supervisor.supervise(ScanRequest.model_validate(payload()), time.monotonic() + 10))
    assert json.loads(response.body)["error"]["code"] == "INTERNAL_ERROR"
    try:
        assert psutil.Process(int(marker.read_text())).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        pass


def test_deadline_includes_receiving_request_body(monkeypatch):
    monkeypatch.setattr(request_limits, "REQUEST_SECONDS", .02)
    messages = []

    async def app(scope, receive, send):
        await receive()

    async def receive():
        await asyncio.sleep(10)

    async def send(message):
        messages.append(message)

    asyncio.run(request_limits.RequestLimits(app)(
        {"type": "http", "path": "/v1/scanner/scan", "method": "POST", "headers": []}, receive, send))
    body = json.loads(next(m["body"] for m in messages if m["type"] == "http.response.body"))
    assert body["error"]["code"] == "TIMEOUT"


def test_worker_admission_does_not_queue(monkeypatch):
    async def run():
        started, release = asyncio.Event(), asyncio.Event()

        async def fake(request, deadline):
            started.set()
            await release.wait()
            return scanner_app.error_response(request.job_id, request.request_id, "TIMEOUT", "Controlled timeout.")

        monkeypatch.setattr(scanner_app, "supervise", fake)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=scanner_app.app), base_url="http://test") as client:
            first = asyncio.create_task(client.post("/v1/scanner/scan", json=payload()))
            await started.wait()
            second = await client.post("/v1/scanner/scan", json=payload())
            assert second.json()["error"]["code"] == "DEPENDENCY_UNAVAILABLE"
            assert second.json()["error"]["retryable"] is True
            release.set()
            await first

    asyncio.run(run())


def test_client_disconnect_cancels_active_scan(monkeypatch):
    async def run():
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def fake(request, deadline):
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()

        monkeypatch.setattr(scanner_app, "supervise", fake)
        first = True

        async def receive():
            nonlocal first
            if first:
                first = False
                return {"type": "http.request", "body": json.dumps(payload()).encode(), "more_body": False}
            await started.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            pass

        await scanner_app.app({"type": "http", "asgi": {"version": "3.0"}, "method": "POST",
            "path": "/v1/scanner/scan", "query_string": b"", "headers": [(b"content-type", b"application/json")],
            "server": ("test", 80), "client": ("test", 123), "scheme": "http", "root_path": ""}, receive, send)
        assert cancelled.is_set() and not scanner_app.scan_lock.locked()

    asyncio.run(asyncio.wait_for(run(), 3))


def test_tool_is_registered_before_its_code_runs(tmp_path, monkeypatch):
    from scanner import runner
    registry = tmp_path / "processes.jsonl"
    monkeypatch.setattr(runner, "PROCESS_LOG", registry)
    program = ("import os,json; from pathlib import Path; "
        f"records=[json.loads(line) for line in Path({str(registry)!r}).read_text().splitlines()]; "
        "assert any(record['pid']==os.getpid() for record in records); print('registered')")
    result = runner.run_tool([sys.executable, "-c", program], cwd=tmp_path)
    assert result.code == 0 and result.output.strip() == "registered"
