"""Verify the running standalone stack using private, controlled local fixtures."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import uuid
import zipfile

import httpx

from scanner.schemas import ScanResponse


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True)


def inspect_service(compose, service, memory, pids):
    identifier = subprocess.check_output(compose + ["ps", "-q", service], text=True).strip()
    info = json.loads(docker("inspect", identifier))[0]
    config = info["HostConfig"]
    assert config["ReadonlyRootfs"] and config["Memory"] == memory and config["MemorySwap"] == memory
    assert config["PidsLimit"] == pids and config["NanoCpus"] == (500_000_000 if service == "relay" else 2_000_000_000)
    assert "ALL" in config["CapDrop"]
    assert any(s.startswith("no-new-privileges") for s in config["SecurityOpt"])
    assert any(s.startswith("seccomp=") and "unconfined" not in s for s in config["SecurityOpt"])
    networks = info["NetworkSettings"]["Networks"]
    if service == "clamd":
        assert config["NetworkMode"] == "none"
    else:
        internal = [json.loads(docker("network", "inspect", name))[0]["Internal"] for name in networks]
        assert sorted(internal) == ([False, True] if service == "relay" else [True])
    if service == "scanner":
        mounts = {m["Destination"]: m for m in info["Mounts"]}
        assert all(not mounts[p]["RW"] for p in ["/data/jobs", "/data/osv", "/data/clamav"])
        assert not mounts["/run/clamav"]["RW"]
    elif service == "clamd":
        mounts = {m["Destination"]: m for m in info["Mounts"]}
        assert not mounts["/data/clamav"]["RW"] and mounts["/run/clamav"]["RW"]
    elif service == "mobsf":
        assert not info["NetworkSettings"]["Ports"] or all(v is None for v in info["NetworkSettings"]["Ports"].values())
    else:
        assert info["NetworkSettings"]["Ports"]["8012/tcp"][0]["HostIp"] == "127.0.0.1"
    probe = '''import json,os,socket,subprocess,sys
from pathlib import Path
status=dict(line.split(':',1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
blocked=True
try:
    connection=socket.create_connection(('1.1.1.1',443),timeout=2)
    connection.close()
    blocked=False
except OSError:
    pass
writable={}
paths={'scanner':['/app','/data/jobs','/data/osv','/data/clamav'],'clamd':['/app','/data/clamav'],'relay':['/app'],'mobsf':['/home/mobsf/Mobile-Security-Framework-MobSF']}[sys.argv[1]]
for directory in paths:
    target=Path(directory)/('.threatlens-write-probe-'+str(os.getpid()))
    try:
        target.write_text('controlled probe')
        writable[directory]=True
        target.unlink()
    except OSError:
        writable[directory]=False
probe=Path('/tmp')/('threatlens-exec-probe-'+str(os.getpid()))
probe.write_text('#!/bin/sh'+chr(10)+'exit 0'+chr(10))
probe.chmod(0o700)
noexec=False
try:
    subprocess.run([str(probe)],check=True)
except PermissionError:
    noexec=True
finally:
    probe.unlink()
size=os.statvfs('/tmp')
print(json.dumps(dict(uid=os.getuid(),no_new_privileges=status['NoNewPrivs'].strip(),seccomp=status['Seccomp'].strip(),capabilities=status['CapEff'].strip(),internet_blocked=blocked,writable_paths=writable,scratch_noexec=noexec,scratch_bytes=size.f_blocks*size.f_frsize)))
'''
    observed = json.loads(docker("exec", identifier, "python3", "-c", probe, service))
    assert observed["uid"] == {"scanner": 10001, "clamd": 10001, "mobsf": 9901, "relay": 10002}[service]
    assert observed["no_new_privileges"] == "1" and observed["seccomp"] == "2"
    assert int(observed["capabilities"], 16) == 0
    if service != "relay":
        assert observed["internet_blocked"]
    assert not any(observed["writable_paths"].values()) and observed["scratch_noexec"]
    assert observed["scratch_bytes"] <= {"scanner": 512, "clamd": 512, "mobsf": 256, "relay": 16}[service] * 1024**2
    return {"image_id": info["Image"], "memory_bytes": memory, "pids_limit": pids,
        "tmpfs": config["Tmpfs"], "read_only_root": True, "read_only_data": service in ("scanner", "clamd"), **observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", required=True, type=Path)
    parser.add_argument("--apk", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixtures", nargs="+", choices=["benign", "eicar", "eicar_zip", "archive_limit", "repository", "apk"])
    parser.add_argument("--resume", action="store_true", help="Retain earlier fixture results in the output")
    args = parser.parse_args()
    compose = ["docker", "compose", "--env-file", str(args.env_file.resolve()), "-f", str(Path(__file__).with_name("compose.yaml"))]
    environment = dict(line.split("=", 1) for line in args.env_file.read_text().splitlines() if line and not line.startswith("#"))
    evidence = {"services": {"scanner": inspect_service(compose, "scanner", 2 * 1024**3, 128),
        "clamd": inspect_service(compose, "clamd", 2 * 1024**3, 64),
        "mobsf": inspect_service(compose, "mobsf", 2 * 1024**3, 256),
        "relay": inspect_service(compose, "relay", 128 * 1024**2, 16)}, "scans": {}}
    if args.resume and args.output.exists():
        evidence["scans"] = json.loads(args.output.read_text())["scans"]
    token = "demo_" + hashlib.sha256(b"ThreatLens controlled scanner fixture").hexdigest()[:32]
    repository = io.BytesIO()
    with zipfile.ZipFile(repository, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("demo.py", 'import os\nos.system("echo demo")\napi_key = "' + token + '"\n')
        archive.writestr("requirements.txt", "requests==2.19.1\n")
    eicar = b"X5O!P%@AP[4\\PZX54(P^)7CC)7}$" + b"EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    zipped_eicar, limited_archive = io.BytesIO(), io.BytesIO()
    with zipfile.ZipFile(zipped_eicar, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("eicar.txt", eicar)
    with zipfile.ZipFile(limited_archive, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for index in range(5001):
            archive.writestr(f"part-{index}.txt", b"ordinary benign archive fixture\n" * 4)
    fixtures = [("benign", "file", b"ordinary benign Docker fixture\n"),
        ("eicar", "file", eicar), ("eicar_zip", "file", zipped_eicar.getvalue()),
        ("archive_limit", "file", limited_archive.getvalue()),
        ("repository", "repo_zip", repository.getvalue()), ("apk", "apk", args.apk.read_bytes())]
    if args.fixtures:
        fixtures = [fixture for fixture in fixtures if fixture[0] in args.fixtures]
    folder = Path(environment["JOBS_DIRECTORY"]) / str(uuid.uuid4())
    folder.mkdir(mode=0o755)
    try:
        with httpx.Client(base_url="http://127.0.0.1:8012", trust_env=False, timeout=310) as client:
            assert client.get("/healthz").status_code == 200
            for name, kind, data in fixtures:
                print("Scanning controlled Docker fixture:", name, flush=True)
                artifact = folder / uuid.uuid4().hex
                artifact.write_bytes(data)
                artifact.chmod(0o644)
                request = {"schema_version": "1.0", "job_id": folder.name, "request_id": str(uuid.uuid4()),
                    "input": {"kind": kind, "artifact_id": artifact.name}}
                if kind == "repo_zip":
                    request["input"]["commit_sha"] = None
                response = client.post("/v1/scanner/scan", json=request)
                response.raise_for_status()
                result = ScanResponse.model_validate(response.json())
                evidence["scans"][name] = result.model_dump()
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(evidence, indent=2) + "\n")
                assert result.duration_ms < 300_000 and token not in response.text
                if name == "archive_limit":
                    assert result.status == "error" and result.error.code == "NO_CHECKS_COMPLETED"
                    assert any("could not inspect all content" in warning or "exceeded its time limit" in warning
                        for warning in result.warnings)
                    artifact.unlink()
                    print("Incomplete scan correctly rejected:", name, result.warnings, flush=True)
                    continue
                assert result.status == "ok", name + ": " + str(result.warnings or result.error)
                assert result.result.artifact_sha256 == hashlib.sha256(data).hexdigest()
                findings = result.result.findings
                if name == "benign":
                    assert not findings
                elif name.startswith("eicar"):
                    assert any("eicar" in f.rule_id.lower() for f in findings)
                elif name == "repository":
                    assert {f.source for f in findings} >= {"semgrep", "gitleaks", "osv_scanner"}
                else:
                    assert any(f.evidence.value == "android.permission.READ_SMS" for f in findings)
                artifact.unlink()
                print("Passed:", name, flush=True)
    finally:
        shutil.rmtree(folder)
    print("Docker isolation and all API fixture checks passed")


if __name__ == "__main__":
    main()
