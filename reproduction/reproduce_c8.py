"""One-command C.8 reproduction from a fresh authorized checkout."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

def run(*args):
    subprocess.run([str(x) for x in args], check=True)

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def bootstrap():
    env = ROOT / ".venv-c8-repro"
    executable = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = env / ".c8-repro-ready"
    if not executable.exists():
        venv.create(env, with_pip=True)
    if not marker.exists():
        run(executable, "-m", "pip", "install",
            "-r", "url_explain/requirements-research.txt",
            "dvc[s3]", "dagshub", "pyarrow", "requests", "pandas")
        marker.touch()
    return executable

def pull_data():
    from dagshub.auth import get_token
    from dagshub.common.api.repo import RepoAPI

    assert RepoAPI("Hanzala-Shadow/threatlens").get_repo_info().private
    token = get_token(fail_if_no_token=True)

    for directory in (".", "url_explain"):
        base = [sys.executable, "-m", "dvc", "--cd", directory]
        for key in ("access_key_id", "secret_access_key"):
            subprocess.run(
                base + ["remote", "modify", "--local", "dagshub", key, token],
                check=True, capture_output=True
            )
        run(*base, "pull")

def restore(source, destination):
    source = Path(source)
    destination = Path(destination)
    if destination.exists():
        if digest(source) != digest(destination):
            raise ValueError(f"Existing file differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)

def restore_bundle(name):
    base = ROOT / "reproduction" / name
    assert base.is_dir(), f"Missing DVC bundle: {name}"
    for source in base.rglob("*"):
        if source.is_file():
            destination = ROOT / source.relative_to(base)
            if destination.exists() and digest(source) != digest(destination):
                backup = ROOT / ".venv-c8-repro/checkout-backups" / source.relative_to(base)
                backup.parent.mkdir(parents=True, exist_ok=True)
                if backup.exists():
                    if digest(backup) != digest(destination):
                        raise ValueError(f"Checkout changed since backup: {destination}")
                else:
                    shutil.copy2(destination, backup)
                shutil.copy2(source, destination)
                print(f"Restored frozen DVC version: {source.relative_to(base)}", flush=True)
            else:
                restore(source, destination)

def restore_inputs():
    base = ROOT / "reproduction/c8-inputs"
    mapping = json.loads((base / "paths.json").read_text())
    for original, packaged in mapping.items():
        destination = (ROOT / original).resolve()
        if not destination.is_relative_to(ROOT) and destination not in {
            (ROOT.parent / "LegitPhish Dataset.zip").resolve(),
            (ROOT.parent / "URL-Phish A Feature-Engineered Dataset for Phishin.zip").resolve(),
            (ROOT.parent / "dataset_B_05_2020.csv").resolve()
        }:
            raise ValueError(f"Unexpected external path: {original}")
        restore(base / packaged, destination)

def verify_inputs():
    from url_explain.phase_a_dataset_audit import metadata

    report = json.loads(Path(
        "url_explain/reports/phase-c1-verification-v1.json"
    ).read_text())

    for path, expected in report["verified_inputs"].items():
        if metadata(Path(path)) != expected:
            raise ValueError(f"Input verification failed: {path}")

    print("PASS: All Phase C.1 input fingerprints", flush=True)

def reproduce():
    from threadpoolctl import threadpool_limits
    from url_explain import phase_c8_experiment as experiment

    output_dir = Path("artifacts/phase-c8-reproduction")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / "comparison.json"

    for path in (
        output,
        Path("artifacts/phase-c8/urlbert-control-v1.safetensors"),
        Path("artifacts/phase-c8/urlbert-mixture-v1.safetensors")
    ):
        if path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing result: {path}"
            )

    expected = json.loads(Path(
        "url_explain/reports/phase-c8-comparison-v1.json"
    ).read_text())

    experiment.gate()
    print("PASS: C.8 integrity gate", flush=True)

    experiment.REPORT = output
    with threadpool_limits(limits=4):
        experiment.main()

    actual = json.loads(output.read_text())
    comparisons = {}

    for dataset in ("urlphish_v2", "hannousse_v3"):
        comparisons[dataset] = {}
        for arm in ("control", "mixture"):
            old = expected["results"][dataset]["all"]
            new = actual["results"][dataset]["all"]
            first = old["budgets"]["0.1%"]["metrics"][arm]
            second = new["budgets"]["0.1%"]["metrics"][arm]

            comparisons[dataset][arm] = {}
            for metric in ("recall", "warning_rate", "catches", "warnings"):
                reference, measured = first[metric], second[metric]
                comparisons[dataset][arm][metric] = {
                    "reference": reference,
                    "reproduced": measured
                }
                if abs(reference - measured) > (
                    0.001 if metric in ("recall", "warning_rate") else 0
                ):
                    raise ValueError(
                        f"Reproduction mismatch: {dataset}/{arm}/{metric}"
                    )

            if abs(old["auc"][arm] - new["auc"][arm]) > 0.001:
                raise ValueError(f"AUC mismatch: {dataset}/{arm}")

    for arm in ("control", "mixture"):
        reference = expected["cutoffs"]["0.1%"][arm]["cutoff"]
        measured = actual["cutoffs"]["0.1%"][arm]["cutoff"]
        if abs(reference - measured) > 0.00001:
            raise ValueError(f"Threshold mismatch: {arm}")

    receipt = {
        "status": "PASS",
        "split_sha256": actual["split_sha256"],
        "results": comparisons,
        "note": "Reproduction from DVC-processed inputs and historical raw-source verification receipts."
    }
    path = output_dir / "aggregate-receipt.json"
    path.write_text(json.dumps(receipt, indent=2))

    print(json.dumps(receipt, indent=2))
    print("PASS: C.8 reproduction completed", flush=True)

def main():
    python = bootstrap()
    if Path(sys.executable).resolve() != python.resolve():
        run(python, __file__, *sys.argv[1:])
        return

    pull_data()
    restore_bundle("c8-metadata")
    restore_bundle("c8-runtime")
    restore_inputs()
    verify_inputs()
    if "--preflight" in sys.argv[1:]:
        from url_explain.phase_c8_experiment import gate, verified_plans
        gate()
        verified_plans()
        print("PASS: C8 fresh-checkout preflight", flush=True)
        return
    reproduce()

if __name__ == "__main__":
    main()
