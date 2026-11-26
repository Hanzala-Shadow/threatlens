#!/usr/bin/env bash
# Run only inside an authorized private compute environment with DVC access.
# The output directory retains private messages, model weights and row scores.
set -euo pipefail

if [ "$#" -ne 1 ]; then
  echo "Usage: bash message/deliverable1_run.sh /private/new/output-directory" >&2
  exit 2
fi
repo_root="$(git rev-parse --show-toplevel)"
source_commit="b0b4e7a6c3d2e9760cf17668f7630bd3bf76b595"
run_root="$1"
if [ -e "$run_root" ]; then
  echo "Refusing to overwrite an existing output directory" >&2
  exit 2
fi
if ! git merge-base --is-ancestor "b57613ff778bba47f05797143e879d97b484672f" HEAD; then
  echo "Check out feature/message-image at or after the frozen source commit" >&2
  exit 2
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
  echo "The source checkout has tracked modifications" >&2
  exit 2
fi
command -v python3.11 >/dev/null || {
  echo "Python 3.11 is required" >&2
  exit 2
}

mkdir -p "$run_root"
run_root="$(cd "$run_root" && pwd)"
git clone --quiet --no-hardlinks "$repo_root" "$run_root/source"
cd "$run_root/source"
git checkout --quiet --detach "$source_commit"
cp "$repo_root/data/coverage-0.12.0.dvc" data/coverage-0.12.0.dvc
cp "$repo_root/data/english-external-0.12.0.dvc" data/english-external-0.12.0.dvc

python3.11 -m venv .venv
"$PWD/.venv/bin/python" -m pip install --disable-pip-version-check -r message/requirements-semantic.lock
"$PWD/.venv/bin/dvc" pull data/coverage-0.12.0.dvc
"$PWD/.venv/bin/dvc" pull artifacts/multilingual-encoder.dvc
"$PWD/.venv/bin/python" - <<'PY'
import torch

if not torch.cuda.is_available():
    raise RuntimeError("The original candidate comparison requires a CUDA GPU")
PY

# Pull only the DVC directories pinned as protected references by the snapshot.
"$PWD/.venv/bin/python" - <<'PY'
import json
import subprocess
from pathlib import Path

manifest = json.loads(Path("data/coverage-0.12.0/splits/manifest.json").read_text())
pointers = set()
for reference in manifest["evaluation_references"]:
    parts = Path(reference).parts
    if len(parts) < 3 or parts[0] != "data":
        raise ValueError(f"Unexpected protected reference path: {reference}")
    pointer = Path("data") / f"{parts[1]}.dvc"
    if not pointer.is_file():
        raise ValueError(f"Missing DVC pointer for protected reference: {reference}")
    pointers.add(str(pointer))
subprocess.run([".venv/bin/dvc", "pull", *sorted(pointers)], check=True)
PY

"$PWD/.venv/bin/python" "$repo_root/message/deliverable1_preflight.py" \
  --data data/coverage-0.12.0 \
  --expected-dataset 545d4ec4a272b022268fb95474a5d78d92f7b8cc60de746e5f961942d331549d \
  --expected-split-manifest 8a00d8bba049ac92d3fb770da5973d5d5dd12ecf970e1ff7f2f2dfadce0d0b0b \
  > "$run_root/preflight.json"

"$PWD/.venv/bin/python" -m message.train --broader \
  --data data/coverage-0.12.0 \
  --encoder artifacts/multilingual-encoder \
  --output "$run_root/model-rerun" \
  --version message-0.12.0 \
  > "$run_root/training-console.json"

"$PWD/.venv/bin/python" "$repo_root/message/deliverable1_compare.py" \
  --actual-report "$run_root/model-rerun/metrics.json" \
  --actual-model "$run_root/model-rerun/manifest.json" \
  --expected-report "$repo_root/message/reports/repair-0.12.0-training.json" \
  --expected-model "$repo_root/message/reports/repair-0.12.0-model.json" \
  > "$run_root/aggregate-comparison.json"
cat "$run_root/aggregate-comparison.json"
