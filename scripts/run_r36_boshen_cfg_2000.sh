#!/usr/bin/env bash
# Run from the cloud checkout with its splendor environment and Node 24.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/miniforge3/envs/splendor/bin:$HOME/.nvm/versions/node/v24.21.0/bin:$PATH"
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$PWD/runtime/torchinductor_cache}"
out=runtime/formal/r36_boshen_cfg_fp16_2000pairs
mkdir -p "$out"
if [[ $# == 0 ]]; then
    exec >>"$out/run.log" 2>&1
elif [[ $# != 1 || $1 != --prepare-only ]]; then
    echo "Usage: bash $0 [--prepare-only]" >&2
    exit 2
fi
node --version
python -u - "$out" "${1:-}" <<'PY'
import json
import subprocess
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from splendor.evaluation import FixedEvaluationConfig, _fixed_evaluation_manifest

root = Path(sys.argv[1])
template = Path("configs/kirameki/pool_boshen_s800n1_2000pairs.json")
base = json.loads(template.read_text())
# Match the completed R36 FP16 S800N1 panel, using its first 2,000 paired seeds.
base["policy_a"]["inference"].update(precision="float16", batch_buckets=[64, 128, 256, 512, 768])
base["policy_b"]["kirameki"].update(
    active_games=1024, local_max_batch_size=768, kirameki_precision="float16"
)
base.update(pairs=2000, seed_start=2026122100, progress_every=50, summary_every=200)
panels = {
    "C": ("native", 4, 0.3, 1.0),
    "F": ("native_chance", 1, 0.3, 1.0),
    "G": ("native", 1, 0.2, 1.5),
}
for label, (backend, worlds, fpu, cpuct) in panels.items():
    raw = deepcopy(base)
    a = raw["policy_a"]
    a.update(name=f"r36_{label}_{backend}_s{800//worlds}n{worlds}", search_backend=backend)
    a["search_config"].update(simulations=800, determinizations=worlds,
                              fpu_reduction=fpu, c_puct=cpuct)
    config = FixedEvaluationConfig.from_dict(raw)
    _fixed_evaluation_manifest(config)
    folder = root / label
    folder.mkdir(exist_ok=True)
    path = folder / "config.json"
    if path.exists():
        if json.loads(path.read_text()) != raw:
            raise SystemExit(f"Configuration changed: {path}")
    else:
        path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n")
    print(label, a["name"], a["search_config"], path)

if sys.argv[2] == "--prepare-only":
    sys.exit(0)
for label in panels:
    folder = root / label
    summary = folder / "summary.json"
    if summary.exists() and json.loads(summary.read_text())["passed"]:
        print(label, "already completed")
        continue
    command = [sys.executable, "-u", "-m", "splendor.evaluation",
               "--config", str(folder / "config.json"), "--output", str(summary), "--resume"]
    print(datetime.now().isoformat(), label, command)
    subprocess.run(command, check=True)
print(datetime.now().isoformat(), "All panels completed")
PY
