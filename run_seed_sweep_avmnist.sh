#!/usr/bin/env bash
# Run MCCF on AVMNIST across 5 seeds with the run-4 (v3) config, then
# aggregate. Each seed writes its own results/mccf_avmnist_seed_<N>/ tree.
#
# Run from the repo root (~/mccf_modules_1_to_8):
#     bash run_seed_sweep_avmnist.sh
#
# Expects:
#   * configs/trainer_avmnist.yaml         -- the v3 baseline config (seed 42)
#   * scripts/train_mccf.py
#   * aggregate_seeds.py (writes results/aggregate_avmnist.json)
#   * The env hook .../activate.d/torch_nvidia_libs.sh that sets LD_LIBRARY_PATH

set -euo pipefail

BASE_CONFIG="configs/trainer_avmnist.yaml"
RESULTS_DIR="results"
LOGS_DIR="logs"
SEEDS=(0 1 2 3 4)

if [[ ! -f "$BASE_CONFIG" ]]; then
    echo "ERROR: $BASE_CONFIG not found. Run from repo root." >&2
    exit 1
fi
if [[ -z "${PYTHONPATH:-}" ]]; then
    export PYTHONPATH=$HOME/mccf_modules_1_to_8
fi

mkdir -p "$LOGS_DIR" "$RESULTS_DIR"

# ----- per-seed generation + training -----
for seed in "${SEEDS[@]}"; do
    cfg="configs/trainer_avmnist_seed${seed}.yaml"
    out_dir="${RESULTS_DIR}/mccf_avmnist_seed_${seed}"
    exp_name="mccf_avmnist_seed_${seed}"
    log="${LOGS_DIR}/avmnist_seed_${seed}.log"

    # Skip if the seed already has a complete summary.json (idempotent restart)
    if [[ -f "${out_dir}/summary.json" ]]; then
        echo "[sweep] seed ${seed}: summary.json already exists, skipping"
        continue
    fi

    echo "[sweep] === seed ${seed} ==="
    python - <<PY
import re, pathlib
src = pathlib.Path("$BASE_CONFIG").read_text()
src = re.sub(r"^  seed:\s*\d+", f"  seed: $seed", src, count=1, flags=re.M)
src = re.sub(r"^  name:\s*mccf_avmnist_seed_\d+",
             f"  name: $exp_name", src, count=1, flags=re.M)
src = re.sub(r"^  output_dir:\s*results/mccf_avmnist[^\s]*",
             f"  output_dir: $out_dir", src, count=1, flags=re.M)
pathlib.Path("$cfg").write_text(src)
print(f"[sweep] wrote $cfg")
PY

    # Run training with unbuffered stdout so logs are live.
    python -u scripts/train_mccf.py "$cfg" 2>&1 | tee "$log"
done

# ----- aggregation -----
echo "[sweep] aggregating across seeds..."
python aggregate_seeds.py \
    --results-dir "$RESULTS_DIR" \
    --pattern "mccf_avmnist_seed_*" \
    --out "${RESULTS_DIR}/aggregate_avmnist.json"

echo "[sweep] done. See ${RESULTS_DIR}/aggregate_avmnist.json"
