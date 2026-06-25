#!/usr/bin/env bash
# Run MCCF on the synthetic dataset across 5 seeds, then aggregate.
# Each seed writes its own results/mccf_synthetic_seed_<N>/ tree.
#
# Run from the repo root:
#     bash run_seed_sweep.sh
#
# The synthetic experiment is the controlled validation reported in
# paper1-v2.tex Section "Synthetic Validation" -- it isolates the
# Mondrian per-subset calibration contribution from confounders that
# arise on real benchmarks.
#
# Expects:
#   * configs/trainer_synthetic.yaml       -- the synthetic baseline config
#   * scripts/train_mccf.py
#   * aggregate_seeds.py                   -- argparse-based, dataset-agnostic

set -euo pipefail

BASE_CONFIG="configs/trainer_synthetic.yaml"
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
    cfg="configs/trainer_synthetic_seed${seed}.yaml"
    out_dir="${RESULTS_DIR}/mccf_synthetic_seed_${seed}"
    exp_name="mccf_synthetic_seed_${seed}"
    log="${LOGS_DIR}/synthetic_seed_${seed}.log"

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
src = re.sub(r"^  name:\s*mccf_synthetic_seed_\d+",
             f"  name: $exp_name", src, count=1, flags=re.M)
src = re.sub(r"^  output_dir:\s*results/mccf_synthetic[^\s]*",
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
    --pattern "mccf_synthetic_seed_*" \
    --out "${RESULTS_DIR}/aggregate_synthetic.json"

echo "[sweep] done. See ${RESULTS_DIR}/aggregate_synthetic.json"
