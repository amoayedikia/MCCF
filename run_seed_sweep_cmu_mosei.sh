#!/usr/bin/env bash
# Run MCCF on CMU-MOSEI across 5 seeds with the v1 config, then aggregate.
# Each seed writes its own results/mccf_cmu_mosei_seed_<N>/ tree.
#
# Run from the repo root (~/mccf_modules_1_to_8):
#     bash run_seed_sweep_cmu_mosei.sh
#
# Recommended: launch inside tmux. The MOSEI sweep is the longest of the
# four benchmarks (handoff section 5.2 step 6 estimates 4-6 h per seed x 5
# seeds = 25-30 h total).
#
# Expects:
#   * configs/trainer_cmu_mosei.yaml      -- the v1 baseline config (seed 42)
#   * scripts/train_mccf.py
#   * aggregate_seeds.py (argparse-based -- writes results/aggregate_cmu_mosei.json)
#   * The env hook .../activate.d/torch_nvidia_libs.sh that sets LD_LIBRARY_PATH

set -euo pipefail

BASE_CONFIG="configs/trainer_cmu_mosei.yaml"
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
    cfg="configs/trainer_cmu_mosei_seed${seed}.yaml"
    out_dir="${RESULTS_DIR}/mccf_cmu_mosei_seed_${seed}"
    exp_name="mccf_cmu_mosei_seed_${seed}"
    log="${LOGS_DIR}/cmu_mosei_seed_${seed}.log"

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
src = re.sub(r"^  name:\s*mccf_cmu_mosei_seed_\d+",
             f"  name: $exp_name", src, count=1, flags=re.M)
src = re.sub(r"^  output_dir:\s*results/mccf_cmu_mosei[^\s]*",
             f"  output_dir: $out_dir", src, count=1, flags=re.M)
pathlib.Path("$cfg").write_text(src)
print(f"[sweep] wrote $cfg")
PY

    # Unbuffered stdout so tee logs are live (handoff section 4.4 footgun).
    python -u scripts/train_mccf.py "$cfg" 2>&1 | tee "$log"
done

# ----- aggregation -----
echo "[sweep] aggregating across seeds..."
python aggregate_seeds.py \
    --results-dir "$RESULTS_DIR" \
    --pattern "mccf_cmu_mosei_seed_*" \
    --out "${RESULTS_DIR}/aggregate_cmu_mosei.json"

echo "[sweep] done. See ${RESULTS_DIR}/aggregate_cmu_mosei.json"
