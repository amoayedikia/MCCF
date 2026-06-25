#!/usr/bin/env bash
# Run MCCF on UR-FUNNY across 5 seeds with the v1 config, then aggregate.
# Each seed writes its own results/mccf_urfunny_seed_<N>/ tree.
#
# Run from the repo root (~/mccf_modules_1_to_8):
#     bash run_seed_sweep_urfunny.sh
#
# Recommended: launch inside tmux. Combine with watch_and_shutdown_urfunny.sh
# to auto-shutdown the VM on completion.

set -euo pipefail

BASE_CONFIG="configs/trainer_urfunny.yaml"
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

for seed in "${SEEDS[@]}"; do
    cfg="configs/trainer_urfunny_seed${seed}.yaml"
    out_dir="${RESULTS_DIR}/mccf_urfunny_seed_${seed}"
    exp_name="mccf_urfunny_seed_${seed}"
    log="${LOGS_DIR}/urfunny_seed_${seed}.log"

    if [[ -f "${out_dir}/summary.json" ]]; then
        echo "[sweep] seed ${seed}: summary.json already exists, skipping"
        continue
    fi

    echo "[sweep] === seed ${seed} ==="
    python - <<PY
import re, pathlib
src = pathlib.Path("$BASE_CONFIG").read_text()
src = re.sub(r"^  seed:\s*\d+", f"  seed: $seed", src, count=1, flags=re.M)
src = re.sub(r"^  name:\s*mccf_urfunny_seed_\d+",
             f"  name: $exp_name", src, count=1, flags=re.M)
src = re.sub(r"^  output_dir:\s*results/mccf_urfunny[^\s]*",
             f"  output_dir: $out_dir", src, count=1, flags=re.M)
pathlib.Path("$cfg").write_text(src)
print(f"[sweep] wrote $cfg")
PY

    python -u scripts/train_mccf.py "$cfg" 2>&1 | tee "$log"
done

echo "[sweep] aggregating across seeds..."
python aggregate_seeds.py \
    --results-dir "$RESULTS_DIR" \
    --pattern "mccf_urfunny_seed_*" \
    --out "${RESULTS_DIR}/aggregate_urfunny.json"

echo "[sweep] done. See ${RESULTS_DIR}/aggregate_urfunny.json"
