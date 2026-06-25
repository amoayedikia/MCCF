#!/usr/bin/env bash
# watch_and_shutdown_urfunny.sh
# Poll the UR-FUNNY results directory for sweep completion, run aggregation,
# then sudo-shutdown the VM. Runs in its own tmux session, independent of
# the sweep process.

set -euo pipefail

SWEEP_DIR="${SWEEP_DIR:-$HOME/mccf_modules_1_to_8}"
SEED_GLOB="${SEED_GLOB:-mccf_urfunny_seed_*}"
N_SEEDS="${N_SEEDS:-5}"
AGGREGATE="${AGGREGATE:-results/aggregate_urfunny.json}"
POLL_SECS="${POLL_SECS:-120}"

cd "$SWEEP_DIR"
echo "[watcher] $(date -Is)  starting; sweep_dir=$SWEEP_DIR seeds=$N_SEEDS poll=${POLL_SECS}s"

while true; do
    n_done=$(ls -1 results/${SEED_GLOB}/summary.json 2>/dev/null | wc -l || true)
    if (( n_done >= N_SEEDS )); then
        echo "[watcher] $(date -Is)  all $N_SEEDS seeds complete, aggregating..."
        break
    fi
    echo "[watcher] $(date -Is)  ${n_done}/${N_SEEDS} seeds done, sleeping ${POLL_SECS}s"
    sleep "$POLL_SECS"
done

if [[ -z "${PYTHONPATH:-}" ]]; then
    export PYTHONPATH="$SWEEP_DIR"
fi
python aggregate_seeds.py \
    --results-dir results \
    --pattern "$SEED_GLOB" \
    --out "$AGGREGATE"

echo "[watcher] $(date -Is)  aggregation done -> $AGGREGATE"
echo "[watcher] shutting down VM in 60s -- ctrl-c to abort"
sleep 60
sudo shutdown -h now
