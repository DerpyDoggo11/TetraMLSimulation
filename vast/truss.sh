#!/usr/bin/env bash
# Whole branched-truss experiment on one rented box: check -> bench -> train star + snake -> full-physics report.
#   bash vast/truss.sh                       # defaults below
#   HOURS=3 TASKS=crawl bash vast/truss.sh   # cheaper first look
# Safe to re-run: training resumes from runs/<name>/policy_latest.params.
set -euo pipefail
cd "$(dirname "$0")/.."
source vast/env-vast.sh

HOURS="${HOURS:-6}"            # max training hours PER ROBOT (hard cost cap, checked at each evaluation)
STEPS="${STEPS:-60000000}"     # control steps per robot
TASKS="${TASKS:-crawl,push,carry}"
ROBOTS="${ROBOTS:-star-4x2 snake-12}"
EPISODES="${EPISODES:-48}"     # full-physics test episodes per task per robot (a third each on slippery, medium, grippy floors)
TAG="${TAG:-truss}"
mkdir -p runs
bash vast/save.sh --check || echo "WARNING: cannot push to GitHub, results will stay on this box. See TRUSS.md step 1"
trap 'TAG="$TAG" bash vast/save.sh || echo "PUSH FAILED: results are only on this box"' EXIT

[ -f runs/.truss_check_ok ] || { python truss_eval.py --check && python truss_train.py --check && touch runs/.truss_check_ok; }

if [ -z "${ENVS:-}" ]; then
  python truss_train.py --bench --steps "$STEPS" | tee runs/truss_bench.log
  ENVS="$(sed -n 's/^BEST_ENVS=//p' runs/truss_bench.log)"
fi
[ "${ENVS:-0}" -gt 0 ] || { echo "benchmark failed; set ENVS=1024 by hand"; exit 1; }
echo "using $ENVS parallel robots"

GPUS="$(nvidia-smi --list-gpus | wc -l)"
outs=(); pids=(); i=0
for r in $ROBOTS; do
  out="runs/$TAG-$r"; outs+=("$out"); mkdir -p "$out"
  cmd=(python truss_train.py --robot "$r" --tasks "$TASKS" --steps "$STEPS" --envs "$ENVS" --max-hours "$HOURS" --out "$out")
  if [ "$GPUS" -gt 1 ]; then
    CUDA_VISIBLE_DEVICES=$((i % GPUS)) "${cmd[@]}" >>"$out/train.log" 2>&1 & pids+=($!)
    [ $(((i + 1) % GPUS)) -ne 0 ] || { for p in "${pids[@]}"; do wait "$p"; done; pids=(); }
  else
    CUDA_VISIBLE_DEVICES=0 "${cmd[@]}" 2>&1 | tee -a "$out/train.log"
  fi
  i=$((i + 1))
done
for p in ${pids[@]+"${pids[@]}"}; do wait "$p"; done

CUDA_VISIBLE_DEVICES=0 python truss_eval.py "${outs[@]}" --episodes "$EPISODES" --out "runs/$TAG-report.json" | tee "runs/$TAG-report.txt"
for o in "${outs[@]}"; do python truss_eval.py "$o" --video "$o/demo.mp4" || echo "video failed for $o (report is unaffected)"; done
echo "DONE. Copy runs/ home, then DESTROY the instance: it bills until destroyed."
