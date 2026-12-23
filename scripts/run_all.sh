#!/usr/bin/env bash
#SBATCH --job-name=mocs
#SBATCH --output=logs/run_all.out
#SBATCH --error=logs/run_all.err
#
# Every scenario, one after another: train, decode, diagnose, evaluate; then one table and two archives.
#
#   bash scripts/run_all.sh                        on a workstation
#   mkdir -p logs && sbatch scripts/run_all.sh     on a cluster; add --gpus, --time and --account
#   SMOKE=1 bash scripts/run_all.sh                execution check on a CPU with COCO8, a few minutes
#
#   tail -f logs/run_all.out logs/run_all.err      the chain (on a cluster)
#   tail -f logs/crowdhuman_mocs_s0.out            one run, its .err beside it
#
# A finished run is skipped, so the same command resumes an interrupted chain. Results:
#
#   outputs/summary.md          means over seeds and paired intervals
#   outputs/mocs_minimal.zip    metrics, diagnostics, recipes and training curves
#   outputs/mocs_full.zip       the same with checkpoints, predictions and logs

set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}" || exit 1

# ---- settings, all of them overridable from the environment ----
DATASETS=${DATASETS:-"crowdhuman coco"}
RECIPES=${RECIPES:-"control astar_full asharp_full mocs mocs_strict astar_full2 mocs2"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
DEVICE=${DEVICE:-0}
EXTRA=${EXTRA:-}                                           # more trainer settings, e.g. "workers=16 cache=ram"
PYTHON=${PYTHON:-python}
COCO_ROOT=${COCO_ROOT:-datasets/coco}                      # holds annotations/ and images/val2017
CROWDHUMAN_ROOT=${CROWDHUMAN_ROOT:-datasets/crowdhuman}    # output of: python -m mocs convert crowdhuman
if [ "${SMOKE:-0}" = 1 ]; then
  DATASETS=smoke RECIPES="control astar_full mocs mocs2" SEEDS="0 1" DEVICE=cpu
fi

say() { printf '%s  %s\n' "$(date '+%F %T')" "$*"; }

one_run() {  # dataset recipe seed
  local folder=runs/$1/$2_s$3 truth
  local where=() metrics=()
  case $1 in
    coco) truth=$COCO_ROOT/annotations/instances_val2017.json; where=(--images "$COCO_ROOT/images/val2017") ;;
    crowdhuman) truth=$CROWDHUMAN_ROOT/annotations/val.json; metrics=(--pedestrian) ;;
    smoke) truth=outputs/coco8.json; $PYTHON -m mocs convert yolo --source coco8.yaml --output $truth || return ;;
    *) echo "unknown dataset $1" >&2; return 1 ;;
  esac
  $PYTHON -m mocs train --config "configs/data/$1.yaml" "configs/recipe/$2.yaml" --seed "$3" \
    --set name="$2_s$3" exist_ok=true device="$DEVICE" $EXTRA &&
  $PYTHON -m mocs predict --weights "$folder/weights/best.pt" --annotations "$truth" "${where[@]}" \
    --output "$folder/predictions.json" --device "$DEVICE" &&
  $PYTHON -m mocs diagnose --predictions "$folder/predictions.json" --annotations "$truth" \
    --output "$folder/diagnostics.json" &&
  $PYTHON -m mocs evaluate --predictions "$folder/predictions.json" --annotations "$truth" "${metrics[@]}" \
    --output "$folder/metrics.json"
}

mkdir -p logs outputs
failed=0
for dataset in $DATASETS; do
  for seed in $SEEDS; do
    for recipe in $RECIPES; do
      name=${dataset}_${recipe}_s$seed
      if [ -f "runs/$dataset/${recipe}_s$seed/metrics.json" ]; then
        say "skip   $name (finished)"
        continue
      fi
      say "start  $name"
      if one_run "$dataset" "$recipe" "$seed" >"logs/$name.out" 2>"logs/$name.err"; then
        say "done   $name  $(tr -d '\n ' <"runs/$dataset/${recipe}_s$seed/metrics.json")"
      else
        failed=$((failed + 1))
        say "FAILED $name, see logs/$name.err"
      fi
    done
  done
done
$PYTHON scripts/collect.py --runs runs --datasets $DATASETS --output outputs
say "finished with $failed failed runs"
exit $((failed > 0))
