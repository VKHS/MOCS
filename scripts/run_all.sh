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
#   SYNTHETIC=1 bash scripts/run_all.sh            the same on rendered crowds, without any download, and checked at the end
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
[ "${SMOKE:-0}" = 1 ] && DATASETS=${DATASETS:-smoke}
[ "${SYNTHETIC:-0}" = 1 ] && DATASETS=${DATASETS:-synthetic}
case ${DATASETS:-} in
  smoke | synthetic) RECIPES=${RECIPES:-"control astar_full mocs mocs2"} SEEDS=${SEEDS:-"0 1"} DEVICE=${DEVICE:-cpu} ;;
esac
DATASETS=${DATASETS:-"crowdhuman coco"}
RECIPES=${RECIPES:-"control astar_full asharp_full mocs mocs_strict astar_full2 mocs2"}
SEEDS=${SEEDS:-"0 1 2 3 4"}
DEVICE=${DEVICE:-0}
EXTRA=${EXTRA:-}                                           # more trainer settings, e.g. "workers=16 cache=ram"
PYTHON=${PYTHON:-python}
COCO_ROOT=${COCO_ROOT:-datasets/coco}                      # holds annotations/ and images/val2017
CROWDHUMAN_ROOT=${CROWDHUMAN_ROOT:-datasets/crowdhuman}    # output of: python -m mocs convert crowdhuman
SYNTHETIC_SIZE=${SYNTHETIC_SIZE:-192}                      # side of the rendered images
SYNTHETIC_RENDER=${SYNTHETIC_RENDER:-}                     # more settings of: python -m mocs synthesize
SYNTHETIC_BASE=${SYNTHETIC_BASE:-}                         # more trainer settings of the base detector on them

say() { printf '%s  %s\n' "$(date '+%F %T')" "$*"; }

prepare() {  # dataset: what has to exist before its first run
  case $1 in
    smoke) $PYTHON -m mocs convert yolo --source coco8.yaml --output outputs/coco8.json ;;
    synthetic)
      $PYTHON -m mocs synthesize --output datasets/synthetic --size "$SYNTHETIC_SIZE" $SYNTHETIC_RENDER || return
      [ -f runs/synthetic/base.pt ] && return
      $PYTHON -m mocs train --config configs/data/synthetic_base.yaml configs/recipe/control.yaml --seed 0 \
        --set name=base exist_ok=true device="$DEVICE" imgsz="$SYNTHETIC_SIZE" $SYNTHETIC_BASE &&
      cp runs/synthetic/base/weights/last.pt runs/synthetic/base.pt ;;
  esac
}

one_run() {  # dataset recipe seed
  local folder=runs/$1/$2_s$3 truth
  local where=() metrics=() fixed=()
  case $1 in
    coco) truth=$COCO_ROOT/annotations/instances_val2017.json; where=(--images "$COCO_ROOT/images/val2017") ;;
    crowdhuman) truth=$CROWDHUMAN_ROOT/annotations/val.json; metrics=(--pedestrian) ;;
    smoke) truth=outputs/coco8.json ;;
    synthetic)
      truth=datasets/synthetic/annotations/val.json where=(--imgsz "$SYNTHETIC_SIZE") metrics=(--pedestrian)
      fixed=(imgsz="$SYNTHETIC_SIZE") ;;
    *) echo "unknown dataset $1" >&2; return 1 ;;
  esac
  $PYTHON -m mocs train --config "configs/data/$1.yaml" "configs/recipe/$2.yaml" --seed "$3" \
    --set name="$2_s$3" exist_ok=true device="$DEVICE" "${fixed[@]}" $EXTRA &&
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
  if [ "$dataset" = smoke ] || [ "$dataset" = synthetic ]; then
    say "start  ${dataset}_prepare"
    if ! prepare "$dataset" >"logs/${dataset}_prepare.out" 2>"logs/${dataset}_prepare.err"; then
      failed=$((failed + 1))
      say "FAILED ${dataset}_prepare, see logs/${dataset}_prepare.err"
      continue
    fi
    say "done   ${dataset}_prepare"
  fi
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
if [[ " $DATASETS " == *" synthetic "* ]]; then
  $PYTHON validation/synthetic/check_job.py . --recipes $RECIPES --seeds $SEEDS || failed=$((failed + 1))
fi
say "finished with $failed failed runs"
exit $((failed > 0))
