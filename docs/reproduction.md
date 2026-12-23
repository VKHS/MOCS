# Reproduction

[Documentation index](README.md) · before: [Reported results](results.md) · next: [Verification](verification.md)

- [Environment](#environment)
- [A first run in two minutes](#a-first-run-in-two-minutes)
- [Datasets](#datasets)
- [One recipe, step by step](#one-recipe-step-by-step)
- [The whole study in one script](#the-whole-study-in-one-script)
- [Which command for which table](#which-command-for-which-table)
- [Reading the outputs](#reading-the-outputs)

## Environment

```bash
git clone https://github.com/VKHS/MOCS.git
cd MOCS
python -m venv .venv && . .venv/bin/activate
pip install -e ".[train,figures,dev]"
```

Python 3.10 or newer. The core needs numpy, scipy and PyYAML; `train` adds PyTorch, torchvision, Ultralytics 8.4 and pycocotools; `figures` adds matplotlib; `dev` adds pytest and ruff. [`requirements.txt`](../requirements.txt) lists the exact versions used for the reports in `validation/`. A C++ compiler is optional and makes labelling faster.

Check the installation:

```bash
python -m mocs verify                    # the paper's instances and enumerations, about a minute
python validation/synthetic/verify.py    # stored scenes against an independent solution, a second
python -m pytest                         # unit and integration tests, about four minutes on a CPU
```

## A first run in two minutes

```bash
SMOKE=1 bash scripts/run_all.sh
```

trains the control, $`A^*_{\mathrm{full}}`$, MOCS and MOCS-2 for one epoch each on the eight images of COCO8, on a CPU, with two seeds, then decodes, evaluates and diagnoses every checkpoint and writes the summary. It checks that the chain executes on your machine. The numbers of such a run carry no information about accuracy.

Without a network, or to have every number checked as well, run the chain on rendered crowds:

```bash
SYNTHETIC=1 bash scripts/run_all.sh
```

This renders 128 training and 24 validation images, trains a base detector from random weights, fine-tunes the same four recipes from it with two seeds, and ends with [`check_job.py`](../validation/synthetic/check_job.py), which computes the metrics, the diagnostics and the table again from the annotation and prediction files. It takes about eight minutes on two cores. [Synthetic artifact test](../validation/synthetic/README.md#synthetic-job) describes the checks.

## Datasets

| Dataset | Preparation | Layout expected at the source |
|---|---|---|
| COCO | the host downloads it on first use of `coco.yaml` | for evaluation: `annotations/instances_val2017.json`, `images/val2017/` |
| CrowdHuman | `python -m mocs convert crowdhuman --source CrowdHuman --output datasets/crowdhuman --boxes full` | `annotation_train.odgt`, `annotation_val.odgt`, `Images/` |
| CrowdPose | `python -m mocs convert crowdpose --source CrowdPose --output datasets/crowdpose` | `json/crowdpose_trainval.json`, `json/crowdpose_test.json`, `images/` |
| MOT20 | `python -m mocs convert mot20 --source MOT20 --output datasets/mot20_01 --held-out MOT20-01` | `train/MOT20-0x/{gt,img1,seqinfo.ini}` |
| any YOLO dataset | `python -m mocs convert yolo --source data.yaml --output annotations.json` | the dataset YAML of the host |
| rendered crowds | `python -m mocs synthesize --output datasets/synthetic` | none; `--train`, `--val`, `--size` and `--seed` choose the set |

A converter writes text labels for the trainer, `annotations/<split>.json` in COCO format for the evaluators, `data.yaml`, and links to the images. Ignore regions appear in the annotation file with `iscrowd = 1` and not in the labels.

- *CrowdHuman*: `--boxes full`, `visible` or `head`. Boxes tagged as masks and persons marked `ignore` become ignore regions.
- *CrowdPose*: 14 joints. The dataset YAML carries the evaluator's joint constants, so training and evaluation use the same OKS.
- *MOT20*: leaves one training sequence out. Every fifth frame is used; distractors and pedestrians below 25% visibility become ignore regions.

Please obtain the datasets from their owners and follow their terms.

## One recipe, step by step

```bash
# train: a data file, a recipe file, then single settings
python -m mocs train --config configs/data/crowdhuman.yaml configs/recipe/mocs.yaml \
    --seed 0 --set name=mocs_s0 device=0

run=runs/crowdhuman/mocs_s0
truth=datasets/crowdhuman/annotations/val.json

# decode the end-to-end head over the validation images
python -m mocs predict --weights $run/weights/best.pt --annotations $truth \
    --output $run/predictions.json --device 0

# AP under both matchers, MR^-2 and JI
python -m mocs evaluate --predictions $run/predictions.json --annotations $truth --pedestrian

# accounting, headroom, deficit, wedge share
python -m mocs diagnose --predictions $run/predictions.json --annotations $truth

# a stock checkpoint that loads without this package (one hypothesis per anchor)
python -m mocs export $run/weights/best.pt mocs_released.pt
```

`--set` passes any setting of the host trainer, `--mocs` any field of the recipe. Configuration files merge from left to right and the command line comes last.

Several GPUs: `--set device=0,1,2,3`. The recipe reaches the worker processes by itself. The batch size of the configuration is the total over GPUs, and every worker keeps its own level memory.

## The whole study in one script

[`scripts/run_all.sh`](../scripts/run_all.sh) chains every scenario: for each dataset, seed and recipe it trains, decodes, diagnoses and evaluates, and at the end it collects one table and two archives.

```bash
bash scripts/run_all.sh                                  # workstation
mkdir -p logs && sbatch --gpus=1 scripts/run_all.sh      # cluster; add --account and --time
```

| Variable | Default | Meaning |
|---|---|---|
| `DATASETS` | `crowdhuman coco` | any file name in `configs/data` that the script knows how to evaluate |
| `RECIPES` | `control astar_full asharp_full mocs mocs_strict astar_full2 mocs2` | file names in `configs/recipe` |
| `SEEDS` | `0 1 2 3 4` | paired seeds |
| `DEVICE` | `0` | passed to the trainer |
| `EXTRA` | empty | further trainer settings, for example `workers=16 cache=ram` |
| `COCO_ROOT`, `CROWDHUMAN_ROOT` | `datasets/coco`, `datasets/crowdhuman` | where the evaluation reads annotations |
| `SYNTHETIC_SIZE`, `SYNTHETIC_RENDER`, `SYNTHETIC_BASE` | `192`, empty, empty | synthetic job only: side of the images, further settings of `synthesize`, further trainer settings of the base detector |

A finished run is skipped. So the same command resumes an interrupted chain, a job that hits its time limit is simply submitted again, and subsets can run on different GPUs:

```bash
SEEDS="0 1" DEVICE=0 bash scripts/run_all.sh &
SEEDS="2 3" DEVICE=1 bash scripts/run_all.sh &
```

**Monitoring.** On a cluster the chain writes `logs/run_all.out` and `logs/run_all.err`. Every run has its own pair:

```bash
tail -f logs/run_all.out logs/run_all.err
tail -f logs/crowdhuman_mocs_s0.out
```

**Results.** In `outputs/`:

| File | Contents |
|---|---|
| `summary.md`, `summary.csv` | means over seeds, paired differences to the controls with 95% intervals |
| `mocs_minimal.zip` | metrics, diagnostics, recipes, target statistics and training curves of every run |
| `mocs_full.zip` | the same with checkpoints, predictions and logs |

## Which command for which table

| Paper | Command |
|---|---|
| Table 2, YOLO26-n | `run_all.sh` with its defaults |
| Table 2, profile AP50 | `RECIPES=mocs_ap50 DATASETS=crowdhuman bash scripts/run_all.sh` |
| Tables 2 and S14, larger scales | `--set model=yolo26l.pt name=l_mocs_s0` |
| Table 3, keypoints | `configs/data/coco_pose.yaml` or `crowdpose.yaml` with any recipe |
| Table 3, masks | `configs/data/coco_segment.yaml` with any recipe |
| Table 4, chain | recipes `control`, `ladder`, `astar`, `sstar`, `projection`, then `projection` with `--mocs union=true`, `regress_carriers=true`, `sorting=pooled memory=0`, `hinge_weight=1`, `memory=8`, `gamma=0.1` added one after another; the rows "insertion partners" and "sampled pairs" use parts that MOCS replaces and have no switch here |
| Table 5 | `astar_full`, `mocs`, `astar_full2`, `mocs2` |
| Table S17, sensitivity | `--mocs sort_weight=…`, `gamma=…`, `memory=…`, `background_ratio=…` |
| Table S18, routing | `--mocs second=unassigned` or `second=nearest`; `astar_full2_ref` |
| Table S23, generators | `--mocs target=greedy`, `step_deviation`, `lp_order`, `projection` |
| Table S26, stage D | [Stage D](hosts.md#stage-d-a-teacher-that-sees-more) |
| Table S19, accounting | `python -m mocs diagnose --search` on a prediction file |
| Table S20, census | `python -m mocs census` on an annotation file |

D-FINE, DEIM, DINO, DDQ and Deformable DETR train in their own repositories with [`DecoderCriterion`](hosts.md#decoder-based-detectors).

## Reading the outputs

- `runs/<dataset>/<recipe>_s<seed>/results.csv` is the host's log. Its validation uses the end-to-end path.
- `mocs_targets.csv` beside it counts what the target construction did in every epoch, see [Implementation](implementation.md#what-a-training-run-writes).
- Compare recipes through paired differences at equal seeds. Runs of one seed share initialization, data order and augmentation.
- MOCS-2 starts from two identical hypotheses per anchor. Early in training both score, which costs AP until the second ones separate; the first epochs of its curve are therefore below those of MOCS.
