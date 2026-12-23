<h1 align="center">MOCS</h1>
<h3 align="center">Matching-oracle coverage supervision for end-to-end object detectors</h3>

<p align="center">Abdolvahab Khalili Sadaghiani &nbsp;·&nbsp; Jose Nunez-Yanez<br>Linköping University</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab.svg">
  <img alt="PyTorch 2" src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg">
  <img alt="Host: YOLO26" src="https://img.shields.io/badge/host-YOLO26%20boxes%20%C2%B7%20poses%20%C2%B7%20masks-2f72c9.svg">
  <img alt="Decoder hosts" src="https://img.shields.io/badge/hosts-D--FINE%20%C2%B7%20DEIM%20%C2%B7%20DINO-2f72c9.svg">
  <img alt="149 of 149 checks agree" src="https://img.shields.io/badge/checks%20against%20the%20paper-149%20%2F%20149-0b7a75.svg">
</p>

<p align="center">
  <a href="docs/README.md">Documentation</a> ·
  <a href="docs/oracle.md">Oracle</a> ·
  <a href="docs/targets.md">Targets</a> ·
  <a href="docs/recipe.md">Recipe</a> ·
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="docs/second_hypothesis.md">MOCS-2</a> ·
  <a href="docs/diagnostics.md">Diagnostics</a> ·
  <a href="docs/reproduction.md">Reproduction</a> ·
  <a href="docs/figures/README.md">All figures</a>
</p>

![Overview: two overlapping persons and two boxes, the matching at ten thresholds, the score each target gives, and what changes in training](docs/figures/fig01_overview.png)

**An end-to-end detector gives every box one score, and average precision judges the ranking at ten IoU thresholds.** When people or objects overlap, a box can serve one object at a low threshold and another at a high one. A classification target that describes a single assigned partner cannot say this. MOCS computes, for every box, at how many thresholds it raises the number of matched objects given the boxes ranked before it, and trains the one-to-one head toward that number.

One score per box is enough: ranked by this number, all hits come before all misses at every threshold and across all images. The change is in training only. The deployed network, its speed and its NMS-free decoding stay as released. MOCS-2, an extension for crowded scenes, adds a second box per anchor for objects that no ranking can recover.

This repository is the reference implementation of *When One Score Suffices: Matching-Optimal Target Sets and Candidate Deficits for End-to-End Detection*: the exact matching oracle and the certified projection, the training recipe on YOLO26 for boxes, keypoints and masks, a criterion for decoder-based detectors, MOCS-2, the diagnostics that can be read before training, and the checks that hold the code against the paper.

<table align="center">
<tr>
<td align="center"><b>+0.64 AP</b><br><sub>COCO, YOLO26-n</sub></td>
<td align="center"><b>+4.03 AP</b><br><sub>CrowdHuman, YOLO26-n</sub></td>
<td align="center"><b>+5.26 AP</b><br><sub>CrowdHuman with MOCS-2</sub></td>
<td align="center"><b>+2.60 OKS AP</b><br><sub>CrowdPose, YOLO26-n-pose</sub></td>
<td align="center"><b>0 ms</b><br><sub>added inference time of MOCS</sub></td>
</tr>
</table>
<p align="center"><sub>Values reported in the paper, against the released target under the same training schedule. <a href="docs/results.md">All reported results</a></sub></p>

**Contents.**
[How it works](#how-it-works) ·
[Architecture](#architecture) ·
[What is proved and what is measured](#what-is-proved-certified-and-measured) ·
[Install](#install) ·
[Train and evaluate](#train-and-evaluate) ·
[Use it in code](#use-it-in-code) ·
[Results](#results-reported-in-the-paper) ·
[Checks](#checks) ·
[Repository map](#repository-map) ·
[Citation](#citation)

## How it works

**1. Every threshold asks for a maximum matching.** At IoU threshold $`u`$ let $`r_u(S)`$ be the largest number of objects that the boxes $`S`$ can be matched with. Average precision over thresholds with weights $`\omega_u`$ rewards the coverage

```math
F(S)=\sum_u \omega_u\, r_u(S).
```

**2. A greedy oracle maximizes it at every budget.** It executes boxes one at a time. The box that raises the rank at the highest unsaturated threshold comes next, and its gain is its *level*, one of 0, 0.1, …, 1.

![Algorithm 1 as a flow chart and its trajectory on three overlapping persons](docs/figures/fig05_oracle.png)

**Figure 5.** The oracle on three persons and five boxes. When b enters, c gives up B and takes C at the two lowest thresholds. No fixed partner describes that.

**3. Many targets are optimal; the nearest one is trained.** Boxes often tie. The optimal targets are exactly the *chains of bases*: one maximum matchable set per threshold, nested. All of them carry the same levels and differ in who carries them. MOCS takes the one with the lowest cross-entropy to the current predictions, a linear problem over chains of bases. Structure closes most components at once, a linear program and branch-and-bound the rest, and every answer comes with a proven bound on what it can miss.

**4. Boxes keep the matchings that carry the levels.** Each carrier is regressed toward its partner at the highest threshold it holds. A hinge keeps it in reach of the objects that lower thresholds need it to serve.

**5. Levels are sorted across images.** A term over the batch and a memory of eight earlier batches orders different levels and leaves equal ones alone.

![One image from decoded scores to loss terms](docs/figures/fig09_effective_target.png)

**Figure 9.** One image from scores to losses. Two exceptions separate the trained target from the projected one, and both are explicit: an unexecuted positive of the host keeps the host's target, and a box that executes in two classes keeps one of them.

**6. MOCS-2 adds boxes where ranking cannot help.** The oracle also reports the objects that one more box would have to reach. Each anchor gets a second box, regressed toward such an object and scored in the enlarged list.

![Reference set, enlarged set, and a worked example of the second hypothesis](docs/figures/fig11_second_hypothesis.png)

**Figure 11.** Two boxes cover 57% of what three persons ask for. With their second boxes in place the list covers 97%.

The full derivations are in [the oracle](docs/oracle.md), [the targets](docs/targets.md), [the recipe](docs/recipe.md) and [the second hypothesis](docs/second_hypothesis.md).

## Architecture

![System diagram: the deployed detector on top, the training-only parts below](docs/figures/fig02_architecture.png)

**Figure 2.** The upper zone is what runs at inference, as released. The lower zone exists during training: (1) admission of up to 1000 anchor–class pairs per image, (2) feasibility at ten thresholds in one batched kernel, (3) the matching target on CPU threads, (4) the effective target, (5) the losses.

| | Released YOLO26 | MOCS | MOCS-2 |
|---|---|---|---|
| one-to-one head | one box and logit vector per anchor | same layers, new targets | plus one 1 × 1 convolution per output and level |
| gradient of the one-to-one loss into the neck | none | scaled by 0.1 | scaled by 0.1 |
| classification target | quality of the assigned pair | executed gain | executed gain in the joint list |
| one-to-many head | auxiliary in training | as released | as released |
| inference | top-K, no NMS | the same | top-K over 2N boxes |
| parameters added (YOLO26-n) | | 0 | 19,644 |

[Architecture](docs/architecture.md) describes every layer, tensor and hook.

## What is proved, certified and measured

| Statement | Status | Where |
|---|---|---|
| The levels maximize coverage at every budget, and AP under maximum matching at full budget or for fixed admitted sets | proved, for fixed boxes | [Oracle](docs/oracle.md#why-greedy-selection-is-exact) |
| The optimal targets are the chains of bases | proved | [Targets](docs/targets.md#valid-targets-are-chains-of-bases) |
| The returned target is the one nearest the predictions, up to a stated gap | certified per component in integer arithmetic | [Certificates](docs/targets.md#certificates) |
| The deficit splits into unreached objects and competition | proved | [Second hypothesis](docs/second_hypothesis.md#the-candidate-deficit) |
| Accuracy gains after training | measured with paired seeds, reported in the paper | [Results](docs/results.md) |

The guarantees concern the target on the boxes at hand and the maximum-matching evaluator. What a network learns from it is an empirical question. [Which valid target](docs/targets.md#two-orders-can-sustain-themselves) shows why.

## Install

```bash
git clone https://github.com/VKHS/MOCS.git
cd MOCS
python -m venv .venv && . .venv/bin/activate
pip install -e ".[train,figures,dev]"

python -m mocs verify                    # instances and propositions of the paper, one minute
python validation/synthetic/verify.py    # stored scenes against an independent solution, one second
SMOKE=1 bash scripts/run_all.sh          # the whole chain on eight images, on a CPU
```

`pip install -e .` alone installs the matching core, the evaluators and the diagnostics without PyTorch. A C++ compiler is optional and speeds up labelling.

## Train and evaluate

```bash
# convert once
python -m mocs convert crowdhuman --source CrowdHuman --output datasets/crowdhuman

# a data file plus a recipe file
python -m mocs train --config configs/data/crowdhuman.yaml configs/recipe/mocs.yaml \
    --seed 0 --set name=mocs_s0

# decode, evaluate, diagnose
run=runs/crowdhuman/mocs_s0
truth=datasets/crowdhuman/annotations/val.json
python -m mocs predict --weights $run/weights/best.pt --annotations $truth \
    --output lists.json --device 0
python -m mocs evaluate --predictions lists.json --annotations $truth --pedestrian
python -m mocs diagnose --predictions lists.json --annotations $truth

# hand the result to anyone: a stock checkpoint
python -m mocs export $run/weights/best.pt mocs_released.pt
```

| Recipe | File |
|---|---|
| MOCS | [`mocs.yaml`](configs/recipe/mocs.yaml), all settings listed with their meaning |
| MOCS-2 | [`mocs2.yaml`](configs/recipe/mocs2.yaml) |
| released target, the control | [`control.yaml`](configs/recipe/control.yaml) |
| assignment targets with everything else equal | [`astar_full.yaml`](configs/recipe/astar_full.yaml), [`asharp_full.yaml`](configs/recipe/asharp_full.yaml) |
| ablation rows, strict target, AP50 profile, stage D | [`configs/recipe`](configs/recipe) |

[`scripts/run_all.sh`](scripts/run_all.sh) chains all datasets, seeds and recipes in one script, on a workstation or under Slurm. It writes one `.out` and one `.err` per run to `logs/`, resumes where it stopped, and leaves a summary table and two archives in `outputs/`. See [Reproduction](docs/reproduction.md).

## Use it in code

The target of one image, from boxes, objects and scores:

```python
import numpy as np

from mocs.core.graph import LadderGraph
from mocs.core.profile import Profile
from mocs.core.target import matching_target
from mocs.scenes import iou_matrix

objects = np.array([[0, 0, 1, 1], [0.26, 0, 1.26, 1]])  # two overlapping persons
boxes = np.array([[0.04, 0, 1, 1], [-0.09, 0, 0.71, 1]])
probability = np.array([0.9, 0.5])

profile = Profile.ap()
graph = LadderGraph.from_similarity(iou_matrix(boxes, objects), profile)
target = matching_target(graph, profile, np.log(probability / (1 - probability)))

print(target.levels)  # [1.  0.3]
print(target.partner)  # [0 0]
print(target.support)  # [[0 1 1] [0 2 1] [0 3 1]]
print(target.gap)  # 0.0
```

| Output | Meaning |
|---|---|
| `levels` | what each box is trained toward |
| `partner` | the person each box is regressed to |
| `support` | rows (box, threshold, person): box 0 must also reach person 1 at 0.50, 0.55 and 0.60 |
| `gap` | proven distance, in nats, to the valid target nearest the predictions |

A YOLO26 model takes MOCS with one call, `install(model, MOCSConfig())` ([Architecture](docs/architecture.md#installing-saving-and-exporting)). Decoder-based detectors use [`DecoderCriterion`](docs/hosts.md#decoder-based-detectors), any other end-to-end head the [`TargetBuilder`](docs/hosts.md#any-other-end-to-end-head).

## Results reported in the paper

YOLO26-n, five seeds, end-to-end decoding. $`A^*_{\mathrm{full}}`$ is an assignment target with every other part of MOCS, so the distance to it is what the matching target adds.

| Target of the one-to-one head | COCO AP | CrowdHuman AP | CrowdHuman AP50 | MR⁻² ↓ |
|---|---:|---:|---:|---:|
| released (control) | 40.33 | 44.95 | 84.9 | 47.5 |
| $`A^*_{\mathrm{full}}`$ | 40.86 | 48.43 | 87.6 | 43.6 |
| **MOCS** | **40.97** | **48.98** | **88.0** | **43.0** |
| $`A^*_{\mathrm{full}}`$ with a second hypothesis | 41.06 | 49.78 | 88.6 | 42.3 |
| **MOCS-2** | **41.12** | **50.21** | **89.1** | **41.6** |
| control, one-to-many head with tuned NMS | 40.99 | 47.10 | 86.2 | 45.6 |

![Every method on YOLO26-n with its five seeds, and the gains on all hosts](docs/figures/fig20_results_boxes.png)

**Figure 20.** Seeds, means and 95% intervals on YOLO26-n, and gains on eight hosts. The matching target adds about half a point over the assignment recipe in crowds and a tenth on COCO, and it adds more where objects can share boxes.

[Reported results](docs/results.md) has all hosts, keypoints, masks, ablations, eleven crowding regimes and costs. These are the numbers of the paper. This repository provides the code and configurations for the same recipes; trained weights are not part of it.

## Checks

- `python -m mocs verify` recomputes the instances printed in the paper and tests its propositions by enumeration. All 149 quantities agree ([report](validation/REPORT.md)).
- The [synthetic artifact test](validation/synthetic/README.md) stores 17 invented scenes with everything this code computes on them. A checker that shares no code with the package solves them again by looking at every case and compares 6,786 values. Its second part, `SYNTHETIC=1 bash scripts/run_all.sh`, runs the complete chain on rendered crowds without a download, and another independent checker computes every number of that job again.
- `python -m pytest` tests the modules, the YOLO26 integration for boxes, keypoints and masks, training runs, converters and scripts, and executes the Python examples of this documentation.
- With the released checkpoint and COCO annotations, the repository measured the sharing census of COCO val2017 (3.489%), a diagnosis of a real list, and labelling times ([measurements](docs/verification.md#measurements-made-with-this-repository)).

## Repository map

```text
mocs/
  core/          oracle, chains of bases, projection, certificates, partners, controls
  native/        the same oracle as a compiled kernel, built on first use
  hosts/         target builder, similarities, YOLO26, decoder-based detectors
  losses.py      level cross-entropy, pooled sorting with memory, hinge, coupling
  stage_d.py     optional teacher on RoI features
  evaluation/    AP under the official and the exact matcher, MR^-2, JI
  diagnostics/   gap accounting, headroom, candidate deficit, sharing census, drift
  data/          dataset converters, rendered crowds, prediction lists, reported values
  verify.py      the paper's instances and propositions
configs/         data files and recipe files
scripts/         run_all.sh, collect.py, synthetic_crowds.py
docs/            twelve pages and twenty-four figures with the scripts that draw them
tests/           unit, integration and documentation tests
validation/      verification report, measurements, and the synthetic artifact test
```

![Modules and their dependencies](docs/figures/fig14_code_map.png)

**Figure 14.** The matching core works on integers and knows no detector. Hosts supply boxes, scores and a similarity.

## Citation

```bibtex
@article{khalilisadaghiani2026onescore,
  title  = {When One Score Suffices: Matching-Optimal Target Sets and Candidate Deficits
            for End-to-End Detection},
  author = {Khalili Sadaghiani, Abdolvahab and Nunez-Yanez, Jose},
  year   = {2026}
}
```

The YOLO26 integration builds on the [Ultralytics](https://github.com/ultralytics/ultralytics) package, which is distributed under AGPL-3.0. Linear programs are solved with [HiGHS](https://highs.dev) through SciPy.
