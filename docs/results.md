# Reported results

[Documentation index](README.md) · before: [Implementation](implementation.md) · next: [Reproduction](reproduction.md)

Every number on this page is a value **reported in the paper**. It is stored with its table number in [`mocs/data/reported.json`](../mocs/data/reported.json); the figures are drawn from that file, and a test holds the tables against it. This repository has the code and the configurations to train the same recipes ([Reproduction](reproduction.md)); full-scale training was not part of preparing it.

- [Protocol](#protocol)
- [Main contrasts](#main-contrasts)
- [Boxes](#boxes)
- [Keypoints and masks](#keypoints-and-masks)
- [Where the gain comes from](#where-the-gain-comes-from)
- [The second hypothesis](#the-second-hypothesis)
- [Crowding](#crowding)
- [Where the gap to the oracle goes](#where-the-gap-to-the-oracle-goes)
- [Solver and cost](#solver-and-cost)
- [Statistics recomputed](#statistics-recomputed)

## Protocol

YOLO26 models are fine-tuned from the released checkpoints for 30 epochs, D-FINE and DEIM for 12 (COCO) and 30 (CrowdHuman). Each control trains the released target under the same schedule, data order and seeds, so every contrast is paired. Cells have five seeds on YOLO26-n and D-FINE-S and for two YOLO26-l recipes, three elsewhere. Intervals are 95% paired t-intervals over seeds. "CrowdHuman AP" is the COCO-style AP over 0.50 to 0.95 on full-body boxes with 100 hypotheses per image.

Names: *control* is the released target; $`A^*_{\mathrm{full}}`$ and $`A^\sharp_{\mathrm{full}}`$ are assignment targets with every other part of MOCS; *MOCS-2* adds the second hypothesis. The recipe files are listed under [Controls and ablations](recipe.md#controls-and-ablations).

## Main contrasts

Six contrasts of YOLO26-n, decided together by Holm's procedure at 5% (Table S10).

| Contrast | Seeds | AP points [95%] | Adjusted p | Decision |
|---|---:|---:|---:|---|
| CrowdHuman, MOCS − control | 5 | +4.03 [3.95, 4.11] | 1 · 10⁻⁷ | positive |
| CrowdHuman, MOCS − $`A^\sharp_{\mathrm{full}}`$ | 5 | +0.46 [0.36, 0.56] | 7 · 10⁻⁴ | positive |
| COCO, MOCS − control | 5 | +0.64 [0.59, 0.69] | 1 · 10⁻⁵ | positive |
| COCO, MOCS − $`A^\sharp_{\mathrm{full}}`$ | 5 | +0.09 [−0.01, 0.19] | 0.07 | undecided |
| CrowdPose keypoints, MOCS − $`A^\sharp_{\mathrm{full}}`$ | 3 | +0.95 [0.73, 1.17] | 0.009 | positive |
| OCHuman masks, MOCS − $`A^\sharp_{\mathrm{full}}`$ | 3 | +0.70 [0.40, 1.00] | 0.02 | positive |

![Every method on YOLO26-n with its five seeds, and the gains on all hosts](figures/fig20_results_boxes.png)

**Figure 20.** (a) Five seeds per method. (b) Gain over the released target of the same schedule on all hosts with a reported control.

## Boxes

COCO val2017 and CrowdHuman full-body validation (Tables 2 and S14). Lower is better for MR⁻².

| Host | Target or decoder | COCO AP | AP50 | AP75 | CrowdHuman AP | AP50 | MR⁻² | JI |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO26-n | released target (control) | 40.33 | 56.8 | 43.6 | 44.95 | 84.9 | 47.5 | 76.3 |
|  | $`A^*_{\mathrm{full}}`$ (assignment control) | 40.86 | 57.2 | 44.3 | 48.43 | 87.6 | 43.6 | 79.5 |
|  | $`A^*_{\mathrm{full}}`$, equal time | 40.88 | 57.2 | 44.3 | 48.47 | 87.6 | 43.5 | 79.6 |
|  | $`A^\sharp_{\mathrm{full}}`$ (prediction-nearest assignment) | 40.88 | 57.2 | 44.3 | 48.52 | 87.7 | 43.5 | 79.6 |
|  | **MOCS** | **40.97** | **57.3** | **44.5** | **48.98** | **88.0** | **43.0** | **80.0** |
|  | MOCS, strict target | 40.94 | 57.3 | 44.5 | 48.90 | 87.9 | 43.1 | 79.9 |
|  | MOCS, profile AP50 | – | – | – | 48.62 | 88.4 | 42.6 | 80.4 |
|  | $`A^*_{\mathrm{full}}`$-2 | 41.06 | 57.4 | 44.6 | 49.78 | 88.6 | 42.3 | 80.8 |
|  | **MOCS-2** | **41.12** | **57.5** | **44.7** | **50.21** | **89.1** | **41.6** | **81.2** |
|  | one-to-many head + tuned NMS | 40.99 | – | – | 47.10 | 86.2 | 45.6 | 77.5 |
|  | one-to-many head + Soft-NMS | 40.98 | – | – | 47.30 | 86.4 | 45.3 | 77.8 |
|  | one-to-many head + adaptive NMS | 40.97 | – | – | 47.55 | 86.6 | 45.0 | 78.1 |
| YOLO26-s | released target (control) | 47.98 | 64.6 | 52.1 | 48.60 | 87.3 | 44.6 | 79.0 |
|  | $`A^*_{\mathrm{full}}`$ (assignment control) | 48.52 | 65.0 | 52.8 | 51.30 | 89.2 | 42.1 | 81.4 |
|  | **MOCS** | **48.60** | **65.1** | **52.9** | **51.80** | **89.6** | **41.6** | **81.9** |
|  | **MOCS-2** | **48.74** | **65.2** | **53.0** | **52.90** | **90.5** | **40.4** | **83.0** |
|  | one-to-many head + tuned NMS | 48.66 | – | – | 50.20 | 88.0 | 43.5 | 80.0 |
| YOLO26-m | released target (control) | 52.58 | 69.6 | 57.2 | 51.60 | 89.1 | 43.0 | 81.2 |
|  | $`A^*_{\mathrm{full}}`$ (assignment control) | 53.01 | 70.0 | 57.8 | 54.00 | 90.6 | 41.0 | 83.1 |
|  | **MOCS** | **53.08** | **70.0** | **57.9** | **54.40** | **90.9** | **40.6** | **83.5** |
|  | **MOCS-2** | **53.19** | **70.1** | **58.0** | **55.40** | **91.6** | **39.6** | **84.4** |
|  | one-to-many head + tuned NMS | 53.17 | – | – | 52.70 | 89.6 | 42.4 | 81.8 |
| YOLO26-l | released target (control) | 54.62 | 71.6 | 59.6 | 53.30 | 90.0 | 42.2 | 82.3 |
|  | $`A^*_{\mathrm{full}}`$ (assignment control) | 54.93 | 71.8 | 60.0 | 55.10 | 91.2 | 40.8 | 83.7 |
|  | **MOCS** | **54.99** | **71.9** | **60.1** | **55.40** | **91.5** | **40.3** | **84.1** |
|  | **MOCS-2** | **55.08** | **72.0** | **60.2** | **56.21** | **92.0** | **39.6** | **84.7** |
|  | one-to-many head + tuned NMS | 55.10 | – | – | 53.90 | 90.3 | 41.8 | 82.8 |
| D-FINE-S | MAL (control) | 48.71 | 65.8 | 52.8 | 52.83 | 90.4 | 41.7 | 82.4 |
|  | H-DETR hybrid matching | 48.92 | 66.0 | 53.1 | 53.22 | 90.7 | 41.3 | 82.8 |
|  | Co-DETR collaborative assignment | 49.01 | 66.1 | 53.2 | 53.31 | 90.8 | 41.2 | 82.9 |
|  | $`A^*_{\mathrm{full}}`$ (assignment control) | 49.08 | 66.0 | 53.3 | 54.10 | 91.4 | 40.6 | 83.7 |
|  | **MOCS** | **49.21** | **66.1** | **53.5** | **54.42** | **91.6** | **40.2** | **84.0** |
|  | MOCS + hybrid auxiliary branch | 49.36 | 66.3 | 53.7 | 54.58 | 91.7 | 40.0 | 84.2 |
|  | **MOCS-2** | **49.30** | **66.2** | **53.6** | **55.10** | **92.0** | **39.5** | **84.6** |
| D-FINE-M | MAL (control) | 52.48 | 70.0 | 56.6 | 55.50 | 91.4 | 40.6 | 83.5 |
|  | $`A^*_{\mathrm{full}}`$ (assignment control) | 52.80 | 70.2 | 57.1 | 56.35 | 92.0 | 39.7 | 84.4 |
|  | **MOCS** | **52.91** | **70.3** | **57.2** | **56.60** | **92.2** | **39.4** | **84.6** |
|  | **MOCS-2** | **52.98** | **70.4** | **57.3** | **57.20** | **92.6** | **38.9** | **85.1** |
| D-FINE-L | MAL (control) | 54.05 | 71.7 | 58.5 | 57.60 | 92.3 | 39.2 | 85.0 |
|  | **MOCS** | **54.37** | **71.9** | **59.0** | **58.40** | **92.8** | **38.5** | **85.6** |
|  | **MOCS-2** | **54.43** | **72.0** | **59.1** | **59.00** | **93.3** | **37.8** | **86.2** |
| DEIM-D-FINE-S | MAL (control) | 49.03 | 65.9 | 53.2 | 53.62 | 91.0 | 41.0 | 83.1 |
|  | **MOCS** | **49.34** | **66.1** | **53.7** | **54.55** | **91.7** | **40.1** | **84.1** |

On YOLO26 the end-to-end model with MOCS overtakes the control's one-to-many head with tuned NMS on CrowdHuman at every scale.

## Keypoints and masks

Three seeds (Table 3). OCHuman evaluates models trained on COCO.

| Task | Metric | Control | $`A^*_{\mathrm{full}}`$ | MOCS | MOCS-2 | MOCS − control | MOCS − $`A^\sharp_{\mathrm{full}}`$ |
|---|---|---:|---:|---:|---:|---:|---:|
| COCO keypoints, YOLO26-n | OKS AP | 57.36 | 57.66 | **57.82** | 57.90 | +0.46 [0.36, 0.56] | +0.13 [0.01, 0.25] |
| COCO keypoints, YOLO26-s | OKS AP | 63.14 | 63.40 | **63.52** | 63.58 | +0.38 [0.27, 0.49] | +0.10 [−0.02, 0.22] |
| CrowdPose keypoints, YOLO26-n | OKS AP | 61.84 | 63.30 | **64.44** | 65.46 | +2.60 [2.34, 2.86] | +0.95 [0.73, 1.17] |
| CrowdPose keypoints, YOLO26-s | OKS AP | 66.20 | 67.52 | **68.48** | 69.35 | +2.28 [2.02, 2.54] | +0.80 [0.58, 1.02] |
| COCO masks, YOLO26-n | mask AP | 34.02 | 34.22 | **34.38** | 34.45 | +0.36 [0.27, 0.45] | +0.13 [0.02, 0.24] |
| COCO masks, YOLO26-s | mask AP | 40.11 | 40.30 | **40.43** | 40.49 | +0.32 [0.22, 0.42] | +0.11 [0.00, 0.22] |
| OCHuman masks, YOLO26-n | mask AP | 18.4 | 19.3 | **20.1** | 21.0 | +1.7 [1.3, 2.1] | +0.70 [0.40, 1.00] |
| OCHuman masks, YOLO26-s | mask AP | 23.6 | 24.6 | **25.5** | 26.5 | +1.9 [1.5, 2.3] | +0.80 [0.50, 1.10] |

## Where the gain comes from

![Adding one part at a time, Shapley values, candidate deficit, second hypothesis, and generators](figures/fig21_results_ablation.png)

**Figure 21.** Ablations on YOLO26-n.

One part at a time (Table 4, five seeds):

| Target of the one-to-one head | COCO AP | CrowdHuman AP |
|---|---:|---:|
| released target (control) | 40.33 | 44.95 |
| quality ladder | 40.44 | 45.61 |
| $`A^*`$: assignment, model-chosen carriers | 40.62 | 46.88 |
| $`S^*`$: self-consistent matching target | 40.68 | 47.30 |
| projection, ListMLE | 40.76 | 47.64 |
| projection, tie-aware sorting | 40.81 | 47.78 |
| + candidate union | 40.83 | 47.90 |
| + regression to insertion partners | 40.85 | 48.12 |
| + sampled cross-image pairs | 40.87 | 48.30 |
| + pooled level sorting | 40.90 | 48.42 |
| + chain-preserving regression | 40.91 | 48.50 |
| + level memory | 40.94 | 48.76 |
| **+ coupling = MOCS** | **40.97** | **48.98** |

A factorial over five parts (160 runs on CrowdHuman, Table S24) starts at 47.00 AP for $`A^*`$ with tie-aware sorting and ends at 48.98 AP for MOCS. The Shapley values share the 1.98 points:

| Part | AP points |
|---|---:|
| pooled level sorting with memory | 0.73 |
| matching design: levels, projection, partners, hinge | 0.66 |
| regression of carriers the host does not assign | 0.25 |
| gradient coupling | 0.20 |
| candidate union | 0.14 |

The largest interaction is between the matching design and the sorting term, −0.35: pooled sorting does part of the work of the matching target.

## The second hypothesis

Variants on YOLO26-n (Table 4):

| Variant | COCO AP | CrowdHuman AP |
|---|---:|---:|
| MOCS | 40.97 | 48.98 |
| second hypothesis without a regression partner | 41.00 | 49.35 |
| score tied to the primary's | 41.03 | 49.60 |
| partner from the leave-one-second-out set | 41.10 | 50.03 |
| **MOCS-2: free object of the reference set** | **41.12** | **50.21** |

Candidate deficit of the lists at full budget, in percent of the object–threshold mass (Section IV-F, Table S19):

| Dataset | List | Geometric | Competition | Total |
|---|---|---:|---:|---:|
| CrowdHuman | released target | 18.9 | 11.7 | 30.6 |
| CrowdHuman | MOCS | 18.6 | 11.3 | 29.9 |
| CrowdHuman | $`A^*_{\mathrm{full}}`$-2 | 17.9 | 8.0 | 25.9 |
| CrowdHuman | MOCS-2 | 17.4 | 6.9 | 24.3 |
| COCO | released target | 17.8 | 3.2 | 21.0 |
| COCO | MOCS | – | – | 20.6 |
| COCO | MOCS-2 | – | – | 19.0 |

The second hypothesis helps both target families: +1.23 AP for MOCS and +1.35 for the assignment control on CrowdHuman, with an interaction of −0.12 [−0.31, 0.07]. What it adds is capacity. The matching family keeps its advantage with two hypotheses, +0.43 [0.19, 0.67].

## Crowding

![Gain of the matching target against shareable mass, and the results on keypoints and masks](figures/fig22_results_regimes.png)

**Figure 22.** (a) Eleven datasets. (b) Keypoints and masks.

YOLO26-n on eleven regimes (Table S20). ◇ marks datasets that were not used to fit the relation.

| Regime | Objects per image | Shareable mass (%) | Wedge share (%) | Reference gap (AP) | MOCS − $`A^*_{\mathrm{full}}`$ | MOCS − control |
|---|---:|---:|---:|---:|---:|---:|
| COCO | 7.3 | 3.49 | 1.0 | −0.01 | +0.11 | +0.64 ± 0.05 |
| SKU-110K | 147 | 1.6 | 2.4 | 0.01 | +0.04 | +0.40 ± 0.09 |
| CrowdHuman head | 22.6 | 2.1 | 1.2 | 0.02 | +0.05 | +0.32 ± 0.08 |
| CityPersons | 7.8 | 9.4 | 3.3 | 0.12 | +0.16 | +1.06 ± 0.14 |
| CrowdHuman visible | 22.6 | 9.8 | 5.3 | 0.17 | +0.22 | +1.66 ± 0.12 |
| WiderPerson | 29.9 | 19.9 | 7.9 | 0.41 | +0.47 | +2.70 ± 0.13 |
| CrowdHuman full-body | 22.6 | 24.4 | 10.6 | 0.50 | +0.55 | +4.03 ± 0.08 |
| CrowdPose (person boxes) | 4.0 | 21.3 | 9.1 | 0.46 | +0.50 | +2.76 ± 0.15 |
| OCHuman (masks, transfer) ◇ | 1.7 | 31.0 | 13.8 | 0.62 | +0.80 | +1.70 ± 0.40 |
| MOT20 ◇ | 149 | 27.8 | 12.65 | 0.58 | +0.57 | +3.92 ± 0.67 |
| VisDrone-DET ◇ | 53.5 | 4.6 | 3.9 | 0.08 | +0.10 | +1.12 ± 0.09 |

Density alone does not create the effect. SKU-110K has 147 objects per image and little to share; the matching target adds 0.04 AP there.

## Where the gap to the oracle goes

Released YOLO26-n list on COCO at 10 and 100 hypotheses per image, and a fine-tuned YOLO26-n list on CrowdHuman (Table S19). The terms are defined in [Diagnostics](diagnostics.md#gap-accounting).

| Term | COCO, K = 10 | COCO, K = 100 | CrowdHuman, K = 100 |
|---|---:|---:|---:|
| released ranking | 35.27 | 39.96 | 44.80 |
| B: background behind the rest | +9.69 | +10.26 | +6.20 |
| D: dominated behind executed | +2.60 | +1.32 | +5.67 |
| Q: executed by their own ladder | +4.20 | +4.72 | +2.20 |
| M: allocation inside components | +0.19 | +0.16 | +1.02 |
| R: true gains within a class | +0.14 | +0.12 | +0.30 |
| X: within an image | +0.84 | +0.25 | +0.00 |
| C: across images | +3.49 | +4.55 | +2.30 |
| oracle | 56.43 | 61.35 | 62.50 |

A target with one partner per box can fall short of the oracle by at most 0.02 AP on this COCO list and 0.52 AP on this CrowdHuman list; 0.04% and 2.9% of the object–threshold mass lie in components that no single matching covers.

## Solver and cost

How the target of YOLO26-n is computed (Table S8):

| Quantity | COCO | CrowdHuman | SKU-110K |
|---|---:|---:|---:|
| closed by structure (%) | 90.5 | 62.0 | 71.0 |
| closed by nested greedy bases (%) | 8.6 | 32.0 | 26.5 |
| program, integral root (%) | 0.88 | 5.7 | 2.4 |
| program, branched (%) | 0.02 | 0.3 | 0.1 |
| executed targets changed by the program (%) | 0.4 | 3.1 | 1.2 |
| certified gap per image (nats) | 0.0002 | 0.004 | 0.001 |
| carriers with support pairs (%) | 0.9 | 8.1 | 3.6 |

Time on an A100 with batch 64 (Table S13). The reported runs computed feasibility on the CPU with eight threads; the pipelined version computes it on the GPU and labels with sixteen threads, the largest image first. This repository implements the second.

| Quantity | COCO | CrowdHuman | SKU-110K |
|---|---:|---:|---:|
| target per image, reported (median ms) | 6.8 | 58 | 116 |
| target per image, pipelined (median ms) | 3.9 | 31 | 57 |
| wall-clock added, reported (%) | 10 | 31 | 36 |
| wall-clock added, pipelined (%) | 5 | 14 | 16 |
| wall-clock added by $`A^*_{\mathrm{full}}`$, reported (%) | 8 | 22 | 25 |
| wall-clock added by $`A^*_{\mathrm{full}}`$, pipelined (%) | 4 | 10 | 12 |

MOCS changes no inference time. MOCS-2 adds 0.03 ms, 1.9% at batch one in half precision.

Target generators in the final recipe (Table S23):

| Generator | COCO AP | CrowdHuman AP | Difference on CrowdHuman | Differing targets (%) | Gap (nats) | Median ms | Wall-clock |
|---|---:|---:|---:|---:|---:|---:|---:|
| self-consistent greedy | 40.93 | 48.66 | −0.32 [−0.39, −0.25] | 3.1 | 0.081 | 48 | +26% |
| step-deviation search | 40.97 | 48.97 | −0.01 [−0.10, 0.08] | 0.1 | 0.006 | 52 | +28% |
| LP-order rounding | 40.97 | 48.96 | −0.02 [−0.08, 0.04] | 0.15 | 0.008 | 55 | +29% |
| capped branch-and-bound (MOCS) | 40.97 | 48.98 | – | – | 0.004 | 58 | +31% |

## Statistics recomputed

The paper prints per-seed values for its box cells (Table S16). `python -m mocs verify --only reported_statistics` recomputes from them:

- the 32 paired differences and 95% intervals quoted in the text, all of which agree;
- the two-by-two interactions of target family and hypothesis count;
- the Shapley values and the interaction index of the factorial, from its 32 cells;
- the Holm-adjusted p-values of the six main contrasts.

`mocs/stats.py` has these procedures, together with two one-sided tests for equivalence and the crossed seed–image bootstrap. `scripts/collect.py` applies the paired intervals to your own runs.
