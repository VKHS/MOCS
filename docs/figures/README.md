# Figures

[Documentation index](../README.md)

All figures are drawn by scripts in this folder:

```bash
pip install -e ".[figures]"
python docs/figures/make_figures.py                    # all of them
python docs/figures/make_figures.py oracle solver      # some of them
```

| File | Role |
|---|---|
| [`style.py`](style.py) | palette, type sizes, and a small kit for block diagrams that reports text leaving its block or colliding |
| [`diagrams.py`](diagrams.py) | block diagrams; the worked examples in them are computed with the package while drawing |
| [`computed.py`](computed.py) | plots computed from the package, or from the measurements in [`validation`](../../validation) |
| [`artifact.py`](artifact.py) | the synthetic artifact test, drawn from its stored files |
| [`results.py`](results.py) | plots of the values reported in the paper, from [`reported.json`](../../mocs/data/reported.json) |

The fonts fall back from Inter to Helvetica, Arial, Liberation Sans and DejaVu Sans.

**Three kinds of numbers appear in the figures.** *Computed*: from coordinates or random scenes at drawing time. *Measured*: with this repository, stored in `validation/`. *Reported*: values of the paper, and the figure says so.

## The design

### Figure 1 · Overview
![Overview](fig01_overview.png)
(a) Two overlapping persons and two boxes. (b) The maximum matching at each threshold. (c) What three targets give each box. (d) The training loop. *Computed.* Explained in [The matching oracle](../oracle.md#two-people-two-boxes).

### Figure 2 · Architecture
![Architecture](fig02_architecture.png)
The deployed detector and everything that exists during training only. Purple: MOCS-2. Ochre: stage D. Explained in [Architecture](../architecture.md#the-system).

### Figure 3 · The one-to-one head
![Head](fig03_head.png)
(a) One level of the head with the second output layers and the gradient coupling. (b) What each variant reads, sends back and deploys. Explained in [Architecture](../architecture.md#the-one-to-one-head-layer-by-layer).

### Figure 4 · One training iteration
![Training step](fig04_training_step.png)
Blocks, tensor shapes and the code behind them, on GPU and CPU. Explained in [The training recipe](../recipe.md#one-iteration).

## The target

### Figure 5 · Algorithm 1
![Oracle](fig05_oracle.png)
(a) The oracle as a flow chart. (b), (c) Three objects, five hypotheses, and the trajectory. *Computed.* Explained in [The matching oracle](../oracle.md#algorithm-1).

### Figure 6 · Valid targets
![Valid targets](fig06_valid_targets.png)
Three hypotheses with three valid targets: their place on the simplex, and the chain of bases, matching, objective and cross-entropy of each. *Computed.* Explained in [Which valid target](../targets.md#valid-targets-are-chains-of-bases).

### Figure 7 · The solver
![Solver](fig07_solver.png)
How one component is closed: structural tests, presolve, component program, branching, certified gap. Shares: *reported*. Explained in [Which valid target](../targets.md#how-one-component-is-solved).

### Figure 8 · Partners
![Partners](fig08_partners.png)
The coherent matchings of the two-person example, a box that drifts onto its top partner, and the hinge that prevents it. *Computed.* Explained in [Which valid target](../targets.md#partners-that-hold-at-every-threshold).

### Figure 9 · Effective target
![Effective target](fig09_effective_target.png)
One image with two classes from decoded scores to loss terms, with both exceptions. *Computed.* Explained in [The training recipe](../recipe.md#effective-target).

## The recipe

### Figure 10 · Losses
![Losses](fig10_losses.png)
Which pair enters which term, the level memory, and the shapes of the two classification terms. Explained in [The training recipe](../recipe.md#classification-cross-entropy-to-the-level).

### Figure 11 · Second hypothesis
![Second hypothesis](fig11_second_hypothesis.png)
Reference set, enlarged set, and a worked example with two primaries on three objects. *Computed.* Explained in [The second hypothesis](../second_hypothesis.md#design-of-the-second-hypothesis).

### Figure 12 · Recipes and controls
![Controls](fig12_controls.png)
(a) Read from the recipe files while drawing. (b), (c) Six targets on two scenes. *Computed.* Explained in [The training recipe](../recipe.md#controls-and-ablations).

### Figure 13 · Hosts and stage D
![Hosts](fig13_hosts.png)
Decoder-based detectors, the parts used per host, and the teacher. Explained in [Other hosts and stage D](../hosts.md).

### Figure 14 · Code map
![Code map](fig14_code_map.png)
Modules and their dependencies. Explained in [Implementation](../implementation.md#module-map).

## Analysis

### Figure 15 · Candidate deficit
![Deficit](fig15_deficit.png)
(a), (b) The deficit and two edits. *Computed.* (c), (d) What edits and routing rules recover on 750 synthetic crowds. *Measured.* Explained in [The second hypothesis](../second_hypothesis.md#the-candidate-deficit).

### Figure 16 · Sharing
![Sharing](fig16_sharing.png)
The best shared box, certified thresholds, and the census of COCO val2017. *Computed and measured.* Explained in [Diagnostics](../diagnostics.md#shareable-mass-of-a-dataset).

### Figure 17 · Self-consistent orders
![Self-consistency](fig17_self_consistency.png)
Gradient flow toward the projection when a head cannot tell scenes apart. *Computed.* Explained in [Which valid target](../targets.md#two-orders-can-sustain-themselves).

### Figure 18 · Diagnostics
![Diagnostics](fig18_diagnostics.png)
Accounting, deficit and the other instruments on a real list. *Measured.* Explained in [Diagnostics](../diagnostics.md#three-questions-about-a-list).

### Figure 19 · Cost
![Cost](fig19_cost.png)
(a), (b) *Measured.* (c) *Reported.* Explained in [Implementation](../implementation.md#cost).

## Reported results

### Figure 20 · Boxes
![Boxes](fig20_results_boxes.png)
*Reported.* Explained in [Reported results](../results.md#boxes).

### Figure 21 · Ablations
![Ablations](fig21_results_ablation.png)
*Reported.* Explained in [Reported results](../results.md#where-the-gain-comes-from).

### Figure 22 · Regimes and tasks
![Regimes](fig22_results_regimes.png)
*Reported.* Explained in [Reported results](../results.md#crowding).

## The synthetic artifact test

### Figure 23 · Two checkers
![Artifact test](fig23_artifact.png)
(a) The stored scenes, solved twice. (b) The chain on rendered crowds and what is computed again. Explained in [Verification](../verification.md#synthetic-artifact-test).

### Figure 24 · The stored scenes
![Scenes](fig24_artifact_scenes.png)
Objects, hypotheses and effective targets, read from the stored files. Explained in [Synthetic artifact test](../../validation/synthetic/README.md#the-scenes).
