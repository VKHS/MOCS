# Architecture

[Documentation index](README.md) · before: [The training recipe](recipe.md) · next: [The second hypothesis](second_hypothesis.md)

**Code** [`hosts/yolo26/head.py`](../mocs/hosts/yolo26/head.py), [`install.py`](../mocs/hosts/yolo26/install.py), [`criterion.py`](../mocs/hosts/yolo26/criterion.py), [`trainer.py`](../mocs/hosts/yolo26/trainer.py)

- [The system](#the-system)
- [What is deployed](#what-is-deployed)
- [The one-to-one head, layer by layer](#the-one-to-one-head-layer-by-layer)
- [The second hypothesis in the head](#the-second-hypothesis-in-the-head)
- [The training graph](#the-training-graph)
- [Where the criterion attaches](#where-the-criterion-attaches)
- [Data that crosses between devices](#data-that-crosses-between-devices)
- [Keypoints and masks](#keypoints-and-masks)
- [Installing, saving and exporting](#installing-saving-and-exporting)

## The system

![System diagram: the deployed detector on top, the training-only target construction, losses, memory, MOCS-2 and stage D below](figures/fig02_architecture.png)

**Figure 2.** The upper zone is the released YOLO26 detector. The lower zone exists during training only. Purple marks what MOCS-2 adds, ochre the optional stage D.

The design has one rule: *change what the one-to-one head is trained toward and leave what it computes alone*. MOCS therefore deploys as the released network. MOCS-2 adds one 1 × 1 convolution per output and level.

| Part | Released YOLO26 | MOCS | MOCS-2 |
|---|---|---|---|
| backbone, neck | – | weights change | weights change |
| one-to-many head | auxiliary in training | as released | as released |
| one-to-one head | one box and logit vector per anchor | weights change | plus a second box and logit vector |
| gradient from the one-to-one loss into the neck | none | scaled by 0.1 | scaled by 0.1 |
| classification target | quality of the assigned pair | executed gain | executed gain in the joint list |
| box target | assigned object | top partner, support pairs kept | the same, second box to a free object |
| inference | top-K, no NMS | the same | the same over 2N hypotheses |

## What is deployed

For YOLO26-n at 640 × 640 the neck delivers three feature maps. Every cell is an anchor point, 8400 in total.

| Level | Stride | Feature map (H × W × C) | Anchors |
|---|---|---|---|
| P3 | 8 | 80 × 80 × 64 | 6400 |
| P4 | 16 | 40 × 40 × 128 | 1600 |
| P5 | 32 | 20 × 20 × 256 | 400 |

Each anchor gives four distances to the box edges, read directly without a distribution (`reg_max = 1`), and one logit per class. The decoder turns distances into corners, applies the sigmoid and returns the top-K pairs. There is no suppression step. In the Ultralytics package this path is selected with `nms=False`; `python -m mocs predict` and the trainer set it.

## The one-to-one head, layer by layer

![One level of the head: shared layers, output convolutions, the second output layers and the gradient coupling](figures/fig03_head.png)

**Figure 3.** The head of one level. Dashed purple blocks exist under MOCS-2 only.

Parameters of the one-to-one head of YOLO26-n with 80 classes, before fusion:

| Branch | Layer | Channels | P3 | P4 | P5 |
|---|---|---|---|---|---|
| box | Conv 3 × 3, BN, SiLU | C → 16 | 9,248 | 18,464 | 36,896 |
| box | Conv 3 × 3, BN, SiLU | 16 → 16 | 2,336 | 2,336 | 2,336 |
| box | Conv 1 × 1 | 16 → 4 | 68 | 68 | 68 |
| class | DWConv 3 × 3 + Conv 1 × 1 | C → 80 | 5,984 | 11,808 | 23,456 |
| class | DWConv 3 × 3 + Conv 1 × 1 | 80 → 80 | 7,440 | 7,440 | 7,440 |
| class | Conv 1 × 1 | 80 → 80 | 6,480 | 6,480 | 6,480 |

## The second hypothesis in the head

The second hypothesis reads the same hidden features as the first and has its own last convolution per output, created as a copy of the first one. So a fresh MOCS-2 model starts with two identical hypotheses per anchor, which then separate in training: the target gives a level to at most one of two boxes that serve the same object alone.

| Model | Deployed parameters | Added by the second hypothesis |
|---|---|---|
| YOLO26-n, 80 classes | 2.41 M | 19,644 |
| YOLO26-s, 80 classes | 9.50 M | 31,356 |
| YOLO26-m, 80 classes | 20.41 M | 62,460 |
| YOLO26-l, 80 classes | 24.81 M | 62,460 |
| YOLO26-n-seg, 80 classes | | 22,812 |
| YOLO26-n-pose, 1 class | | 22,329 |

These numbers are counted from the model by `tests/test_yolo26.py`. On YOLO26-n the addition per level is 16 · 4 + 4 = 68 for the box and 80 · 80 + 80 = 6,480 for the classes.

In the prediction dictionary the second outputs appear as `second_boxes`, `second_scores` and, by task, `second_mask_coefficient` or `second_kpts`. `second_view(predictions)` presents them under the released names, so every released decoding and loss function works on them unchanged.

## The training graph

The one-to-one branch reads $`\tilde x=\gamma x+(1-\gamma)\,\mathrm{sg}(x)`$ where the released model hands it $`\mathrm{sg}(x)`$ (Figure 3). Its boxes and logits are used twice:

- **detached**, as input of the host assignment, the admission, the feasibility kernel and the labelling. The target is a constant of the step.
- **with their graph**, in the losses. From there the gradient reaches the head in full, and the neck and the backbone scaled by $`\gamma`$.

Figure 4 on the page of the [training recipe](recipe.md#one-iteration) shows the same path with every block, its tensors and its device.

`MOCSHead.forward` keeps a reference to the neck features during a training pass, because the released forward hands *detached* copies to the one-to-one branch. `forward_head` recognises that branch and substitutes the scaled features. Values are identical bit for bit (`test_coupling_changes_gradients_but_no_value`), and with $`\gamma=0`$ the released detach is back.

## Where the criterion attaches

The released criterion of the one-to-one branch computes the assignment, then all losses. `MOCSLoss` is a mixin in front of it and overrides one method:

```text
get_assigned_targets_and_loss(predictions, batch)
    released method            → host positives, partners, quality target, released losses
    decode both hypotheses     → boxes in pixels
    similarity kernel          → box IoU, OKS or mask IoU
    TargetBuilder(...)         → BatchTargets
    classification             → cross-entropy to T_eff over all pairs, and level sorting
    box loss                   → released BboxLoss with the partners of the target
    hinge                      → support pairs
    second box loss            → released BboxLoss toward the free objects
    return partners and losses in the released format
```

The released keypoint and mask losses run afterwards and read the returned partners, so they follow the target with no further change. `RecordingAssigner` wraps the released assigner and only remembers its inputs and outputs.

With `target: control` the method returns the released result, and the whole model reproduces the released loss term by term (`test_released_loss_is_untouched_under_the_control`).

The branch weights of the released `E2ELoss`, 0.8 to 0.1 for the one-to-many branch, stay in force.

## Data that crosses between devices

| Object | Fields | Direction |
|---|---|---|
| `HostAssignment` | `positive (B, A)`, `partner (B, A)`, `target (B, A, C)` | stays on the GPU |
| `Objects` | `label (B, G)`, `valid (B, G)` | stays on the GPU |
| admitted pairs | anchor, class, slot, logit, host flag, host target, host partner | GPU → CPU |
| edges | pair, object, similarity ≥ 0.50 (0.30 with a second hypothesis) | GPU → CPU |
| `BatchTargets.target`, `target2` | `(B, A, C)` effective targets | built on the GPU from CPU levels |
| `BatchTargets.regress`, `regress2` | rows `(image, anchor, object)` | CPU → GPU |
| `BatchTargets.hinge` | rows `(image, anchor, threshold index, object)` | CPU → GPU |

One physical box can own several admitted pairs, one per class. Its similarities are computed once and shared.

## Keypoints and masks

| | Boxes | Keypoints | Masks |
|---|---|---|---|
| head | `MOCSDetect` | `MOCSPose26` | `MOCSSegment26` |
| similarity | IoU | OKS, evaluator's joint constants, scale 0.53 × box area | IoU of hard masks at prototype resolution |
| second hypothesis | box, logits | box, logits, keypoints (and their scales in training) | box, logits, prototype coefficients |
| hinge | IoU | OKS | IoU of the sigmoid mask |
| task loss of a carrier | box loss | box and keypoint losses toward the partner | box and mask losses toward the partner |

The classification target is computed in the same way for all three. It is the graph that differs.

## Installing, saving and exporting

`install(model, config)` changes classes in place: the head becomes `MOCSDetect`, `MOCSSegment26` or `MOCSPose26`, the model builds the MOCS criterion, and the second output layers are added if the recipe asks for them. No released weight moves or changes its name; second layers are named `mocs_box`, `mocs_cls`, `mocs_mask`, `mocs_kpts` and `mocs_sigma`.

```python
from ultralytics.nn.tasks import DetectionModel

from mocs.config import MOCSConfig
from mocs.hosts.yolo26 import install, uninstall

model = DetectionModel("yolo26n.yaml", nc=80, verbose=False)
names = list(model.state_dict())

install(model, MOCSConfig())  # MOCS: same weights, new criterion
assert list(model.state_dict()) == names
uninstall(model)  # back to the released class

install(model, MOCSConfig(second="free"))  # MOCS-2: six more convolutions
added = [name for name in model.state_dict() if name not in names]
assert len(added) == 12 and all(".mocs_" in name for name in added)
```

- **MOCS checkpoints** become stock Ultralytics checkpoints with `python -m mocs export best.pt released.pt`. The result loads without this package.
- **MOCS-2 checkpoints** need this package to load, since the second output layers are part of the deployed head.
- **Fusing** keeps one branch, as in the released model. The second layers stay with the end-to-end branch.
- **Distributed training**: every worker builds its own targets and memory. The recipe reaches worker processes through the environment variable `MOCS_CONFIG`, which the trainer sets. When a batch offers no destination, the second layers get a zero gradient instead of none.
