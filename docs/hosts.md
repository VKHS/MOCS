# Other hosts and stage D

[Documentation index](README.md) · before: [The second hypothesis](second_hypothesis.md) · next: [Diagnostics](diagnostics.md)

**Code** [`hosts/decoder.py`](../mocs/hosts/decoder.py), [`hosts/builder.py`](../mocs/hosts/builder.py), [`stage_d.py`](../mocs/stage_d.py), [`hosts/yolo26/teach.py`](../mocs/hosts/yolo26/teach.py)

- [What a host has to provide](#what-a-host-has-to-provide)
- [Decoder-based detectors](#decoder-based-detectors)
- [Any other end-to-end head](#any-other-end-to-end-head)
- [Stage D: a teacher that sees more](#stage-d-a-teacher-that-sees-more)

![Decoder hosts, what each host changes, and the stage-D teacher](figures/fig13_hosts.png)

**Figure 13.** (a) In a decoder-based detector MOCS supervises the final layer. (b) The parts used per host in the paper. (c) Stage D.

## What a host has to provide

The target construction does not know the detector. A host supplies five things per batch:

| Input | Shape | Meaning |
|---|---|---|
| logits | `(B, A, C)` | of the end-to-end head, before the sigmoid |
| similarity | object with `matrix` and `paired` | boxes, keypoints or masks against the objects |
| `HostAssignment.positive`, `partner` | `(B, A)` | the host's own one-to-one assignment |
| `HostAssignment.target` | `(B, A, C)` | the host's classification target |
| `Objects.label`, `valid` | `(B, G)` | padded ground truth |

It gets back `BatchTargets`: the effective target of every anchor–class pair and index rows for the box terms.

## Decoder-based detectors

D-FINE, DEIM, DINO, DDQ and Deformable DETR match their queries with a Hungarian matcher. `DecoderCriterion` takes these matches as the host's positives and returns what the final layer needs.

```python
import torch

from mocs.config import MOCSConfig
from mocs.hosts.decoder import DecoderCriterion

torch.manual_seed(0)
criterion = DecoderCriterion(MOCSConfig(workers=2))

boxes = torch.rand(2, 300, 4) * 0.2 + torch.tensor([0.4, 0.4, 0.1, 0.1])  # normalized (cx, cy, w, h)
logits = torch.randn(2, 300, 5) - 3
boxes.requires_grad_(), logits.requires_grad_()
targets = [
    {"labels": torch.tensor([0, 0]), "boxes": boxes[0, :2].detach().clone()},
    {"labels": torch.tensor([3]), "boxes": boxes[1, :1].detach().clone()},
]
# (queries, objects) per image, from the host's matcher
matches = [(torch.tensor([0, 1]), torch.tensor([0, 1])), (torch.tensor([0]), torch.tensor([0]))]

out = criterion(logits, boxes, targets, matches)
(out.classification + out.hinge).backward()  # plus the host's own box losses on out.indices
assert len(out.indices) == 2 and logits.grad.abs().sum() > 0
```

In the host's criterion, for the final decoder layer only:

1. Run the host's matcher as before.
2. Call `DecoderCriterion` with the final logits and boxes and the matches.
3. Replace the classification loss by `out.classification`, with the host's weight for that loss.
4. Compute the box losses on `out.indices` instead of the matches. `out.weight` holds the level of each pair, for hosts that weigh their box losses by quality, and `out.normalizer` the target mass.
5. Add `out.hinge` with the weight of the IoU loss.

Auxiliary layers, denoising queries and encoder losses stay as they are. Such a detector already lets its loss reach the decoder, so there is no coupling to set.

To change the classification target alone, as the paper does for DINO, DDQ and Deformable DETR, use `MOCSConfig(regress_carriers=False, hinge_weight=0.0, sorting="none")`. Then `out.indices` are the host's own matches.

For MOCS-2 give every query a second box and logit vector and pass them as `logits2` and `boxes2`; `out.second_indices` lists the destinations.

## Any other end-to-end head

Use `TargetBuilder` directly.

```python
from mocs.hosts.builder import HostAssignment, Objects, TargetBuilder
from mocs.hosts.similarity import BoxSimilarity

corners = torch.tensor([[[0.0, 0, 10, 10], [1, 0, 11, 10], [4, 0, 14, 10], [40, 40, 50, 50]]])  # (B, A, 4)
truth = torch.tensor([[[0.0, 0, 10, 10], [3, 0, 13, 10]]])  # (B, G, 4)
scores = torch.tensor([[[2.0], [1.0], [0.5], [-1.0]]])  # logits (B, A, C)
positive = torch.tensor([[True, False, True, False]])
partner = torch.tensor([[0, 0, 1, 0]])
quality = torch.zeros(1, 4, 1)
quality[0, 0, 0], quality[0, 2, 0] = 1.0, 0.82

builder = TargetBuilder(MOCSConfig(workers=1))
objects = Objects(label=torch.zeros(1, 2, dtype=torch.long), valid=torch.ones(1, 2, dtype=torch.bool))
built = builder(scores, HostAssignment(positive, partner, quality), objects, BoxSimilarity(corners, truth))
assert [round(v, 1) for v in built.target[0, :, 0].tolist()] == [1.0, 0.0, 0.7, 0.0]
assert built.regress.tolist() == [[0, 0, 0], [0, 2, 1]]  # (image, anchor, object)
```

A new similarity needs two methods: `matrix(b, a)` returns the detached similarity of boxes `(b, a)` to all objects of their images, and `paired(b, a, g)` the differentiable similarity to one object each. Its thresholded feasibility must be nested, which holds for any score that is compared with a threshold.

## Stage D: a teacher that sees more

A one-pass head scores a box from the feature vector of its anchor. Stage D asks whether richer evidence per box helps the same target. It is optional and changes nothing at inference.

**1. Teacher.** A frozen MOCS model supplies neck features and, per image, its best 100 anchor–class pairs. Every pair becomes one token of width 256:

- a 7 × 7 RoI-aligned crop of each neck level, reduced to 32 channels, flattened and projected;
- the box centre, the log size relative to the image, the log aspect ratio and the native logit;
- an embedding of the class.

A set transformer of two blocks with eight heads mixes the tokens of an image. A linear layer returns ten logits per hypothesis, one per threshold. The loss is the weighted cross-entropy to the basis membership $`\mathbf 1\{i\in B_u\}`$ of the self-consistent target under the teacher's own order, plus a list likelihood of the levels.

**2. Student.** The head continues for ten epochs with a mixed target,

```math
\tfrac12\,T^{\mathrm{eff}}(i)+\tfrac12\sum_u\omega_u q_{iu}.
```

Cross-entropy is affine in the target, so mixing targets equals mixing losses. Only the cross-entropy sees the mix; sorting, box losses and hinge keep the levels of the matching target. The teacher is then discarded.

```bash
python -m mocs teacher --weights runs/crowdhuman/mocs_s0/weights/best.pt \
    --data datasets/crowdhuman/data.yaml --output teacher.pt
python -m mocs train --config configs/data/crowdhuman.yaml configs/recipe/mocs_stage_d.yaml \
    --set model=runs/crowdhuman/mocs_s0/weights/best.pt epochs=10 name=mocs_stage_d_s0 \
    --mocs teacher=teacher.pt
```

The matching control continues the same checkpoint for ten epochs without a teacher: the same command with `configs/recipe/mocs.yaml` and no `teacher`.
