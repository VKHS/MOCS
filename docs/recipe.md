# The training recipe

[Documentation index](README.md) · before: [Which valid target](targets.md) · next: [Architecture](architecture.md)

**Code** [`config.py`](../mocs/config.py), [`hosts/builder.py`](../mocs/hosts/builder.py), [`core/effective.py`](../mocs/core/effective.py), [`losses.py`](../mocs/losses.py), [`hosts/yolo26/criterion.py`](../mocs/hosts/yolo26/criterion.py) · **Statements** Algorithm S1, Equations (6) to (8), Propositions 13 and 19

- [One iteration](#one-iteration)
- [Admission](#admission)
- [Feasibility](#feasibility)
- [Matching target](#matching-target)
- [Effective target](#effective-target)
- [Classification: cross-entropy to the level](#classification-cross-entropy-to-the-level)
- [Classification: level sorting with a memory](#classification-level-sorting-with-a-memory)
- [Regression of the carriers](#regression-of-the-carriers)
- [Gradient coupling](#gradient-coupling)
- [Weights and schedule](#weights-and-schedule)
- [Settings](#settings)
- [Controls and ablations](#controls-and-ablations)

## One iteration

MOCS replaces what the one-to-one head is trained toward. The network, the one-to-many head with its losses, the data pipeline and the optimizer are the host's.

![One training iteration on GPU and CPU: decoded boxes and scores, admission, sparse feasibility, labelling threads, effective target, losses](figures/fig04_training_step.png)

**Figure 4.** One iteration. The target construction reads detached boxes and scores; gradients flow only through the losses.

| Step | Where | Input | Output | Function |
|---|---|---|---|---|
| 1 decode | GPU | head outputs | boxes `(B, A, 4)`, logits `(B, A, C)` | host |
| 2 host assignment | GPU | detached boxes, scores, objects | positives, partners, quality target | host assigner |
| 3 admission | GPU | logits, positives | rows `(image, anchor, class)` | `TargetBuilder._admit` |
| 4 feasibility | GPU | admitted boxes, objects | sparse edges `(pair, object, similarity)` | `Similarity.matrix` |
| 5 matching target | CPU threads | edges, logits | levels, top partners, support pairs, free sets, gap | `label_image` |
| 6 effective target | CPU threads | levels, host target | one target per pair, regression rows | `effective_target` |
| 7 losses | GPU | logits, boxes, targets | four terms | `MOCSLoss` |

## Admission

The hypothesis list $`E_t`$ of an image holds

- the anchor–class pairs with probability at least $`10^{-3}`$, at most the $`M=1000`$ most probable ones, and
- the positives of the host's own assignment, also when they fall below the floor or beyond the cap (the *union*).

The union keeps the best-placed box of an object in the list even while its score is still low. Without it such a box could never receive a level. Second hypotheses of MOCS-2 have their own cap of $`M`$ pairs.

## Feasibility

For every admitted pair the similarity to the objects of its class is computed in one batched call, and only values of at least 0.50 are kept (0.30 under MOCS-2, whose gate reads smaller overlaps). The kept values travel to the CPU as a sparse edge list. A pair of a crowded image has a handful of edges, so the transfer is small compared with the dense matrix of 1000 pairs by 100 objects.

## Matching target

`Labeller` runs the images of a batch on `workers` threads, the image with the most edges first. Each image goes through the compiled kernel, which finds the components, runs the oracle under the current scores, builds the coherent matchings and the free sets, and applies the structural tests. Components that no test closes go to the certified search. See [Which valid target](targets.md#how-one-component-is-solved).

Classes never interact here, because pairs of different classes are infeasible.

## Effective target

The loss sees the projected target with two stated exceptions (Algorithm S1).

![The two-class example: admitted pairs, feasibility, projected target, effective target, and the loss terms of each pair](figures/fig09_effective_target.png)

**Figure 9.** Five admitted pairs of one image. Pair a · person is a positive of the host that the oracle leaves unexecuted. Anchor b executes for a person and for a horse.

| Pair | $`T^{\mathrm{eff}}`$ | Box |
|---|---|---|
| admitted, executed | its level | toward the top partner |
| admitted, not executed, not a host positive | 0 | none |
| **exception 1**: host positive that the oracle leaves unexecuted | the host's quality target | the host's partner |
| **exception 2**: one box executes in several classes | the largest level stays (ties: larger probability, then lower class index), the others become 0 | that of the surviving pair |
| not admitted | the host's target, which is 0 when the union is on | none |

`strict: true` removes exception 1, and the unexecuted host positive then gets level 0. Exception 2 always applies, since a box has one regression target. What it loses is bounded by the zeroed level (Proposition 19). An offline repair that restores validity is in [`repair.py`](../mocs/core/repair.py); training does not run it.

A box has at most one regression term, from the pair that survives.

## Classification: cross-entropy to the level

```math
\mathcal L_{\mathrm{cls}}=\frac1Z\sum_{(i,c)}\mathrm{BCE}\bigl(p_{ic},\,T^{\mathrm{eff}}(i,c)\bigr)+\lambda\,\mathcal L_{\mathrm{sort}},\qquad Z=\max\{1,\textstyle\sum T^{\mathrm{eff}}\}.
```

The sum runs over all anchors and classes, admitted or not. $`Z`$ is the target mass of the batch, detached, in the place where the host divides by the total assigned quality. `normalizer: image` divides every image by its own mass and averages.

One logit is enough. Cross-entropy is affine in the target and the weights sum to one, so training toward the level equals training toward the ten binary indicators $`y_{i,u}=\mathbf 1\{i\in B_u\}`$ at once:

```math
\sum_u\omega_u\,\mathrm{BCE}(p,y_u)=\mathrm{BCE}\bigl(p,\textstyle\sum_u\omega_u y_u\bigr).
```

![Which pair enters which loss term, the level memory, and the shapes of the two classification terms](figures/fig10_losses.png)

**Figure 10.** (a) The population of each term. (b) The memory. (c) Cross-entropy has its minimum at the level. (d) One pair of the sorting term.

## Classification: level sorting with a memory

Theorem 1 needs the order of distinct levels *across images*. Cross-entropy fixes that order once every score is within half a level gap; before that, sorting compares pairs directly.

For a positive $`i`$ of class $`c`$ with level $`T_i`$,

```math
\ell_i=\frac{\sum_{j:\,T_j<T_i}|T_i-T_j|\,\sigma_\kappa(\bar z_j-z_i)+\sum_{j\in Q_c:\,T_j>T_i}|T_i-T_j|\,\sigma_\kappa(z_i-\bar z_j)}{\sum_j|T_i-T_j|},
```

with the logistic step $`\sigma_\kappa(x)=1/(1+e^{-x/\kappa})`$. $`\mathcal L_{\mathrm{sort}}`$ is the mean over all positives with a nonzero denominator.

- **Lower-level partners** come from the batch and from the memory; inside the batch both members of a pair receive a gradient.
- **Higher-level partners** come from the memory only, because a higher-level positive of the batch already contributes the same pair from its own side.
- **Pairs of equal level** have weight zero. The target leaves their order open, and so does the loss.
- **Background** enters as the best-scored admitted pairs of level 0, $`\rho=4`$ per positive of the class, taken over the whole batch.
- **The memory** $`Q_c`$ holds the detached logits and levels of the last $`Q=8`$ iterations, so each positive is compared over about nine times as many images as the batch has.

The pair matrix can have tens of millions of entries in crowds. `_PairwiseSorting` evaluates value and gradient in blocks of 256 positives and stores nothing but the final gradient. `tests/test_losses.py` compares it with automatic differentiation of the direct formula.

`sorting` selects the variant: `pooled` (the recipe), `within_image` (the same error inside each image, no memory), `listmle` (Plackett–Luce likelihood, for the ablation rows) or `none`.

## Regression of the carriers

The host regresses the positives of its own assignment. MOCS regresses the hypotheses that carry a level:

```math
\mathcal L_{\mathrm{box}}(i)=T_i\,\ell_{\mathrm{host}}\bigl(b_i,g^+(i)\bigr)+\beta\sum_{(u,g)\in\Sigma(i)}\omega_u\,\bigl[u+m-\mathrm{sim}(b_i,g)\bigr]_+ .
```

- $`\ell_{\mathrm{host}}`$ is the released box loss, weighted by the target and divided by $`Z`$ as in the host.
- The hinge keeps a carrier feasible for the objects it must hold at lower thresholds, with a margin of $`m=0.02`$. For most carriers $`\Sigma(i)`$ is empty and the loss is the host's.
- The hinge is divided by $`Z`$ too. It is differentiable in the box for IoU, in the keypoints for OKS, and in the mask coefficients through a soft mask for mask IoU; feasibility itself is always decided on the evaluator's hard similarity.

For keypoints and masks, the released task losses read the same partners. They need no change.

## Gradient coupling

The released one-to-one head reads detached neck features, so its loss never shapes them. MOCS replaces the detach:

```math
\tilde x=\gamma x+(1-\gamma)\,\mathrm{sg}(x).
```

The value is $`x`$ bit for bit, and the backward gradient is scaled by $`\gamma=0.1`$. $`\gamma=0`$ is the released head. See [`scale_gradient`](../mocs/losses.py).

## Weights and schedule

The released criterion weighs its two branches: the one-to-many loss starts at 0.8 and falls linearly to 0.1 over training, the one-to-one loss takes the rest. MOCS keeps this schedule. The host's gains for box and class losses multiply the MOCS terms in the same places; YOLO26 has no distribution focal loss (`reg_max = 1`).

The reported runs fine-tune the released checkpoint for 30 epochs with SGD, peak learning rate $`2\cdot10^{-3}`$, cosine decay, one warm-up epoch, batch 64 at 640 pixels, and mosaic off for the last ten epochs. [`configs/data`](../configs/data) holds these settings per dataset.

## Settings

Every design choice is one field of `MOCSConfig`. The defaults are the reported recipe, so an empty `mocs:` section trains MOCS.

| Field | Default | Symbol | Meaning |
|---|---|---|---|
| `profile` | `ap` | $`\omega`$ | threshold profile, `ap` or `ap50` |
| `target` | `projection` | | target family and generator, see below |
| `strict` | `false` | | drop exception 1 |
| `floor` | `0.001` | | lowest probability of an admitted pair |
| `cap` | `1000` | $`M`$ | most admitted pairs per image and hypothesis set |
| `union` | `true` | | add the host's positives |
| `sorting` | `pooled` | | sorting variant |
| `sort_weight` | `0.2` | $`\lambda`$ | weight of the sorting term |
| `sort_width` | `0.5` | $`\kappa`$ | width of the logistic step, in logits |
| `background_ratio` | `4` | $`\rho`$ | background pairs per positive |
| `memory` | `8` | $`Q`$ | iterations in the memory |
| `normalizer` | `batch` | $`Z`$ | target mass of the batch or of each image |
| `regress_carriers` | `true` | | box losses toward the partners of the target |
| `hinge_weight` | `1.0` | $`\beta`$ | weight of the support hinge |
| `hinge_margin` | `0.02` | $`m`$ | margin of the support hinge |
| `gamma` | `0.1` | $`\gamma`$ | gradient scale into the neck |
| `second` | `none` | | destination rule of the second hypothesis, `free` for MOCS-2 |
| `gate` | `0.3` | $`\rho'`$ | lowest similarity between a primary box and a destination |
| `second_box_weight` | `1.0` | $`\beta'`$ | weight of the second box loss |
| `teacher`, `teacher_share` | empty, `0.5` | | stage D |
| `node_cap`, `time_cap` | `200`, `0.02` | $`N,\tau_{\max}`$ | limits of the search per component |
| `workers` | `8` | | labelling threads |

Values of `target`: `control` (released target), `ladder` (quality ladder of the host's pair), `astar`, `asharp` (assignments), `greedy`, `step_deviation`, `lp_order`, `projection` (chains of bases).

## Controls and ablations

[`configs/recipe`](../configs/recipe) has one file per row of Figure 12(a), and further ones for the AP50 profile, LP-order rounding and stage D. Each lists only what differs from the defaults; `mocs.yaml` spells out every field.

![Recipe files with the parts each switches on, and six targets on two scenes](figures/fig12_controls.png)

**Figure 12.** (a) is drawn from the files themselves. (b) and (c) show what the targets assign on two scenes.

Contrasts of the paper, in terms of these files:

| Contrast | Files | What differs |
|---|---|---|
| recipe | `mocs` − `control` | everything |
| complete method | `mocs` − `astar_full` | target family and selection rule |
| target family | `mocs` − `asharp_full` | target family at equal selection |
| second hypothesis | `mocs2` − `mocs` | one more hypothesis per anchor |
| second hypothesis, assignment | `astar_full2` − `astar_full` | the same step for the assignment family |
| family with two hypotheses at fixed destinations | `mocs2` − `astar_full2_ref` | target family only |

Single fields can be changed from the command line:

```bash
python -m mocs train --config configs/data/crowdhuman.yaml configs/recipe/mocs.yaml \
    --mocs memory=0 sort_weight=0.1 --set name=mocs_no_memory
```
