# One score per box: the matching oracle

[Documentation index](README.md) · next: [Which valid target](targets.md)

**Code** [`profile.py`](../mocs/core/profile.py), [`graph.py`](../mocs/core/graph.py), [`matching.py`](../mocs/core/matching.py), [`oracle.py`](../mocs/core/oracle.py) · **Statements** Propositions 1 and 2, Theorem 1 · **Checked by** `python -m mocs verify`

- [The question](#the-question)
- [Notation](#notation)
- [One integer per pair: the ladder](#one-integer-per-pair-the-ladder)
- [Two people, two boxes](#two-people-two-boxes)
- [Why greedy selection is exact](#why-greedy-selection-is-exact)
- [Algorithm 1](#algorithm-1)
- [From one image to average precision](#from-one-image-to-average-precision)
- [What the official evaluator does differently](#what-the-official-evaluator-does-differently)
- [Profiles, keypoints and masks](#profiles-keypoints-and-masks)
- [In code](#in-code)

## The question

An end-to-end detector prints one score per hypothesis and uses no suppression. Average precision ranks the hypotheses by that score and matches them with objects at ten IoU thresholds. During training, the classification target of a positive normally describes one assigned partner, for example its IoU with that partner.

When objects overlap, a box can serve different objects at different thresholds, and then no number read off a single partner is right at every threshold. MOCS asks a different question about every hypothesis: *at how many thresholds does this box raise the number of matched objects, given the boxes ranked before it?* The answer is one number per box, and ranking by it is optimal at all thresholds at once.

## Notation

| Symbol | Meaning | In the code |
|---|---|---|
| $`E`$ | hypothesis list of an image, one entry per anchor and class | rows of `LadderGraph.depth` |
| $`G`$ | non-crowd objects of the image | columns of `LadderGraph.depth` |
| $`\mathrm{sim}(i,g)`$ | the evaluator's similarity: box IoU, OKS or mask IoU | `LadderGraph.similarity` |
| $`E_u`$ | feasible pairs at threshold $`u`$: same class and $`\mathrm{sim}\ge u`$ | `depth >= j` |
| $`N_u(i)`$ | objects that hypothesis $`i`$ can match at $`u`$ | `graph.neighbours(i, j)` |
| $`r_u(S)`$ | size of a maximum matching of $`S`$ at $`u`$ | `ranks(graph, S)` |
| $`\omega_u`$ | weight of threshold $`u`$ in the metric, $`\sum_u\omega_u=1`$ | `Profile.omega` |
| $`F(S)`$ | coverage, $`\sum_u \omega_u\, r_u(S)`$ | `coverage` |
| $`\Delta(i\mid S)`$ | gain of $`i`$ after $`S`$, $`F(S+i)-F(S)`$ | `conditional_gains` |
| $`\Theta_u`$ | level of threshold $`u`$, $`\sum_{v\le u}\omega_v`$ | `Profile.levels` |
| $`V_K`$ | largest coverage of $`K`$ hypotheses | `best_value` |
| $`Q_u(S)`$ | free set: objects joined by an alternating path to an unmatched object | `free_set` |

Thresholds are numbered $`u_1<\dots<u_k`$; the code uses the index $`j=1,\dots,k`$. Only thresholds with positive weight enter.

## One integer per pair: the ladder

A pair that is feasible at 0.70 is feasible at 0.65 as well. So the whole family of ten graphs is described by one integer per pair, the number of thresholds its similarity reaches:

```math
\mathrm{depth}[i,g]=\#\{\,j : \mathrm{sim}(i,g)\ge u_j\,\},\qquad (i,g)\in E_{u_j}\iff \mathrm{depth}[i,g]\ge j .
```

Everything after this matrix is combinatorics: no module of `mocs/core` looks at a coordinate. Boxes, keypoints and masks differ only in how the matrix is filled.

## Two people, two boxes

![Overview: two overlapping objects and two boxes, the matching at ten thresholds, the score each target gives, and what changes in training](figures/fig01_overview.png)

**Figure 1.** (a) Persons A and B overlap; box p fits A closely, box q is loose. (b) Up to 0.60, p can match B, which frees A for q, so two boxes are matched. From 0.65 on only A is in reach and the second box adds nothing. (c) The executed gain of q is 0.3. Its IoU ladder on A alone would say 0.4, and a target that keeps one partner per object would say 0. (d) The training loop.

The numbers follow from the coordinates A = [0, 0, 1, 1], B = [.26, 0, 1.26, 1], p = [.04, 0, 1, 1], q = [−.09, 0, .71, 1]:

| | IoU with A | IoU with B | ladder on A | ladder on B |
|---|---|---|---|---|
| p | 0.96 | 0.61 | 10 | 3 |
| q | 0.65 | 0.33 | 4 | 0 |

At 0.50, 0.55 and 0.60 the maximum matching is {p → B, q → A}. No single matching is maximum at every threshold, which is why no fixed partner can express the target.

## Why greedy selection is exact

**Proposition 1.** At every threshold the sets of hypotheses that can be matched at once are the independent sets of a transversal matroid $`M_u`$, and a set that is independent at $`u'`$ is independent at every $`u<u'`$. For such a chain and any weights $`\omega\ge0`$:

1. $`V_K=\sum_u\omega_u\min\{K,\,r_u(E)\}`$.
2. Picking the hypothesis with the largest gain, again and again and with any tie rule, gives prefixes $`S_t`$ with $`r_u(S_t)=\min\{t,\,r_u(E)\}`$ at every threshold and every length at the same time.
3. $`\Delta(i\mid S)=\sum_u\omega_u\mathbf 1\{N_u(i)\cap Q_u(S)\neq\emptyset\}`$, so one reverse search per threshold yields the gains of all hypotheses.
4. Only the nesting of feasibility is used, so 1 to 3 hold for OKS and mask IoU word for word.

*Why it works.* Look at the highest threshold whose rank still exceeds the number of selected boxes. The matroid exchange property supplies a box that can join there. Because independence is inherited downward, the same box can join at every lower threshold too. No box gains above that threshold, since those are saturated. So the best gain is always $`\Theta_{u}`$ of the highest unsaturated threshold, and every maximizer keeps all thresholds optimal. A general coverage objective has no such property: its best single set and its best pair need not be nested.

A gain is always one of the levels $`\Theta_0=0,\Theta_{u_1},\dots,\Theta_{u_k}=1`$. Under the COCO profile these are 0, 0.1, …, 1.

## Algorithm 1

![Flow chart of the oracle and its trajectory on three objects and five hypotheses](figures/fig05_oracle.png)

**Figure 5.** (a) One step of the oracle. (b) Three overlapping persons and five hypotheses. (c) The trajectory under the order of the scores. Hypothesis c has a lower score than b but reaches B at 0.85, so it is executed second; when b enters, c moves to C at 0.50 and 0.55.

```text
input   ladder graph of one image, order τ of the hypotheses
ranks   r_u(E) for every threshold, by maximum matchings
t = 1, 2, ...
        U_t = thresholds with r_u(E) >= t;  stop when U_t is empty
        u_t = highest threshold of U_t
        Q   = objects joined to a free object by an alternating path at u_t
        i_t = first hypothesis of τ, not executed yet, with a neighbour in Q
        T(i_t) = Θ(u_t);  extend the matching at every threshold of U_t by i_t
the rest gets T = 0
```

`run_oracle(graph, profile, order, budget=None)` returns the execution order, the level of every hypothesis, one maximum matching per threshold and the free sets $`Q_u(E)`$. With a budget it stops after $`K`$ selections.

Four kinds of hypothesis come out of it:

| Kind | Test | Level |
|---|---|---|
| executed (a *carrier*) | raised the rank at $`u_t`$ | $`\Theta_{u_t}`$ |
| dominated | feasible for some object, but adds nothing after the others | 0 |
| background | feasible for no object | 0 |
| duplicate of an executed box | equal neighbourhoods | 0 on an isolated object, positive where another object is left to serve |

The last row matters in crowds: two identical boxes can both be true positives, and a target that silences every duplicate is then not valid (Corollary 5, checked by `copies`).

## From one image to average precision

**Theorem 1.** Score every hypothesis of a category, over all images, by its executed gain. At every threshold $`u`$, an executed hit scores at least $`\Theta_u`$ and a miss at most $`\Theta_u-\omega_u`$. So all hits come before all misses, at every threshold, in every image. The 101-point average precision of the category under maximum matching is therefore the largest that any ranking of the same hypotheses attains, (i) at full budget and (ii) under a budget among rankings that admit the same hypotheses.

*Why it works.* The $`t`$-th executed hypothesis of an image is a hit exactly at the thresholds with $`r_u\ge t`$, and those are the thresholds up to the one that defines its level. Level and hit pattern are the same information, so comparing levels of two images compares their hit patterns.

The admission clause is needed when one budget is shared by several categories. Two images hold {A, B} and {A}, every object is boxed perfectly, and one hypothesis per image may be kept. Both selections (A, A) and (B, A) have the best coverage, yet they give 50.00 and 75.25 AP.

## What the official evaluator does differently

The COCO evaluator walks down the ranking and gives each detection the most similar object that is still free. It never changes an earlier pair. In Figure 1 it gives A to p at every threshold, so q never counts at 0.50 to 0.60 if p is ranked first.

**Proposition 2.** Without ignore regions, the official count of true positives never exceeds the maximum-matching count at any prefix of any ranking. Hence $`\mathrm{AP}^{\mathrm{off}}(\pi)\le\mathrm{AP}^{\mathrm{ex}}(\pi)`$.

With ignore regions the inequality can fail, because the two matchers can leave different detections unmatched. The four-detection instance of the supplement gives 45.33 officially and 44.49 under maximum matching; the check `ignore_regions` recomputes both. The package has both evaluators, see [Diagnostics](diagnostics.md#evaluators).

## Profiles, keypoints and masks

The threshold profile belongs to the method, because it says what a level is worth.

| Profile | Thresholds and weights | For | Levels |
|---|---|---|---|
| `ap` | 0.50, 0.55, …, 0.95 with weight 0.1 each | COCO-style AP | 0, 0.1, …, 1 |
| `ap50` | 0.50 with weight 1 | AP50, MR⁻², JI | 0 or 1 |
| `Profile.of(thresholds, weights)` | anything | other metrics | cumulative weights |

Thresholds and weights are stored as rational numbers, so levels are exact and the certificates of the projection can use integer arithmetic.

| Task | Similarity | Module |
|---|---|---|
| boxes | IoU | `BoxSimilarity` |
| keypoints | OKS with the evaluator's joint constants $`\kappa_j=2\sigma_j`$ | `KeypointSimilarity` |
| masks | IoU of binarized masks at prototype resolution | `MaskSimilarity` |

## In code

```python
import numpy as np

from mocs.core.graph import LadderGraph
from mocs.core.oracle import convention, run_oracle
from mocs.core.profile import Profile
from mocs.scenes import iou_matrix

objects = np.array([[0, 0, 1, 1], [0.26, 0, 1.26, 1]])  # A, B
boxes = np.array([[0.04, 0, 1, 1], [-0.09, 0, 0.71, 1]])  # p, q
scores = np.array([0.9, 0.5])

profile = Profile.ap()
graph = LadderGraph.from_similarity(iou_matrix(boxes, objects), profile)
result = run_oracle(graph, profile, convention(scores))

assert graph.depth.tolist() == [[10, 3], [4, 0]]
assert result.ranks.tolist() == [2, 2, 2, 1, 1, 1, 1, 1, 1, 1]
assert result.levels.tolist() == [1.0, 0.3]
```

For lists of several classes, pass `hypothesis_class` and `object_class` to `from_similarity`; pairs of different classes are infeasible, and the oracle then treats every class independently.
