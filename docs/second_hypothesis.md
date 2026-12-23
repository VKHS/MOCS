# MOCS-2: a second hypothesis per anchor

[Documentation index](README.md) · before: [Architecture](architecture.md) · next: [Other hosts and stage D](hosts.md)

**Code** [`second.py`](../mocs/core/second.py), [`builder.py`](../mocs/hosts/builder.py), [`deficit.py`](../mocs/diagnostics/deficit.py), [`edits.py`](../mocs/diagnostics/edits.py) · **Statements** Propositions 7 to 9, 15 and 16, Corollaries 4 and 5

- [When ranking is not enough](#when-ranking-is-not-enough)
- [The candidate deficit](#the-candidate-deficit)
- [Two edits of the list](#two-edits-of-the-list)
- [Design of the second hypothesis](#design-of-the-second-hypothesis)
- [Where the second box goes](#where-the-second-box-goes)
- [What level the second hypothesis gets](#what-level-the-second-hypothesis-gets)
- [What the design guarantees](#what-the-design-guarantees)
- [Other routing rules](#other-routing-rules)
- [The assignment counterpart](#the-assignment-counterpart)
- [In code](#in-code)

## When ranking is not enough

Every target ranks the hypotheses that exist. If three people stand close together and only two boxes reach them, one person is missed by every ranking. The oracle knows this: when it stops, its free sets list the objects that a further hypothesis would have to reach.

**Proposition 7 (i).** A new hypothesis $`i'`$ raises the rank at threshold $`u`$ exactly when it reaches a member of the free set $`Q_u(E)`$. Its value is

```math
\Delta(i'\mid E)=\sum_u\omega_u\mathbf 1\{N_u(i')\cap Q_u(E)\ne\emptyset\}.
```

## The candidate deficit

**Proposition 7 (ii).** At every threshold the number of objects that no ranking can match splits exactly:

```math
|G|-r_u(E)=\underbrace{\bigl|\{g:\text{no hypothesis reaches }g\}\bigr|}_{\text{geometric}}+\underbrace{\max_{X}\bigl(|X|-|N_u(X)|\bigr)}_{\text{competition}},
```

where $`X`$ runs over sets of reached objects and $`N_u(X)`$ are the hypotheses that reach $`X`$. The *candidate deficit* is the weighted share over thresholds. The geometric part is a localization or admission problem. The competition part is a counting problem: a group of objects shares too few boxes, even though each of them has one in reach.

![The deficit on a small graph, two edits, and what edits recover on synthetic crowds](figures/fig15_deficit.png)

**Figure 15.** (a) C, D and E have two hypotheses between them, F has none. (b) Moving a box and adding a box both close a competition deficit. (c), (d) Measured with this repository on synthetic crowds.

## Two edits of the list

**Moving.** Regression changes which objects a box reaches. One move changes a rank by at most one, so closing a deficit of $`n`$ at a threshold takes at least $`n`$ edits, and the fewest moves that attain a rank are a minimum-cost matching (Proposition 8). `fewest_moves` computes it.

**Adding.** A second box per anchor adds capacity exactly where anchors are, which in crowds is where objects compete. MOCS-2 does this.

One configuration has to serve all thresholds at once. `best_configuration` finds the best one by integer programming, and `per_threshold_bound` gives the bound in which every threshold may choose for itself.

## Design of the second hypothesis

![The reference set, the enlarged set, and a computed example with two primaries on three objects](figures/fig11_second_hypothesis.png)

**Figure 11.** (a) Two candidate sets with two jobs. (b) to (d) Two primaries cover 57% of the object–threshold mass of three persons. With second boxes placed on their destinations the list covers 97%.

The head predicts a second box $`b'_i`$ and logit vector $`z'_i`$ from the features of the first ([Architecture](architecture.md#the-second-hypothesis-in-the-head)). Two questions have to be answered in training, and MOCS-2 answers them on two different lists:

| Question | List | Why this list |
|---|---|---|
| Where should the second box go? | **reference set** $`E^1`$: primaries only | the destination must not disappear because the second box already reaches it, nor depend on what other second boxes currently do |
| How should it be scored? | **enlarged set** $`E^1\cup E^2`$ | the score has to rank all hypotheses that inference will rank |

Each set has its own cap of 1000 pairs above the probability floor.

## Where the second box goes

1. Run Algorithm 1 on the primaries under their scores, with coherent matchings. This gives the top partner $`g^1(i)`$ and the free sets $`Q_u(E^1)`$.
2. Take the *gate* of anchor $`i`$: the objects with $`\mathrm{sim}(b_i,g)\ge0.3`$, except $`g^1(i)`$.
3. Scan thresholds from the highest down. At the first threshold with a free object in the gate, choose the most similar one. That is the destination $`g'(i)`$.
4. Regress $`b'_i`$ toward $`g'(i)`$ with the host's box loss, weight $`\beta'=1`$. If the gate has no free object at any threshold, the second box gets no regression loss.

An anchor has one box but can own primary pairs in several classes. Their gates are pooled, and every object that one of them holds in the reference chain is excluded.

The second box loss averages over the regressed second boxes, so its scale does not depend on how many anchors have a destination.

## What level the second hypothesis gets

Its executed gain in the enlarged set, from the same projection that labels the primaries. A second hypothesis is a carrier exactly when it raises a rank there. Two consequences:

- On an isolated object, one of the two boxes of an anchor carries the level and the other gets 0. The head learns to switch the redundant one off.
- In a crowd, both can carry levels, also two boxes from the same anchor and also two *identical* boxes if two objects are in reach (Corollary 5).

The second hypotheses take part in the cross-entropy, in the sorting term and in the memory like all others.

## What the design guarantees

**Proposition 9.** Let $`E^1`$ be the primaries and $`E^2`$ the second hypotheses.

1. Destinations depend on the primaries and the objects only. Changing, adding or removing second hypotheses changes no destination.
2. If a second hypothesis is the only one to reach the free set $`Q_t(E^1)`$ at threshold $`t`$, every valid target of the enlarged list gives it at least the level $`\Theta_t`$.
3. Otherwise the reference set fixes the *slot*, not its holder: of two second boxes on one object that nobody else reaches, the one with the higher ladder step takes the full level and the other gets 0. With equal steps the projection chooses.

At inference the released top-K selection runs over the 2N hypotheses. The paper reports 1.9% more latency on an A100 at batch one.

## Other routing rules

`second.py` implements six rules for research on routing. The recipe field `second` accepts the ones that make sense per anchor.

| Rule | Destination | In the trainer |
|---|---|---|
| `free` | most similar free gate object at the highest threshold that offers one | yes, MOCS-2 |
| `unassigned` | the same with the objects one fixed matching leaves unmatched | yes |
| `nearest` | the most similar gate object | yes |
| `neighbourhood` | gate objects whose *neighbourhood* meets the free set | offline |
| `lone_gain` | the gate object whose placement alone gains most | offline |
| `greedy` | primaries in order of score, each taking the largest marginal gain given the earlier placements | offline |

**Proposition 16.** Coverage is monotone and submodular in the placements, and each primary places at most one, so the greedy rule gains at least half of what the best configuration gains. On the synthetic crowds of Figure 15 it reaches 97 to 98%, the free rule 85 to 88%.

The trained runs of the paper use the free rule. The paper leaves open which rule trains best, and Table S18 there gives a protocol; `second: unassigned` and `second: nearest` run its per-anchor arms.

## The assignment counterpart

To measure what the second hypothesis adds without the matching family, the assignment control gets one as well:

- `astar_full2`: the assignment runs over the enlarged set. An assigned second hypothesis takes the ladder of its partner as level and is regressed toward it. An unassigned one gets level 0 and is regressed toward the most similar gate object that the assignment leaves unassigned.
- `astar_full2_ref`: the same classification targets with the destinations of MOCS-2, so that MOCS-2 minus this control changes the target family only.

## In code

```python
import numpy as np

from mocs import scenes
from mocs.core.graph import LadderGraph
from mocs.core.matching import coverage
from mocs.core.profile import Profile
from mocs.core.second import destinations, reference_chain
from mocs.core.target import matching_target
from mocs.scenes import iou_matrix

profile = Profile.ap()
example = scenes.three_in_a_row()
objects = np.array([[float(v) for v in box] for box in example.objects.values()])  # A, B, C
boxes = np.array([[float(v) for v in box] for box in example.hypotheses.values()])[[3, 2]]  # primaries d, c
logits = example.logits[[3, 2]]

similarity = iou_matrix(boxes, objects)
primaries = LadderGraph.from_similarity(similarity, profile)
reference = reference_chain(primaries, profile, logits)
goal = destinations(reference, similarity, gate=0.3, rule="free")
assert goal.tolist() == [1, 2]  # d′ goes to B, c′ to C
assert np.isclose(coverage(primaries, profile.omega), 1.7)

second = objects[goal]  # where training pulls the second boxes
joint = iou_matrix(np.vstack([boxes, second]), objects)
enlarged = LadderGraph.from_similarity(joint, profile)
target = matching_target(enlarged, profile, np.concatenate([logits, logits - 1]))
assert target.levels.round(6).tolist() == [0.9, 0.0, 1.0, 1.0]  # d, c, d′, c′
```

Train it with

```bash
python -m mocs train --config configs/data/crowdhuman.yaml configs/recipe/mocs2.yaml
```

and read `destinations` and `second_carriers` in `mocs_targets.csv` of the run: how many second boxes had a destination, and how many second hypotheses received a level.
