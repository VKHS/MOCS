# Diagnostics

[Documentation index](README.md) · before: [Other hosts and stage D](hosts.md) · next: [Implementation](implementation.md)

**Code** [`evaluation`](../mocs/evaluation), [`diagnostics`](../mocs/diagnostics), [`data/lists.py`](../mocs/data/lists.py) · **Statements** Propositions 2, 3, 6 to 8, 17 and 18

- [Three questions about a list](#three-questions-about-a-list)
- [Evaluators](#evaluators)
- [Gap accounting](#gap-accounting)
- [Headroom of one-partner targets](#headroom-of-one-partner-targets)
- [Candidate deficit](#candidate-deficit)
- [Wedge share](#wedge-share)
- [Shareable mass of a dataset](#shareable-mass-of-a-dataset)
- [Drift between two steps](#drift-between-two-steps)
- [Choosing between MOCS and MOCS-2](#choosing-between-mocs-and-mocs-2)

## Three questions about a list

Given the predictions of a detector and the annotations, before any training:

| Question | Instrument | Reads |
|---|---|---|
| How much AP does the *order* of the boxes cost, and why? | gap accounting | predictions, annotations |
| Could a target with one partner per box recover all of it? | headroom | predictions, annotations |
| How much can *no* order recover, because boxes are missing? | candidate deficit | predictions, annotations |

Two more describe the scene: the wedge share needs predictions only, the shareable mass annotations only.

```bash
truth=instances_val2017.json
python -m mocs predict  --weights yolo26n.pt --annotations $truth --images val2017 --output lists.json
python -m mocs evaluate --predictions lists.json --annotations $truth
python -m mocs diagnose --predictions lists.json --annotations $truth --output diagnosis.json
python -m mocs census   --annotations $truth
```

Any result file in COCO format works. `--task keypoints` and `--task segm` read the files that the host's validator writes with `save_json=True`.

![Diagnosis of the released YOLO26-n list on COCO128](figures/fig18_diagnostics.png)

**Figure 18.** Output of `diagnose` for the released YOLO26-n on COCO128. These are 128 of its training images, so the numbers show what the tools print and are not an evaluation. The JSON file is [`validation/coco128_released_yolo26n.json`](../validation/coco128_released_yolo26n.json).

## Evaluators

`evaluate(images, profile, budget, exact, per_category)` pools the lists of a split and returns the 101-point AP.

| Name in the output | Budget | Matcher |
|---|---|---|
| `AP_COCO` | 100 per image *and category* | official |
| `AP_glob_K` | K per image, across categories | official |
| `AP_exact_K` | K per image, across categories | maximum matching |
| `AP50` | K per image | official, IoU 0.5 |
| `MR^-2`, `JI` with `--pedestrian` | full list | official at IoU 0.5; maximum matching |

The official matcher gives each detection the most similar free object and never revises a pair. The exact one asks whether a detection raises the size of a maximum matching of the prefix. Detections that match nothing and overlap an ignore region are dropped. `tests/test_evaluation.py` compares the official mode with `pycocotools`; the two agree within $`10^{-8}`$ points.

## Gap accounting

The oracle order of the same list has the largest AP that ranking can reach. The accounting attributes the gap to it. Four fixes re-order hypotheses inside one image and class and hand the original scores back in decreasing order, so the calibration across images is untouched:

| Fix | What moves |
|---|---|
| B | background hypotheses behind all others |
| D | dominated hypotheses behind the executed ones |
| Q | executed hypotheses into the order of their own best ladder step |
| M | executed hypotheses of a component with several objects into the order of their executed gains |

Their effects depend on the order of application, so each gets its Shapley value over the 24 orders. Three steps then order by true gain on growing scopes: R inside a class, X inside an image, C across all images. The seven terms add up to the gap exactly.

Read it as follows. B and D are errors about single boxes. Q is a localization-quality error. **M is the part that needs the matching target**: which hypothesis carries which level where objects share boxes. C is calibration across images, which the sorting term with its memory addresses.

## Headroom of one-partner targets

A target that reads the score off one assigned partner belongs to the single-assignment ladder family. `headroom` evaluates members of the family on the list:

| Reference | Partners from |
|---|---|
| R1 | a maximum-weight assignment |
| R2 | the official matcher at the lowest threshold, in the order of singleton values |
| R3, with `--search` | a coordinate search that starts at the better of the two and improves component by component |

Each reference is attainable, so the oracle minus the best of them bounds from above what the family leaves on this list (Proposition 6). `non_expressible_mass` is the share of object–threshold mass in components that no single matching covers at every threshold; it describes the scene and bounds nothing.

## Candidate deficit

`deficit` reports the share of object–threshold mass that no ranking can match, split into *geometric* (nobody reaches the object) and *competition* (too few boxes for the objects that are reached), per threshold, and against the number of hypotheses kept per image. See [MOCS-2](second_hypothesis.md#the-candidate-deficit) for the definition.

`admission_split` separates an unreached object further: did the detector produce a box for it that the score floor or the cap removed, or did no decoded box reach it?

## Wedge share

A box can serve different objects at different thresholds only if it overlaps two objects that do not overlap each other as much. The wedge share looks for the same pattern among predictions: hypotheses that overlap two others at $`u`$ which overlap each other below $`u`$, weighted over thresholds, among the first 100 per image.

It needs neither labels nor training. Across the regimes of the paper it ranks datasets in the same order as the multi-object mass of their lists.

## Shareable mass of a dataset

Two objects can compete for a hypothesis at threshold $`u`$ only if some box reaches IoU $`u`$ with both. The census decides this for every pair of same-class objects from the annotations alone.

![The best shared box, the sharing threshold of shifted boxes, and the census of COCO val2017](figures/fig16_sharing.png)

**Figure 16.** (a) The best shared box. (b) The certified sharing threshold of equal boxes shifted along one axis. (c) The census of COCO val2017, computed with this repository in 19 seconds on one core.

*Boxes.* For a pair and a threshold, an interval branch-and-bound over box coordinates either finds a witness, checked in rational arithmetic, or excludes every region with outward-rounded bounds. COCO val2017 has 36,335 non-crowd objects and 86,099 same-class pairs. All are decided, and the shareable mass is 3.489% ([`validation/coco_val2017_census.json`](../validation/coco_val2017_census.json)).

*Masks.* The sharing threshold of two pixel sets has a closed form (Proposition 17): with $`a=|A\setminus B|\ge b=|B\setminus A|`$ and $`c=|A\cap B|`$,

```math
u^*=\max_{y\in\{\lfloor y_0\rfloor,\lceil y_0\rceil\}}\min\Bigl\{\frac{c+y}{a+b+c},\frac{b+c}{b+c+y}\Bigr\},
```

```math
y_0=\tfrac12\Bigl(\sqrt{(b+2c)^2+4(b+c)(a+b)}-(b+2c)\Bigr).
```

*Keypoints.* `oks_sharing_bounds` returns certified lower and upper bounds (Proposition 18).

```python
import numpy as np

from mocs.core.profile import Profile
from mocs.diagnostics.census import mask_sharing_threshold, shareable_mass

boxes = np.array([[0, 0, 10, 10], [3, 0, 13, 10], [40, 40, 50, 50]], dtype=float)
mass = shareable_mass([boxes], [np.zeros(3, dtype=int)], Profile.ap())
assert mass.pairs == 3 and mass.lower == mass.upper
assert np.isclose(mass.lower, 2 / 3 * 0.6)  # two of three objects can share up to 0.75

assert np.isclose(float(mask_sharing_threshold(2, 2, 6)), (1 + 6 / 10) / 2)
```

## Drift between two steps

`drift_weights` compares two ladder graphs of the same hypotheses, before and after an update, and returns for each hypothesis the weight of the thresholds at which its feasible objects changed. `drift_certificate` adds the $`K`$ largest, and `regret_bound` puts both terms of the consistency bound together ([Which valid target](targets.md#stability-fit-and-drift)).

## Choosing between MOCS and MOCS-2

The two answer different deficits of a detector:

- A large **M** term or non-expressible mass says that levels depend on re-pairing. The matching target of MOCS addresses it.
- A large **competition** part of the deficit says that objects share too few boxes. No target can recover it, and the second hypothesis of MOCS-2 addresses it.
- A large **geometric** part says that objects are not reached at all. That calls for localization, resolution or admission, not for this method.

In the paper the effect of the matching target grows with the wedge share: about a tenth of a point on COCO and half a point on CrowdHuman over the assignment recipe ([Reported results](results.md)).
