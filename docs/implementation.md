# Implementation

[Documentation index](README.md) · before: [Diagnostics](diagnostics.md) · next: [Reported results](results.md)

- [Module map](#module-map)
- [Data structures](#data-structures)
- [The compiled kernel](#the-compiled-kernel)
- [Exact arithmetic](#exact-arithmetic)
- [Cost](#cost)
- [Order and ties](#order-and-ties)
- [Choices where the paper leaves room](#choices-where-the-paper-leaves-room)
- [What a training run writes](#what-a-training-run-writes)

## Module map

![Modules of the package and their dependencies](figures/fig14_code_map.png)

**Figure 14.** The matching core knows neither detectors nor coordinates. Hosts know nothing about matroids.

| Module | Contents | Statement of the paper |
|---|---|---|
| `core/profile.py` | thresholds, weights and levels as rationals | Section II-A |
| `core/graph.py` | ladder matrix, components | Section II-A, Theorem 2(i) |
| `core/matching.py` | augmenting paths, ranks, free sets | Proposition 1 |
| `core/oracle.py` | Algorithm 1, conditional gains, singleton values | Proposition 1, Theorem 1 |
| `core/chains.py` | chains of bases, enumeration, coherent matchings, partners | Theorem 2, Algorithm 2 lines 6 to 7 |
| `core/projection.py` | structural tests, presolve, certified search, two other generators | Proposition 4, Algorithm 2 lines 3 to 5 |
| `core/program.py` | component program with validated bounds | program (S1) |
| `core/certificate.py` | stored proofs and their independent checker | Table S22 |
| `core/target.py` | one image, reference implementation | Algorithm 2 |
| `core/engine.py`, `native/` | one image and batches through the compiled kernel | Algorithm 2 |
| `core/effective.py` | admission, two exceptions, regression rows | Algorithm S1 |
| `core/second.py` | reference chain and six routing rules | Propositions 9, 15, 16 |
| `core/assignment.py` | $`A^*`$, $`A^{\sharp}`$, expressible components | Propositions 6, 14 |
| `core/repair.py` | class conflicts and the class-exclusive repair | Propositions 19, 20 |
| `losses.py` | level cross-entropy, sorting, memory, hinge, coupling | Equations (6) to (8) |
| `stage_d.py` | RoI tokens, set scorer, mixing | Section III-C |
| `hosts/` | similarities, target builder, YOLO26, decoder hosts | Section III, Table S9 |
| `evaluation/` | official, exact and pedestrian metrics | Proposition 2 |
| `diagnostics/` | accounting, headroom, deficit, edits, wedge share, census, drift | Sections II-E, IV-B |
| `data/` | converters, rendered crowds, prediction lists, reported values | Section IV-A |
| `stats.py` | paired intervals, equivalence, Holm, crossed bootstrap, Shapley | Tables S4, S10, S24 |
| `verify.py` | the paper's instances and enumerations | see [Verification](verification.md) |

## Data structures

**Ladder matrix.** `depth[i, g]` in 0…k, dense (`LadderGraph`) in the reference and in components, compressed rows (`SparseLadder`) per image. A row lists the objects of a hypothesis by decreasing similarity, so its depths are nonincreasing, the edges at threshold $`j`$ are a prefix, and augmenting paths prefer close partners.

**Chain.** `depth[i]` in 0…k per hypothesis. Levels are looked up in `Profile.levels`.

**Matching family.** `family[j-1, i]` is the object of hypothesis $`i`$ at threshold $`j`$, or −1.

**Index rows.** The device receives regression terms as `(image, anchor, object)` and support pairs as `(image, anchor, j, object)`, so the losses are plain gathers.

## The compiled kernel

`native/kernel.cpp` is C++17 without dependencies, loaded through `ctypes`. It is compiled with the system compiler at first use into `~/.cache/mocs`, once per source version. Four functions are exported:

| Function | Work |
|---|---|
| `mocs_label` | components, oracle, coherent matchings, free sets and structural tests of one image |
| `mocs_presolve` | the exchange presolve of one component |
| `mocs_hits` | true positives of a ranking under both matchers |
| `mocs_shareable` | interval search of the census |

The kernel builds the coherent family directly. It carries one matching down the thresholds and extends it by the hypotheses that enter, which yields the chain, the partners and the free sets in one pass. `ctypes` releases the interpreter lock during the call, so labelling threads run in parallel on this part.

Every function has a Python counterpart that serves as the reference. The tests compare chains, matchings, free sets and verdicts, and the package falls back to the reference when there is no compiler. `MOCS_NATIVE=0` forces the reference, and `MOCS_CACHE` moves the cache.

## Exact arithmetic

| Quantity | Representation |
|---|---|
| thresholds and weights | `fractions.Fraction` |
| comparison with thresholds | exact for rational similarities. For network outputs the similarity is computed in double precision, so that a pair exactly on a threshold is feasible there |
| boxes and keypoints in training | decoded in single precision, also under mixed precision |
| logits in the program | integers on a grid of $`10^{-9}`$ |
| dual vectors | integers on the same grid times the common denominator of the weights |
| bounds and objective values | 64-bit integers when a priori limits allow it, Python integers otherwise |
| certificates | rebuilt in `Fraction` by the checker |
| census witnesses | `Fraction`; exclusions by outward-rounded intervals |

A bound within $`10^{-9}`$ nats of the incumbent closes a node (`gap_tolerance`).

**Mixed precision.** Under autocast the network returns 16-bit numbers, and the released loss decodes its boxes in them: beyond 512 pixels a coordinate is then rounded to half a pixel. A ladder with steps of 0.05 is finer than that. With the released YOLO26-n on COCO128 at 640 pixels, a 16-bit decode changes the depth of 4.1% of the pairs, 6.7% for objects below 64 pixels, and gives the best placed box of 2.0% of the objects to another anchor. So the criterion decodes in single precision, and it counts mask pixels outside autocast. `tests/test_yolo26.py` runs all three tasks with 16-bit predictions and finds the similarities of single precision.

## Cost

![Time per image, how components close, and the reported training overhead](figures/fig19_cost.png)

**Figure 19.** (a), (b) Measured here with [`scripts/synthetic_crowds.py`](../scripts/synthetic_crowds.py) on one core of an Intel Xeon at 2.1 GHz. The crowds are dense on purpose: every person overlaps several others and has seven to thirty hypotheses. (c) Values of the paper.

| Objects | Hypotheses | Greedy oracle, compiled | Certified projection |
|---|---|---|---|
| 5 | 100 | 0.11 ms | 6.2 ms |
| 20 | 600 | 0.39 ms | 34 ms |
| 40 | 1000 | 0.58 ms | 67 ms |
| 150 | 1000 | 0.69 ms | 140 ms |

Medians per image. The difference is the linear program, which runs in Python with HiGHS. If labelling limits a run:

1. raise `workers` to the CPU cores available per GPU;
2. use `target: lp_order`, which solves the root program and never branches;
3. use `target: greedy`, which needs the kernel only.

Complexity per threshold: one maximum matching costs one augmenting search per hypothesis, and one reverse search costs the number of edges. The program of a component has $`\sum_i \mathrm{reach}(i)+\sum_{i,g}\mathrm{depth}[i,g]`$ variables, where $`\mathrm{reach}(i)`$ is the number of thresholds hypothesis $`i`$ meets.

## Order and ties

Determinism matters because a target is recomputed every iteration.

- Conventions sort by score, then by native score if one is given, then by index.
- Partners at equal thresholds prefer the larger similarity, then the lower object index.
- Equal levels are never ordered by the sorting term.
- Exception 2 keeps the larger level, then the larger probability, then the lower class index.
- The official matcher breaks equal similarities toward the higher object index, as `pycocotools` does.

`time_cap` is a wall-clock limit, so a component that hits it can end with a different valid target on a slower machine. `time_cap: .inf` with a node cap makes labelling reproducible across machines.

## Choices where the paper leaves room

| Point | This repository | Alternative |
|---|---|---|
| target mass $`Z`$ | of the batch, as the host normalizes | `normalizer: image`, the mass of each image as Algorithm S1 writes it |
| hinge | weighted by $`\omega_u`$ and divided by $`Z`$ like the box loss | |
| second box loss | mean over the regressed second boxes, times $`\beta'`$ | |
| background of the sorting term | the best-scored admitted pairs of level 0, four per positive of the class | |
| memory | stores the positives and the sampled background | |
| OKS scale in training | 0.53 × box area, as the host's validator | |
| destinations of anchors with several class pairs | gates pooled, objects held by any of the pairs excluded | |
| stage D | the mix enters the cross-entropy only | |
| exchange presolve | an addition with a proof in the docstring; it changes no result | `SolverOptions(presolve=False)` |
| spacing and jitter of synthetic crowds | neighbours 0.25 to 0.65 widths apart, edges jittered by 8% of the size | arguments of `random_scene` |

## What a training run writes

Besides the files of the host trainer, a run folder holds `mocs.yaml`, the complete recipe, and `mocs_targets.csv`, one row per epoch:

| Column | Meaning |
|---|---|
| `images`, `pairs` | labelled images, admitted pairs |
| `carriers`, `second_carriers` | hypotheses with a level, and those among them that are second hypotheses |
| `host_positives`, `kept_host` | positives of the host in the list, and those under exception 1 |
| `target_mass`, `kept_mass` | sum of the effective target, and the part of it under exception 1 |
| `zeroed` | pairs that lost a class conflict |
| `support` | support pairs, each one hinge term |
| `destinations` | second boxes with a regression target |
| `component_*` | components by the way they closed |
| `gap_nats` | sum of the certified gaps |

`kept_mass / target_mass` says how far the loss departs from the projected target. Two situations put a host positive under exception 1: its object is reached by no box at 0.50, or another box takes the level, because it sits a ladder step closer or scores higher on the same step. The share depends on the state of the head. In one pass of the released YOLO26-n over COCO128 (640 pixels, no augmentation, learning rate zero) it is 18% of the mass and 224 of 926 host positives; 75 objects are reached by no box at 0.50. `strict: true` gives such positives level 0 instead.
