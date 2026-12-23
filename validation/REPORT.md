# Verification report

`python -m mocs verify` compared 149 quantities in 57 s; 149 agree.

The *expected* column is the value printed in the paper or, for an enumeration, the count its statement implies; a
dash marks a count that is only reported. The *computed* column is the value of this package.

## Figure 1(a)-(d): one score, a ladder of matchings

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| IoU(p, A) | 0.960 | 0.960 | yes |
| IoU(p, B) | 0.607 | 0.607 | yes |
| IoU(q, A) | 0.651 | 0.651 | yes |
| IoU(q, B) | 0.333 | 0.333 | yes |
| ranks r_u | [2, 2, 2, 1, 1, 1, 1, 1, 1, 1] | [2, 2, 2, 1, 1, 1, 1, 1, 1, 1] | yes |
| executed gains of p, q | (1, 0.3) | (1, 0.3) | yes |
| singleton values of p, q | (1, 0.4) | (1, 0.4) | yes |
| best single assignment | (1, 0) | (1, 0) | yes |
| hits under maximum matching | [10, 3] | [10, 3] | yes |
| hits under the official matcher | [10, 0] | [10, 0] | yes |
| component is expressible | False | False | yes |

## Figure 1(e), Table S22: the greedy chain misses the nearest valid target

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| greedy target of a, b, d | (0.9, 0.2, 0) | (0.9, 0.2, 0) | yes |
| projected target | (0, 0.9, 0.2) | (0, 0.9, 0.2) | yes |
| &lt;T*, z> | 0.4051 | 0.4051 | yes |
| &lt;T#, z> | 1.0996 | 1.0996 | yes |
| cross-entropy to T* | 5.91 | 5.91 | yes |
| cross-entropy to T# | 5.22 | 5.22 | yes |
| greedy value, logits stored to 0.001 | 0.4047 | 0.4047 | yes |
| validated bound, logits stored to 0.001 | 1.0999 | 1.0999 | yes |
| certified gap | 0 | 0 | yes |
| certificate accepted | True | True | yes |
| nodes | 1 | 1 | yes |

## Figure 1(f), Proposition 7(i): a hypothesis that does not exist yet

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| value of the new hypothesis | 0.6 | 0.6 | yes |
| deficit before (%) | 35 | 35 | yes |
| deficit after (%) | 5 | 5 | yes |
| competition before (%) | 0 | 0 | yes |
| levels of p, q, p' | (1, 0, 0.9) | (1, 0, 0.9) | yes |

## Figure 1(g), Corollary 5: copies are not duplicates

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| {p, copy} | (1, 0.3) | (1, 0.3) | yes |
| {p, q, copy} | (1, 0.3, 0) | (1, 0.3, 0) | yes |
| copy ranked before q | (1, 0, 0.3) | (1, 0, 0.3) | yes |
| {i, j} on intervals | (1, 0.3) | (1, 0.3) | yes |
| copy of i ranked last | (1, 0, 1) | (1, 0, 1) | yes |
| its marginal | 0.7 | 0.7 | yes |

## Figure 4, Algorithm S1: one image through the effective target

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| returned target | (0.2, 0, 0.9, 0.5, 0) | (0.2, 0, 0.9, 0.5, 0) | yes |
| effective target | (0.2, 0.905, 0.9, 0, 0) | (0.2, 0.905, 0.9, 0, 0) | yes |
| strict target | (0.2, 0, 0.9, 0, 0) | (0.2, 0, 0.9, 0, 0) | yes |
| normalizer Z | 2.005 | 2.005 | yes |
| loss shares | (1.84, 0.27, 0.31, 0.30, 0.25) | (1.84, 0.27, 0.31, 0.30, 0.25) | yes |
| hinge of b on B at thresholds | [1, 2] | [1, 2] | yes |
| level-mass shortfall of the conflict | 0.3 | 0.3 | yes |
| repair gives k the level | (0.3) | (0.3) | yes |

## Proposition 2: ignore regions can lift the official count above the exact one

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| AP under maximum matching | 44.49 | 44.49 | yes |
| official AP | 45.33 | 45.33 | yes |
| IoA of d2 with the region | 0.72 | 0.72 | yes |

## Theorem 1: admission across categories is a separate decision

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| AP of admissions (A, A) | 50.00 | 50.00 | yes |
| AP of admissions (B, A) | 75.25 | 75.25 | yes |

## Proposition 6: what a single partner cannot express

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| AP of the maximum-weight member | 42.72 | 42.72 | yes |
| AP of the oracle | 45.25 | 45.25 | yes |
| pooled instance, oracle, exact | 46.83 | 46.83 | yes |
| pooled instance, best member, exact | 42.72 | 42.72 | yes |
| pooled instance, oracle, official | 35.84 | 35.84 | yes |
| pooled instance, best member, official | 36.93 | 36.93 | yes |

## Proposition 13: partners recorded on entry break the chain, coherent ones do not

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| support pairs of p | [(0, 1, 1), (0, 2, 1), (0, 3, 1)] | [(0, 1, 1), (0, 2, 1), (0, 3, 1)] | yes |
| IoU(p, B) after moving p onto A | 0.5873 | 0.5873 | yes |
| level of q before and after | (0.3, 0.2) | (0.3, 0.2) | yes |

## Proposition 14: the projection can be nearer than every assignment target

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| valid targets and their values | {'(0, 0.9, 0.3)': 3.3, '(0.3, 0.9, 0)': 2.7, '(0.9, 0.3, 0)': 0.9} | {'(0, 0.9, 0.3)': 3.3, '(0.3, 0.9, 0)': 2.7, '(0.9, 0.3, 0)': 0.9} | yes |
| component is expressible | True | True | yes |
| assignment target | (0.9, 0.3, 0) | (0.9, 0.3, 0) | yes |
| distance to the projection (nats) | 2.4 | 2.4 | yes |
| combined weight of the wrong assignment | 3.43 | 3.43 | yes |
| combined weight of the ladder optimum | 3.0 | 3.0 | yes |
| divisor that restores the order | 1/100 | 1/100 | yes |

## Proposition 5: both orders of two interchangeable hypotheses can be stable

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| fixed point from a above b | (0.24, 0.16) | (0.24, 0.16) | yes |
| limit from b above a | (0, 0.4) | (0, 0.4) | yes |
| loss of the first order (nats) | 0.991 | 0.991 | yes |
| loss of the second order (nats) | 0.673 | 0.673 | yes |
| top-one coverage, first order | 0.24 | 0.24 | yes |
| top-one coverage, second order | 0.40 | 0.40 | yes |

## Proposition 8, Figures 2(d) and S3(f): moves, and thresholds that disagree

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| rank before a move | 2 | 2 | yes |
| rank and moves with one move | (3, 1) | (3, 1) | yes |
| per-threshold bound | 1.5 | 1.5 | yes |
| best single configuration | 1.0 | 1.0 | yes |

## Proposition 9(iii), Figure S2(b): nesting decides who holds a slot

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| IoU 0.99 and 0.61 | ['(1, 0)'] | ['(1, 0)'] | yes |
| IoU 0.63 and 0.61 | ['(0, 0.3)', '(0.3, 0)'] | ['(0, 0.3)', '(0.3, 0)'] | yes |

## Proposition 9(i), (ii): what the reference set fixes

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| reference chains that change with the second hypotheses | 0 | 0 | yes |
| valid targets that deny an exclusive second hypothesis its level | 0 | 0 | yes |
| exclusive cases met | - | 398 | yes |

## Proposition 15, Figure S3(a), (b): free sets, unassigned objects and gains outside the free set

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| IoU of the primaries with g and h | 7/13 and 1/4 | 7/13 and 1/4 | yes |
| IoU(g, h) | 7/13 | 7/13 | yes |
| rank of the primaries | 1 | 1 | yes |
| free set | [1] | [1] | yes |
| gain of a box placed on g | 1.0 | 1.0 | yes |
| free rule in panel (a) picks g | 0 | 0 | yes |
| unassigned rule in panel (a) finds | -1 | -1 | yes |

## Proposition 20, Figure S4(a): zeroing, pair-by-pair repair and class-exclusive repair

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| projection of class 0 | (0.5, 0, 1) | (0.5, 0, 1) | yes |
| projection of class 1 | (1, 1, 0) | (1, 1, 0) | yes |
| mass kept by zeroing | 3.0 | 3.0 | yes |
| pair-by-pair repair | 2.5 | 2.5 | yes |
| class-exclusive repair | 3.0 | 3.0 | yes |
| class-agnostic bound | 3.0 | 3.0 | yes |
| one class per anchor, best | 1.0 | 1.0 | yes |
| one class per anchor, bound | 1.5 | 1.5 | yes |

## Proposition 1, Theorem 2(ii): every nested family with 3 hypotheses, 2 objects, 3 thresholds

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| nested families | 4096 | 4096 | yes |
| chains of bases | 6727 | 6727 | yes |
| greedy prefixes attain V_K at every budget and threshold | True | True | yes |
| static targets are exactly the chains of bases | True | True | yes |

## Theorem 1: executed gains maximize pooled AP over all rankings

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| largest gain of any ranking over the oracle (AP) | 0.0 | 0.0 | yes |

## Proposition 4, Theorem 2: the projection against exhaustive enumeration

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| components with a value below the optimum | 0 | 0 | yes |
| invalid outputs | 0 | 0 | yes |
| rejected certificates | 0 | 0 | yes |
| greedy target suboptimal | - | 8 of 2000 | yes |
| LP-order rounding suboptimal | - | 0 of 2000 | yes |
| step-deviation search suboptimal | - | 0 of 2000 | yes |

## Proposition 12: with two thresholds the component program is integral

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| fractional root solutions | 0 | 0 | yes |
| root bounds above the optimum | 0 | 0 | yes |

## Proposition 21: logits stored on a grid

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| targets whose value moves by more than the grid step times the level mass | 0 | 0 | yes |
| stored optima farther than twice that from the projection | 0 | 0 | yes |

## Lemma 1: a step on a certified target does not raise the objective by more than its gap

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| steps that break the inequality | 0 | 0 | yes |

## Proposition 11: a better valid target differs from the greedy one on at least three hypotheses

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| fewest changed hypotheses among improvements | 3 | 3 | yes |
| improving targets met | - | 14 | yes |

## Proposition 10: scores within half a level reproduce the target and rank optimally

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| targets or rankings changed | 0 | 0 | yes |

## Proposition 2: official true positives never exceed the exact ones without ignore regions

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| prefixes above the exact count | 0 | 0 | yes |

## Proposition 3, Corollaries 1 and 2: fit bound and drift certificate

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| subsets that move more than the certificate | 0 | 0 | yes |
| violations of the regret bound | 0 | 0 | yes |

## Corollary 3: one list under two similarities

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| budgets at which a bound fails | 0 | 0 | yes |

## Proposition 7(ii), Corollary 4: the deficit splits exactly, and what admission changes

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| thresholds where the split fails | 0 | 0 | yes |
| admission steps that break Corollary 4 | 0 | 0 | yes |
| steps where competition grows | - | 892 of 9600 | yes |

## Proposition 8(ii): the fewest moves against exhaustive search

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| graphs that disagree | 0 | 0 | yes |

## Proposition 16: greedy placement of second hypotheses

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| scenes below half of the best | 0 | 0 | yes |
| greedy rule, share of the best (%), 60 scenes of this repository | 96 to 99 | 96 | yes |
| free rule, share of the best (%), 60 scenes of this repository | 78 to 92 | 87 | yes |

## Proposition 17: the mask sharing threshold in closed form

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| ordered pairs of non-empty 3x3 masks | 261121 | 261121 | yes |
| pixel-count patterns that disagree | 0 | 0 | yes |
| count triples up to 24 | 15576 | 15576 | yes |
| triples that disagree | 0 | 0 | yes |
| two masks sharing 8 pixels, one distant pixel each | 9/10 | 9/10 | yes |

## Proposition 18: keypoint sharing bounds

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| lower bound above the upper bound | 0 | 0 | yes |
| largest gap between the bounds | 0.015 | 0.010 | yes |

## Propositions 19 and 20(iii): what zeroing loses and what the repair keeps

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| shortfalls above the zeroed level | 0 | 0 | yes |
| repairs that keep less than zeroing | 0 | 0 | yes |
| repairs with a conflict left | 0 | 0 | yes |
| images with a conflict | - | 120 | yes |

## Tables S10, S16 and S24: statistics recomputed from the reported per-seed values

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| paired 95% intervals that differ, of 32 | 0 | 0 | yes |
| family by count interaction, crowdhuman | -0.12 [-0.31, 0.07] | -0.12 [-0.31, 0.07] | yes |
| family by count interaction, coco | -0.05 [-0.13, 0.03] | -0.05 [-0.13, 0.03] | yes |
| Shapley value of F | 0.66 | 0.663 | yes |
| Shapley value of S | 0.73 | 0.733 | yes |
| Shapley value of R | 0.25 | 0.248 | yes |
| Shapley value of C | 0.20 | 0.200 | yes |
| Shapley value of U | 0.14 | 0.135 | yes |
| interaction index of F and S | -0.35 | -0.35 | yes |
| Holm-adjusted p, CrowdHuman, recipe | 1e-07 | 1e-07 | yes |
| Holm-adjusted p, CrowdHuman, family | 7e-04 | 7e-04 | yes |
| Holm-adjusted p, COCO, recipe | 1e-05 | 1e-05 | yes |
| Holm-adjusted p, COCO, family | 7e-02 | 7e-02 | yes |
| Holm-adjusted p, CrowdPose OKS AP, family | 9e-03 | 9e-03 | yes |
| Holm-adjusted p, OCHuman mask AP, family | 2e-02 | 2e-02 | yes |

## Implementation: the compiled kernel against the reference

| Quantity | Expected | Computed | Agrees |
|---|---|---|---|
| images with a different chain, partner, support pair or free set | 0 | 0 | yes |
