# Verification

[Documentation index](README.md) · before: [Reproduction](reproduction.md)

- [Four layers](#four-layers)
- [Statements and instances](#statements-and-instances)
- [Synthetic artifact test](#synthetic-artifact-test)
- [Software tests](#software-tests)
- [Measurements made with this repository](#measurements-made-with-this-repository)
- [What is not part of the repository](#what-is-not-part-of-the-repository)

## Four layers

| Layer | Question | Command | Time on one core |
|---|---|---|---|
| statements | Does the package reproduce the instances the paper prints, and do its propositions hold on enumerated cases? | `python -m mocs verify --output validation` | 1 minute |
| artifact | Does a second program, written without this package, arrive at the same values? | `python validation/synthetic/verify.py` | 1 second |
| software | Do the modules, the host integration, the trainer and the scripts behave as documented? | `python -m pytest` | 4 minutes |
| execution | Does the complete chain run on this machine, and are its numbers right? | `SYNTHETIC=1 bash scripts/run_all.sh`, or `SMOKE=1` with COCO8 | 8 minutes, 2 minutes |

The statement report is in [`validation/REPORT.md`](../validation/REPORT.md): 149 quantities, all in agreement, with the compiled kernel and on the Python reference alone (`MOCS_NATIVE=0`). Of these, 142 are compared with a value that the paper prints or that a statement implies. Seven are counts, marked with a dash, that show how often an enumeration met the case it is about. The same checks are part of the test suite.

## Statements and instances

Run one check with `python -m mocs verify --only <name>`.

**Instances printed in the paper.** Coordinates in, printed numbers out.

| Check | Statement | Recomputed |
|---|---|---|
| `ladder_of_matchings` | Figure 1(a) to (d) | IoUs, ranks, executed gains, assignment, hits under both matchers |
| `greedy_misses` | Figure 1(e), Table S22 | greedy and projected target, both objective values, both losses, certificate |
| `missing_hypothesis` | Figure 1(f), Proposition 7(i) | value of a new hypothesis, deficits before and after |
| `copies` | Figure 1(g), Corollary 5 | levels of identical boxes |
| `effective_example` | Figure 4, Algorithm S1 | three targets, normalizer, loss shares, support pairs, conflict shortfall |
| `ignore_regions` | Proposition 2 | 44.49 and 45.33 AP |
| `admission` | Theorem 1 | 50.00 and 75.25 AP |
| `single_partner` | Proposition 6 | 42.72, 45.25, 46.83, 35.84 and 36.93 AP |
| `chain_preservation` | Proposition 13 | support pairs, 0.5873, level 0.3 to 0.2 |
| `prediction_nearest` | Proposition 14 | three valid targets, 2.4 nats, combined weights |
| `self_consistent_orders` | Proposition 5 | both fixed points, losses, coverage |
| `moves` | Proposition 8 | rank after one move, bound 1.5 against 1 |
| `slots` | Proposition 9(iii) | valid targets of two boxes on one slot |
| `routing` | Proposition 15 | exact IoUs, free sets, gain outside the free set |
| `repairs` | Proposition 20 | mass after zeroing and both repairs |
| `reported_statistics` | Tables S10, S16, S24 | 32 paired intervals, interactions, Shapley values, adjusted p-values |

**Enumerations and random instances.** The expected count of violations is zero.

| Check | Statement | Compared with |
|---|---|---|
| `small_families` | Proposition 1, Theorem 2(ii) | all 4096 nested families with 3 hypotheses, 2 objects and 3 thresholds, 6727 chains of bases |
| `pooled_optimality` | Theorem 1 | every ranking of small pooled lists |
| `projection_enumeration` | Proposition 4 | every valid target of 2000 components, and the certificate checker |
| `two_thresholds` | Proposition 12 | integrality of the root program |
| `stored_logits` | Proposition 21 | targets under rounded logits |
| `inexact_descent` | Lemma 1 | descent steps on certified targets |
| `local_optimality` | Proposition 11 | every improving target of random components |
| `stability` | Proposition 10 | perturbed scores |
| `official_below_exact` | Proposition 2 | every prefix of random rankings |
| `drift` | Proposition 3, Corollaries 1 and 2 | every subset of up to three hypotheses on moving instances |
| `two_representations` | Corollary 3 | one list under two similarities |
| `deficit_split` | Proposition 7(ii), Corollary 4 | direct counts, admission step by step |
| `reference_set` | Proposition 9(i), (ii) | changed second hypotheses, every valid target |
| `move_enumeration` | Proposition 8(ii) | exhaustive search |
| `greedy_placement` | Proposition 16 | the exact best configuration |
| `masks` | Proposition 17 | all 261,121 ordered pairs of 3 × 3 masks, all count triples up to 24 |
| `keypoints` | Proposition 18 | certified bounds |
| `conflicts` | Propositions 19 and 20(iii) | random multi-class images |
| `kernel_agreement` | implementation | the compiled kernel against the Python reference |

## Synthetic artifact test

![Two programs solve the stored scenes and are compared; a second checker follows the chain of the synthetic job](figures/fig23_artifact.png)

**Figure 23.** (a) Seventeen stored scenes, solved by the package and by a checker that shares no code with it. (b) The complete chain on rendered crowds, and the checker that computes every number of it again.

The statement report above runs on the package's own functions. The artifact test does not. Its scenes are small enough to look at every subset of the boxes, every valid target and every assignment, so [`verify.py`](../validation/synthetic/verify.py) needs neither augmenting paths nor a linear program nor a tensor library. It works on fractions, accepts a stored proof only through weak duality, and takes gradients as finite differences.

The tests turn the question around and ask what the checker would miss. They change every stored value, every input that has an effect, and 28 places in the package itself; the checker finds all of them. [The page of the test](../validation/synthetic/README.md) lists the scenes, the contents of the records and the checks.

## Software tests

| File | Covers |
|---|---|
| `test_statements.py` | every check above |
| `test_core.py` | profiles, graphs, oracle, chains, projection, tampered certificates, node caps, presolve, kernel against reference, assignments, effective target |
| `test_losses.py` | sorting term against automatic differentiation of the formula, memory, background sampling, coupling, hinge |
| `test_builder.py` | batched targets against the per-image reference, threads, empty images, destinations, OKS and mask kernels |
| `test_yolo26.py` | boxes, keypoints and masks: one training step reaches every weight; the control equals the released loss; coupling changes no value; 16-bit predictions change no similarity; uninstalling restores the released model; parameter counts |
| `test_decoder.py` | the criterion for decoder-based hosts |
| `test_training.py` | training through the host's trainer, export, restart with second layers, stage D |
| `test_evaluation.py` | official AP against `pycocotools`, both matchers, MR⁻², JI |
| `test_diagnostics.py` | census, keypoint bounds, wedge share, accounting, headroom, deficit, configurations, statistics |
| `test_data.py`, `test_cli.py`, `test_scripts.py` | converters, commands, the run script and the collector |
| `test_synthetic_artifact.py` | the stored scenes: written again by both code paths, AP against `pycocotools`, changed values, changed inputs, planted faults |
| `test_synthetic_job.py` | rendered crowds, a small job through the run script, predictions decoded a second time, 29 changes to its files |
| `test_docs.py` | links, figures and Python examples of this documentation, result tables against the stored values |

## Measurements made with this repository

Stored in [`validation`](../validation):

| File | Contents |
|---|---|
| `REPORT.md`, `report.json` | the statement report |
| `coco_val2017_census.json` | certified shareable mass of COCO val2017: 36,335 objects, 86,099 same-class pairs, 3.489% |
| `coco128_released_yolo26n.json` | evaluation, diagnosis and target statistics of the released YOLO26-n on COCO128 |
| `synthetic_crowds.json` | edits, routing rules and labelling times on synthetic crowds |
| `synthetic/` | the stored scenes and records of the [synthetic artifact test](#synthetic-artifact-test) |

They were made with the versions in [`requirements.txt`](../requirements.txt) on an Intel Xeon at 2.1 GHz.

## What is not part of the repository

Trained weights, prediction files and logs of the reported experiments are not included, and no recipe was trained at full scale while preparing this code. The tables under [Reported results](results.md) are the values of the paper. The training path itself is tested on small datasets, from the released checkpoint to the summary table.
