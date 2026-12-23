# Synthetic artifact test

[Repository](../../README.md) · [Verification](../../docs/verification.md)

Two tests on invented data. They ask whether this code computes what the method defines, from one box to the finished table. They are functional tests: no number here measures how well the method detects.

| Test | What it covers | What checks it | Time |
|---|---|---|---|
| [Stored scenes](#stored-scenes) | 17 small scenes with everything the package computes on them | [`verify.py`](verify.py) solves every scene again by looking at every case | 1 second |
| [Synthetic job](#synthetic-job) | the complete chain on rendered crowds: train, decode, diagnose, evaluate, collect | [`check_job.py`](check_job.py) computes every number of the job again | 8 minutes, then 10 seconds |

```bash
python validation/synthetic/verify.py    # the stored scenes
SYNTHETIC=1 bash scripts/run_all.sh      # the job on a CPU, checked at its end
```

Both checkers need Python 3.10 or later and nothing else, and share no code with the package. The job needs no download.

![Two programs solve the stored scenes and are compared; a second checker follows the chain of the synthetic job](../../docs/figures/fig23_artifact.png)

**Figure 23.** (a) The stored scenes. (b) The synthetic job.

## Stored scenes

| File | Contents |
|---|---|
| [`scenes.json`](scenes.json) | the inputs: objects, hypotheses, scores, positives of the host |
| [`records/`](records) | one file per scene with the results of the package |
| [`together.json`](together.json) | results over all scenes: average precision, diagnostics, two training iterations |
| [`SHA256SUMS`](SHA256SUMS) | hashes of these files |
| [`generate.py`](generate.py) | writes them with the package; `--output FOLDER` writes a second copy elsewhere |
| [`verify.py`](verify.py) | checks them without the package |

### The scenes

Boxes have whole-pixel corners, so every overlap is a fraction and "0.65" can mean exactly 13/20. No logit occurs twice, so nothing depends on how a tie is broken.

![The seventeen scenes with their objects, hypotheses and levels](../../docs/figures/fig24_artifact_scenes.png)

**Figure 24.** The scenes. A box with a level is drawn solid, and the level stands below the picture.

| Scene | What it shows |
|---|---|
| 01 one object | Duplicates of one object. The best placed box carries the level, not the best scored one. The host's positive is another box and keeps the host's target (exception 1). |
| 02 on the thresholds | Ten boxes that overlap their objects by exactly 0.50, 0.55, …, 0.95. A pair on a threshold is feasible there. |
| 03 two people | Up to 0.60 box p has to take B so that q can have A; above, p holds A. One regression partner and three support pairs for p. |
| 04 three in a row | When b enters at 0.55, c moves from B to C. No assignment of one object per box reaches the same level mass. |
| 05 confident miss | The oracle in the order of the scores leaves the most confident box without a level. The valid target nearest the predictions gives it one. |
| 06 identical boxes | Three identical boxes between two persons. Two are true positives, so two carry a level; the third adds nothing. |
| 07 two classes | One box executes as a person and as a horse and keeps the larger level (exception 2). |
| 08 false alarms | One horse and four false alarms. The sorting term takes the four best scored background boxes of the category in the whole batch and leaves two out. |
| 09 no objects | An image without objects. Its boxes count as errors, and the pooled sorting term ranks the levels of the other images above them. |
| 10 below the floor | Two boxes score below 0.001. One is a positive of the host and is admitted; the other stays out and leaves an object unreached. |
| 11 branching | A table of similarities. The linear program has a fractional optimum 0.035 nats above the best valid target, so the solver branches. |
| 12 one valid target | A confident duplicate beside a better placed box. The best pair of boxes at the lower thresholds belongs to no valid target. |
| 13 second boxes | Where the second hypotheses of three anchors are sent, one of them nowhere. |
| 14 free though matched | A second box is sent to an object that the primaries' matching holds at every threshold, because another matching of the same size leaves it out. |
| 15 to 17 crowds | Drawn at random: nine boxes on five persons; five anchors with two boxes each; persons and horses together. |

### What a record holds

| Entry | Meaning | How the checker gets it |
|---|---|---|
| `ladder`, `left_out` | overlaps, and the number of thresholds each pair reaches; the same for boxes that are not listed | fractions |
| `executed` | order in which Algorithm 1 executes the hypotheses | matching numbers of all subsets by Hall's condition, confirmed from the side of the objects |
| `level` | target of every hypothesis: `released` by the host, `assigned` ($`A^*`$), `assigned_nearest` ($`A^\sharp`$), `greedy` ($`T^*`$), `projected` ($`T^\sharp`$), `effective`, `strict` | list of all valid targets; best of all matchings; the two exceptions rule by rule |
| `objective` | $`\langle T, z\rangle`$ of the greedy and the projected target | largest value over the list of all valid targets |
| `assignment` | pairs behind the two assignment targets | no other matching has a better sum |
| `thresholds` | per threshold: rank, matching, free objects, unreached objects, objects lost to filtering and to competition, hits under both matchers | set by set; the matchings must cover their basis, keep every object of the stricter threshold and change as few partners as possible |
| `partner`, `support` | regression partner and support pairs | read off the matchings |
| `components` | members, number of valid targets, how the solver closed it, remaining gap, and the proof: dual prices of every leaf in units of $`10^{-10}`$ nats | counted by enumeration; the bound follows from the prices by weak duality, without trusting the solver |
| `training` | what the box loss and the hinge see | from the targets above |
| `second_boxes` | reference matching of the primaries, free objects, destinations | free objects of the primaries, gate by gate |

`together.json` holds AP for two rankings, two matchers and two budgets, the gap accounting, the candidate deficit, the wedge share, and for two training iterations the normalizer, the three loss terms and the gradient of every logit. The checker computes AP and the shares from their definitions, the losses from the formulas in double precision, and the gradient by central differences.

Besides the values it decides four statements of the paper on these scenes by looking at every case: Propositions 1 and 2, Theorems 1 and 2.

### How much the checker notices

[`tests/test_synthetic_artifact.py`](../../tests/test_synthetic_artifact.py) runs with the test suite:

- the package writes the same files again, with the compiled kernel and with the Python reference;
- `pycocotools`, a third implementation, gives the stored AP of the official matcher;
- each stored value is changed in turn, and the checker objects every time;
- a changed price loosens a proof or is refused, and never proves less than the best valid target;
- a changed logit, box corner or similarity contradicts the records;
- the generator runs with 28 deliberate mistakes in the package, such as single precision overlaps, matchings that do not hang together, a wrong probability floor or second boxes sent to the nearest object; the checker finds each of them.

## Synthetic job

`python -m mocs synthesize --output datasets/synthetic` draws 128 training and 24 validation images from a seed. People stand in overlapping groups and keep their full box where others hide them. Some reach over the border, some images show a far crowd that is annotated as one ignore region, and some show nobody.

`SYNTHETIC=1 bash scripts/run_all.sh` then runs the same chain as the real datasets: a base detector (YOLO26-n from random weights, 40 epochs), four recipes with two seeds fine-tuned from it, decoding, diagnosis, evaluation, the summary table and both archives. Nothing is downloaded.

`check_job.py` reads the files that this leaves behind:

| Topic | What is checked |
|---|---|
| dataset | size of every picture, label files against annotations, whole-pixel boxes inside the picture, no picture twice |
| settings | recipe, seed and starting weights of every run against its name |
| training log | one row per epoch; counts that fit together and fit the recipe; levels in steps of 0.1 |
| predictions | known picture and category, inside the picture, ranked, above the floor |
| metrics | AP under both matchers, AP50, MR⁻² and the Jaccard index, computed again from annotations and predictions |
| diagnostics | gap accounting, oracle, candidate deficit, non-expressible mass and wedge share, computed again |
| summary | every mean and every paired interval |
| archives | members of both archives, byte by byte |

A missing run, file or value is a failure. The checker prints the AP of the runs and does not judge it: the numbers describe drawings.

```bash
RECIPES="control mocs" SEEDS=0 SYNTHETIC=1 bash scripts/run_all.sh                        # a shorter job
python validation/synthetic/check_job.py FOLDER --recipes control mocs --seeds 0          # check it again, or elsewhere
```

[`tests/test_synthetic_job.py`](../../tests/test_synthetic_job.py) runs a small job through the same script, decodes a checkpoint a second time and compares the predictions, and changes 29 things in the finished job, from a box moved by one pixel to an archive without one member. The checker finds each of them.
