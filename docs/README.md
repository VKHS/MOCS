# Documentation

Read the pages in this order for the full method, or start from the question you have.

| Page | Answers |
|---|---|
| [The matching oracle](oracle.md) | What is one score per box worth, and why does a greedy rule find the best scores? |
| [Which valid target](targets.md) | Many targets are optimal. Which one is trained toward, how is it computed, and what is certified? |
| [The training recipe](recipe.md) | What happens in one iteration, from admitted boxes to gradients? What does every setting do? |
| [Architecture](architecture.md) | What attaches to YOLO26, layer by layer, and what stays as released? |
| [The second hypothesis](second_hypothesis.md) | What if boxes are missing? How does MOCS-2 place and score a second box per anchor? |
| [Other hosts and stage D](hosts.md) | How do D-FINE, DEIM, DINO or another detector use it? What does the optional teacher do? |
| [Diagnostics](diagnostics.md) | What can be learned from predictions and annotations before training? |
| [Implementation](implementation.md) | Which module does what, how fast is it, and which choices were made in the code? |
| [Reported results](results.md) | What does the paper report? |
| [Reproduction](reproduction.md) | How do I install, convert data, train, monitor and collect? |
| [Verification](verification.md) | How do I know that the code does what the paper says? |
| [Synthetic artifact test](../validation/synthetic/README.md) | What does the code compute on scenes small enough to solve by hand, and on rendered crowds? |
| [Figures](figures/README.md) | All figures with their captions, and how to redraw them |

## Vocabulary

| Term | Meaning |
|---|---|
| hypothesis | one anchor–class pair with a box and a score |
| rank at a threshold | number of objects that can be matched at once |
| level | value of an executed hypothesis: the total weight of the thresholds at which it raises the rank |
| carrier | hypothesis with a positive level |
| dominated | reaches an object but adds nothing after the others |
| chain of bases | one maximum matchable set per threshold, nested; the description of a valid target |
| projection | the valid target nearest the current predictions |
| certified gap | proven upper bound, in nats, on what a returned target can cost against the projection |
| top partner, support pairs | the object a carrier is regressed to, and the objects it must keep in reach at lower thresholds |
| free set | objects that one more hypothesis would have to reach |
| candidate deficit | share of the object–threshold mass that no ranking of a list can match |
| host | the detector whose head is trained |
| control | the host's released target under the same schedule |
