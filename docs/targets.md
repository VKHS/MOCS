# Which valid target: chains of bases and the projection

[Documentation index](README.md) · before: [The matching oracle](oracle.md) · next: [The training recipe](recipe.md)

**Code** [`chains.py`](../mocs/core/chains.py), [`projection.py`](../mocs/core/projection.py), [`program.py`](../mocs/core/program.py), [`certificate.py`](../mocs/core/certificate.py), [`assignment.py`](../mocs/core/assignment.py) · **Statements** Theorem 2, Propositions 3 to 6, 10 to 14 and 21, Lemma 1

- [Ties leave a choice](#ties-leave-a-choice)
- [Valid targets are chains of bases](#valid-targets-are-chains-of-bases)
- [The valid target nearest the predictions](#the-valid-target-nearest-the-predictions)
- [How one component is solved](#how-one-component-is-solved)
- [Certificates](#certificates)
- [Four generators](#four-generators)
- [Partners that hold at every threshold](#partners-that-hold-at-every-threshold)
- [Stability, fit and drift](#stability-fit-and-drift)
- [Two orders can sustain themselves](#two-orders-can-sustain-themselves)
- [Targets with one partner per hypothesis](#targets-with-one-partner-per-hypothesis)
- [In code](#in-code)

## Ties leave a choice

Under the COCO profile a gain takes one of eleven values, so several hypotheses often tie at a step of the oracle. A *convention* is a strict order that decides which one is executed. Every convention gives an AP-optimal target. The method has to pick one, and it picks the one that asks the least of the current predictions.

## Valid targets are chains of bases

A *basis* at threshold $`u`$ is a set of $`r_u(E)`$ hypotheses that can all be matched at once. A *chain of bases* takes one basis per threshold, nested:

```math
B_{u_k}\subseteq\dots\subseteq B_{u_2}\subseteq B_{u_1},\qquad T_B(i)=\sum_u\omega_u\mathbf 1\{i\in B_u\}.
```

**Theorem 2.** The targets that the oracle can return, over all conventions, are exactly the targets $`T_B`$ of the chains of bases. Moreover:

- Hypotheses that share no reachable object do not interact. The image splits into *co-feasibility components* at the lowest threshold, and each is labelled on its own.
- Inside a component, every valid target has the same multiset of levels. Only their holders differ.
- Every valid target attains the AP of Theorem 1, and it is a fixed point: run the oracle in the order of $`T`$ and $`T`$ comes back.

A chain needs one integer per hypothesis, the depth $`d(i)`$ of the last basis that contains it, so $`B_{u_j}=\{i:d(i)\ge j\}`$ and $`T(i)=\Theta_{d(i)}`$. All generators, the compiled kernel and the certificates exchange this vector. `is_chain_of_bases(graph, depth)` tests it with one matching per threshold.

![Three valid targets of three hypotheses on a simplex, and the chain of bases behind each](figures/fig06_valid_targets.png)

**Figure 6.** Hypotheses a, b and d on objects A and B have three valid targets. (a) All carry the same level mass, so they lie on one plane, and cross-entropy is linear on it. (b) The chain of bases behind each. All have the levels 0.9 and 0.2 and differ in who carries them.

## The valid target nearest the predictions

Let $`p_i`$ be the current probabilities and $`z_i=\mathrm{logit}\,p_i`$. Cross-entropy is affine in its target:

```math
\sum_i \mathrm{BCE}(p_i,T_i)=-\langle T,z\rangle-\sum_i\log(1-p_i)=\sum_i\mathrm{KL}(T_i\Vert p_i)+\sum_i H(T_i).
```

The entropy term is the same for all valid targets, because they share their levels. So the valid target nearest the predictions, in KL divergence and in training loss alike, maximizes a linear function (Proposition 4):

```math
T^{\sharp}(p)\in\arg\max_{T\in\mathcal T}\ \langle T,z\rangle .
```

The obvious heuristic is the oracle in the order of the scores, the *self-consistent* target $`T^*`$. It usually equals $`T^{\sharp}`$, and it can miss it. In Figure 6, a and b have IoU 0.905 with A, b has 0.56 with B, and d has 0.667 with A; the scores are 0.60, 0.55 and 0.99:

| Target | a | b | d | $`\langle T,z\rangle`$ |
|---|---|---|---|---|
| greedy $`T^*`$ | 0.9 | 0.2 | 0 | 0.4051 |
| projection $`T^{\sharp}`$ | 0 | 0.9 | 0.2 | 1.0996 |

The greedy gives A to a at the high thresholds because a scores more than b, and then the confident d never enters. A better valid target always differs from $`T^*`$ on at least three hypotheses (Proposition 11), so no pairwise swap finds it.

## How one component is solved

![Flow chart of the component solver: greedy chain, structural tests, exchange presolve, component program, branching, certified gap](figures/fig07_solver.png)

**Figure 7.** Most components never reach a linear program. The shares are those reported in the paper.

**1. Greedy chain.** Algorithm 1 under the scores gives $`T^*`$, a valid target and the first incumbent.

**2. Structural tests.** $`T^*`$ is the projection, and the component is closed, when one of these holds:

| Test | Reason | Label in the statistics |
|---|---|---|
| one object | the best-scored hypothesis at the top threshold carries the level | `one_object` |
| one run of equal levels | the chain is a single basis, and the matroid greedy is optimal for it | `one_run` |
| the unconstrained greedy bases nest | every term of the objective is at its own maximum | `nested` |
| only one chain exists | at every threshold the extension has no choice | `forced` |

**3. Exchange presolve.** This step is an addition of the repository; it changes no result. Hypothesis $`b`$ *dominates* $`a`$ when its logit is no smaller and it reaches every object at least as deep. If the dominators of $`a`$ already span $`a`$ at the lowest threshold, then every chain that uses $`a`$ leaves out some dominator $`b`$ on a circuit through $`a`$. Handing the depth and the partners of $`a`$ to $`b`$ keeps the chain valid and cannot lower $`\langle T,z\rangle`$. Such hypotheses are removed before the program is built, which matters because a trained head surrounds each object with near-duplicates.

**4. Component program.** With $`x_{ij}`$ for "hypothesis $`i`$ is in the basis at $`u_j`$" and $`y_{igj}`$ for the matching that proves it:

```math
\begin{aligned}
\max\ &\textstyle\sum_j\omega_j\sum_i z_i x_{ij}\\
\text{s.t.}\ &\textstyle\sum_g y_{igj}=x_{ij} &&\text{a member of the basis is matched}\\
&\textstyle\sum_i y_{igj}\le1 &&\text{an object is used once}\\
&\textstyle\sum_i x_{ij}=r_j &&\text{the set is a basis}\\
&x_{i,j+1}\le x_{ij} &&\text{the bases are nested}
\end{aligned}
```

Its integral points are exactly the chains of bases. When the optimum is integral, the search ends at the root. With two thresholds it always is (Proposition 12: a weighted matroid intersection). With five or more, fractional optima exist but are rare; `tests/fractional_components.json` keeps thirteen of them for the tests.

**5. Branch and bound.** The fractional $`x_{ij}`$ with the largest $`\omega_j|z_i|`$ is fixed to 1 and to 0, best bound first. LP-order rounding turns every fractional solution into a valid chain, which supplies incumbents. The search stops when the tree closes, after `node_cap` nodes, or `time_cap` seconds after the root program.

**6. Output.** Always a valid chain, with a certified gap

```math
\gamma_C=\text{largest validated bound of an open node}-\langle\tilde T,z\rangle\ \ge\ \langle T^{\sharp}-\tilde T,z\rangle ,
```

which is the most training loss, in nats, that the returned target $`\tilde T`$ can cost against $`T^{\sharp}`$. It is zero at closure.

## Certificates

No bound is read off the floating-point solver. For *any* vector $`y`$ with nonnegative entries on the inequality rows, weak duality gives

```math
\max c^\top v\ \le\ b^\top y+\sum_k\max\{\ell_k\rho_k,\,h_k\rho_k\},\qquad \rho=c-A^\top y,
```

where $`\ell,h`$ are the variable bounds of the node. The solver's dual is rounded onto an integer grid, logits are stored on a decimal grid of $`10^{-9}`$, and the right-hand side is evaluated in integer arithmetic. An empty node is proved empty the same way, with a negative bound on the zero objective.

`SolverOptions(keep_certificate=True)` stores the component, the chain and one dual vector per leaf of the search tree. `check_certificate` then verifies everything from the stored data alone, with its own matching routine and its own construction of the rows: the chain is a chain of bases, the leaves partition the root box, and every leaf is bounded.

Proposition 21 covers the rounding of the logits: if each stored logit is within $`\varepsilon`$, a target certified within $`\gamma`$ for the stored logits is within $`\gamma+2\varepsilon\Lambda`$ for the true ones, where $`\Lambda=\sum_u\omega_ur_u(E)`$.

## Four generators

All four return valid targets. `target` in the recipe selects one.

| `target` | What it does | Certificate | CrowdHuman AP, reported |
|---|---|---|---|
| `greedy` | $`T^*`$, the oracle in the order of the scores | none | 48.66 |
| `step_deviation` | local search over the oracle's trajectory, up to three rounds | none | 48.97 |
| `lp_order` | root program only, then the oracle in the order of the fractional levels, the better of that and $`T^*`$ | gap to the root bound | 48.96 |
| `projection` | the search above, MOCS | $`\gamma_C`$ | 48.98 |

LP-order rounding equals the projection whenever the root program is integral. It is the choice when training time matters more than the certificate.

## Partners that hold at every threshold

A carrier also needs a box to regress to. Reading the partner when a hypothesis enters the oracle is not enough: a later hypothesis can re-pair it at lower thresholds.

![Coherent matchings of the two-person example, what happens when a box drifts onto its top partner, and the hinge that prevents it](figures/fig08_partners.png)

**Figure 8.** (a) The coherent matchings of the two boxes of Figure 1, with the top partner and the support pairs of p. (b) When p moves toward A alone, it leaves B at 0.60 after a third of the way, and the level of q falls from 0.3 to 0.2. (c) The hinge on the support pairs vanishes once B is safe at every threshold that needs it.

The *coherent family* $`(\mu_u)`$ starts from a maximum matching of the basis at the highest threshold and extends it downward along shortest augmenting paths. An object changes hands only where a new carrier forces it. From this family the method reads:

- the **top partner** $`g^+(i)`$, the object of $`i`$ at the highest threshold it carries. The box is regressed toward it.
- the **support pairs** $`\Sigma(i)=\{(u,\mu_u(i)):\mu_u(i)\ne g^+(i)\}`$, the other objects $`i`$ must stay feasible for. A hinge keeps them.

**Proposition 13.** If an update keeps every carrier feasible for its top partner and every hinge at zero, and no other hypothesis raises a rank, then the same matchings and the same chain stay valid.

## Stability, fit and drift

**How close must scores be?** Any score within half a level gap, $`\max_i|\hat s_i-T(i)|<\omega_{\min}/2`$, reproduces the target under every tie rule and ranks optimally at every budget; if the bound holds across images, it maximizes AP (Proposition 10). Under the COCO profile the margin is 0.05.

**How much can a stale target cost?** Targets are computed on the boxes of step $`t`$ and the network moves to step $`t+1`$. For the $`K`$ highest predictions $`\hat S_K`$,

```math
0\le V_{t+1,K}-F_{t+1}(\hat S_K)\le\sqrt{K\,D(T_t,p)}+2\eta_t ,\qquad D(T,p)=\sum_i\mathrm{KL}(T_i\Vert p_i),
```

a fit term plus a drift term. $`\eta_t`$ is bounded by a certificate that needs no matching: add up, for every hypothesis, the weight of the thresholds at which its set of feasible objects changed, and take the $`K`$ largest sums (Proposition 3). [`drift.py`](../mocs/diagnostics/drift.py) computes all of it.

**Does training on an approximate target descend?** If a step lowers the loss toward $`\tilde T_t`$ by $`d_t`$, then the objective $`J(\theta)=\min_{T\in\mathcal T}\sum_i\mathrm{BCE}(p_{\theta,i},T_i)`$ satisfies $`J(\theta_{t+1})\le J(\theta_t)+\sum_C\gamma_C-d_t`$ on the frozen candidates of that step (Lemma 1).

## Two orders can sustain themselves

The projection rewards the order the head already has. When a head cannot tell two scenes apart, more than one order can be stable.

![Gradient flow of two logits with two fixed points, their loss and coverage, and the condition for the worse order to be stable](figures/fig17_self_consistency.png)

**Figure 17.** One object worth level $`q=0.4`$ is reached by b in every scene and by a in 60% of them. Both orders end in a fixed point; "b first" has the lower loss and the larger coverage. In general "a first" is stable exactly when $`P_a>P_b/2`$ (Proposition 5).

So the target settles which ranking is optimal on the given candidates. Which fixed point training reaches is an empirical matter, and the paper measures it with matched controls.

## Targets with one partner per hypothesis

The controls fix one partial matching and score each matched hypothesis by the ladder of its partner, $`w(i,g)=\Theta_{\mathrm{depth}[i,g]}`$.

| Control | Which assignment |
|---|---|
| $`A^*`$ | maximum weight, ties by the larger score |
| $`A^{\sharp}`$ | among the maximum-weight assignments, the one whose target is nearest the predictions |

Both are lexicographic problems that one assignment with weights $`\Lambda w+\text{secondary}`$ solves exactly (`lexicographic_assignment`). MOCS minus $`A^{\sharp}`$ therefore isolates the *family* of targets, at the same selection principle.

![Recipe files with the parts each switches on, and six targets on two scenes](figures/fig12_controls.png)

**Figure 12.** (b) On three overlapping persons the best assignment reaches level mass 1.7, the chains of bases 1.9. (c) On the example of Figure 6, the assignments and both chains have mass 1.1, and only the projection gives the confident d a level.

A component is *expressible* when one of its matchings is maximum at every threshold. A one-partner score can be a valid target only then (Proposition 6). `is_expressible` decides it by an integer program and confirms the answer combinatorially. What the family leaves on a fixed list is measured by the headroom tool, see [Diagnostics](diagnostics.md#headroom-of-one-partner-targets). Even on an expressible component the projection can lie nearer to the predictions than every assignment target (Proposition 14).

## In code

```python
import numpy as np

from mocs import scenes
from mocs.core.certificate import check_certificate
from mocs.core.chains import enumerate_chains
from mocs.core.profile import Profile
from mocs.core.projection import SolverOptions, project_component
from mocs.core.target import matching_target

profile = Profile.ap()
example = scenes.greedy_misses()  # hypotheses a, b, d on objects A, B
graph, z = example.graph(profile), example.logits

greedy = matching_target(graph, profile, z, generator="greedy")
projected = matching_target(graph, profile, z)
assert greedy.levels.round(6).tolist() == [0.9, 0.2, 0.0]
assert projected.levels.round(6).tolist() == [0.0, 0.9, 0.2]
assert projected.partner.tolist() == [-1, 0, 0]  # both carriers regress to A
assert projected.support.tolist() == [[1, 1, 1], [1, 2, 1]]  # b must also hold B at 0.50 and 0.55

best = max(float(profile.level_of(d) @ z) for d in enumerate_chains(graph))
assert np.isclose(best, projected.levels @ z)

solved = project_component(graph, profile, z, options=SolverOptions(keep_certificate=True))
verdict = check_certificate(solved.certificate)
assert verdict.accepted and verdict.gap <= 1e-8
```

For whole images use `mocs.core.engine.label_image` on a `SparseLadder`. It runs the compiled kernel, returns the same `ImageTarget`, and falls back to the Python reference when no compiler is available.
