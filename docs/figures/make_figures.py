"""Draw the documentation figures.

python docs/figures/make_figures.py              # all figures
python docs/figures/make_figures.py overview     # some of them
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import artifact
import computed
import diagrams
import results
from style import Canvas, save, setup

FIGURES = {
    # the design
    "overview": diagrams.overview,
    "architecture": diagrams.architecture,
    "head": diagrams.head,
    "training_step": diagrams.training_step,
    # the target
    "oracle": diagrams.oracle,
    "valid_targets": computed.valid_targets,
    "solver": diagrams.solver,
    "partners": computed.partners,
    "effective_target": diagrams.effective,
    # the recipe
    "losses": diagrams.losses,
    "second_hypothesis": diagrams.second_hypothesis,
    "controls": computed.controls,
    "hosts": diagrams.hosts,
    "code_map": diagrams.code_map,
    # analysis and measurements
    "deficit": computed.deficit,
    "sharing": computed.sharing,
    "self_consistency": computed.self_consistency,
    "diagnostics": computed.diagnostics,
    "cost": computed.cost,
    # values reported in the paper
    "results_boxes": results.results_boxes,
    "results_ablation": results.results_ablation,
    "results_regimes": results.results_regimes,
    # the synthetic artifact test
    "artifact": artifact.artifact,
    "artifact_scenes": artifact.artifact_scenes,
}
"""Name and drawing function; the order gives the figure numbers."""


def main(names: list[str]) -> int:
    setup()
    unknown = sorted(set(names) - set(FIGURES))
    if unknown:
        print(f"unknown figures {unknown}; known: {list(FIGURES)}")
        return 2
    problems = 0
    for number, (name, draw) in enumerate(FIGURES.items(), start=1):
        if names and name not in names:
            continue
        start = time.perf_counter()
        drawn = draw()
        figure = drawn.figure if isinstance(drawn, Canvas) else drawn
        for problem in drawn.check() if isinstance(drawn, Canvas) else []:
            problems += 1
            print(f"  {name}: {problem}")
        path = save(figure, f"fig{number:02d}_{name}")
        print(f"{path.name}  {time.perf_counter() - start:.1f} s")
    return int(problems > 0)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
