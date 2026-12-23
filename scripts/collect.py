"""Gather the metrics of ``runs/<dataset>/<recipe>_s<seed>`` into one table and two archives."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mocs.stats import paired_interval  # noqa: E402

REFERENCES = ("control", "astar_full", "asharp_full")
"""Recipes against which every other one is contrasted, when they were run."""
LARGE = {".pt", ".json"}
"""Suffixes that only the full archive carries (predictions and checkpoints); the small result files are listed below."""
RESULTS = {"metrics.json", "diagnostics.json"}


def read(folder: Path) -> dict[str, dict[int, dict]]:
    """``{recipe: {seed: metrics}}`` of one dataset, in the order of recipe names and seeds."""
    out: dict[str, dict[int, dict]] = {}
    found = [(*re.fullmatch(r"(.+)_s(\d+)", p.parent.name).groups(), p) for p in folder.glob("*_s*/metrics.json")]
    for recipe, seed, path in sorted(found, key=lambda entry: (entry[0], int(entry[1]))):
        metrics = json.loads(path.read_text())
        deficit = path.with_name("diagnostics.json")
        if deficit.exists():
            found = json.loads(deficit.read_text())["deficit"]
            metrics |= {"deficit_geometric": found["geometric"], "deficit_competition": found["competition"]}
        out.setdefault(recipe, {})[int(seed)] = metrics
    return out


def table(dataset: str, runs: dict[str, dict[int, dict]]) -> list[str]:
    """Markdown section of one dataset: means over seeds, then paired contrasts of the primary metric."""
    primary = "AP_COCO" if dataset == "coco" else "AP_glob_100"
    keys = [k for k in next(iter(next(iter(runs.values())).values())) if k != "images"]
    lines = [f"## {dataset}", "", "| recipe | seeds | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
    for recipe, seeds in runs.items():
        cells = [f"{np.mean([m[k] for m in seeds.values()]):.2f}" for k in keys]
        lines.append(f"| {recipe} | {len(seeds)} | " + " | ".join(cells) + " |")
    lines += ["", f"Paired differences of {primary} with 95% t-intervals over the common seeds:", ""]
    references = [r for r in REFERENCES if r in runs]
    lines += ["| recipe | " + " | ".join(f"minus {r}" for r in references) + " |", "|---|" + "---|" * len(references)]
    for recipe, seeds in runs.items():
        row = []
        for reference in references:
            common = sorted(set(seeds) & set(runs[reference]))
            if reference == recipe or not common:
                row.append("")
                continue
            a, b = (np.array([r[s][primary] for s in common]) for r in (seeds, runs[reference]))
            row.append(str(paired_interval(a, b)) if len(common) > 1 else f"{(a - b).mean():+.2f}")
        lines.append(f"| {recipe} | " + " | ".join(row) + " |")
    return [*lines, ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--datasets", nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    lines, rows = ["# Summary", ""], []
    for dataset in args.datasets:
        runs = read(args.runs / dataset)
        if not runs:
            lines += [f"## {dataset}", "", "No finished run.", ""]
            continue
        lines += table(dataset, runs)
        rows += [{"dataset": dataset, "recipe": r, "seed": s, **m} for r, seeds in runs.items() for s, m in seeds.items()]
    summary, listing = args.output / "summary.md", args.output / "summary.csv"
    summary.write_text("\n".join(lines))
    if rows:
        columns = list(dict.fromkeys(k for row in rows for k in row))
        with listing.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, columns)
            writer.writeheader()
            writer.writerows(rows)
    print(summary.read_text())

    files = [p for d in args.datasets for p in sorted((args.runs / d).rglob("*")) if p.is_file()]
    small = [p for p in files if p.name in RESULTS or p.suffix not in LARGE]
    extra = [p for p in (summary, listing) if p.exists()]
    for name, members in (("mocs_minimal.zip", small), ("mocs_full.zip", files + sorted(Path("logs").glob("*")))):
        with zipfile.ZipFile(args.output / name, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in [*extra, *members]:
                archive.write(path)
        print(args.output / name, f"{len(members) + len(extra)} files")


if __name__ == "__main__":
    main()
