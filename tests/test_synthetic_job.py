"""The synthetic job: rendered crowds, the chained runs on them, and the checker that computes every number again."""

import csv
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("ultralytics")
Image = pytest.importorskip("PIL.Image")

from PIL import ImageDraw

from mocs.data.synthetic import OUTLINE, draw_person, synthesize

ROOT = Path(__file__).resolve().parents[1]
RECIPES, SEEDS = ["control", "mocs2"], [0, 1]


def load_checker():
    spec = importlib.util.spec_from_file_location("synthetic_job", ROOT / "validation" / "synthetic" / "check_job.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


checker = load_checker()


# -- the rendered crowds -------------------------------------------------------------------------------------------------
def test_a_figure_touches_all_four_edges_of_its_box():
    """What is painted and what is annotated are the same rectangle, for every size the crowds use."""
    for seed in range(200):
        rng = random.Random(seed)
        x, y, wide, high = rng.randint(0, 30), rng.randint(0, 20), rng.randint(8, 50), rng.randint(20, 110)
        picture = Image.new("RGB", (120, 160), (255, 0, 255))
        draw_person(ImageDraw.Draw(picture), (x, y, x + wide, y + high), rng)
        painted = (np.asarray(picture) != (255, 0, 255)).any(-1)
        rows, columns = np.flatnonzero(painted.any(1)), np.flatnonzero(painted.any(0))
        assert (columns[0], rows[0], columns[-1] + 1, rows[-1] + 1) == (x, y, x + wide, y + high)


def test_the_same_seed_gives_the_same_set(tmp_path):
    for name, seed in (("a", 3), ("b", 3), ("c", 4)):
        synthesize(tmp_path / name, train=6, val=4, size=96, seed=seed)
    files = [p.relative_to(tmp_path / "a") for p in sorted((tmp_path / "a").rglob("*")) if p.suffix in (".png", ".txt")]
    same = lambda a, b: [(tmp_path / a / f).read_bytes() == (tmp_path / b / f).read_bytes() for f in files]  # noqa: E731
    assert len(files) == 20 and all(same("a", "b")) and not all(same("a", "c"))
    synthesize(tmp_path / "a", train=2, val=2, size=96, seed=3)  # a smaller set leaves nothing of the larger one
    assert len(list((tmp_path / "a" / "images").rglob("*.png"))) == len(list((tmp_path / "a" / "labels").rglob("*.txt"))) == 4


def test_the_set_holds_the_cases_it_promises(tmp_path):
    """Overlapping people, people at the border, far crowds as ignore regions, and images without people."""
    synthesize(tmp_path, train=1, val=60)
    truth = json.loads((tmp_path / "annotations" / "val.json").read_text())
    people = {image["id"]: [] for image in truth["images"]}
    for a in truth["annotations"]:
        if not a["iscrowd"]:
            people[a["image_id"]].append(checker.corners(a["bbox"]))
    overlaps = [checker.iou(a, b) for boxes in people.values() for n, a in enumerate(boxes) for b in boxes[:n]]
    assert sum(v >= 0.5 for v in overlaps) >= 5 and max(map(len, people.values())) == 8
    assert any(not boxes for boxes in people.values()) and any(a["iscrowd"] for a in truth["annotations"])
    assert any(b[0] == 0 or b[2] == 192 for boxes in people.values() for b in boxes)
    picture = np.asarray(Image.open(tmp_path / "images" / "val" / truth["images"][0]["file_name"]))
    assert (picture == OUTLINE).all(-1).any()


# -- a small job ---------------------------------------------------------------------------------------------------------
def chain(folder: Path) -> subprocess.CompletedProcess:
    settings = {
        "SYNTHETIC": "1", "RECIPES": " ".join(RECIPES), "SEEDS": " ".join(map(str, SEEDS)), "SYNTHETIC_SIZE": "96",
        "SYNTHETIC_RENDER": "--train 16 --val 6 --seed 2", "SYNTHETIC_BASE": "epochs=3 batch=8", "EXTRA": "epochs=2 batch=8",
        "PYTHON": sys.executable, "SLURM_SUBMIT_DIR": str(folder), "YOLO_OFFLINE": "true",
    }  # fmt: skip
    command = ["bash", str(folder / "scripts" / "run_all.sh")]
    return subprocess.run(command, env={**os.environ, **settings}, cwd=folder, capture_output=True, text=True)


@pytest.fixture(scope="module")
def job(tmp_path_factory) -> Path:
    """The run script itself with two recipes, two seeds, one epoch and a few small images."""
    folder = tmp_path_factory.mktemp("job")
    for name in ("configs", "scripts", "validation", "mocs"):
        (folder / name).symlink_to(ROOT / name)
    done = chain(folder)
    errors = "\n".join(p.read_text()[-2000:] for p in sorted((folder / "logs").glob("*.err")))
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:] + errors
    assert "compared values agree" in done.stdout and "finished with 0 failed runs" in done.stdout
    return folder


@pytest.fixture
def copy(job, tmp_path) -> Path:
    """A copy whose files a test may change. Paths inside the dataset point to the original, which no checker reads."""
    for name in ("datasets", "runs", "logs", "outputs"):
        shutil.copytree(job / name, tmp_path / name)
    (tmp_path / "configs").symlink_to(ROOT / "configs")
    return tmp_path


def problems(folder: Path) -> list[str]:
    return checker.check(folder, RECIPES, SEEDS)[0]


def test_the_checker_accepts_a_job(job):
    """In isolated mode and without site-packages, so nothing but the standard library is in reach."""
    command = [sys.executable, "-I", "-S", str(ROOT / "validation" / "synthetic" / "check_job.py"), str(job)]
    done = subprocess.run([*command, "--recipes", *RECIPES, "--seeds", *map(str, SEEDS)], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    missing = subprocess.run([*command, "--recipes", *RECIPES, "mocs", "--seeds", "0", "1"], capture_output=True, text=True)
    assert missing.returncode == 1 and "mocs_s0: missing" in missing.stdout


def test_a_second_call_skips_finished_runs(job):
    before = {p: p.stat().st_mtime_ns for p in (job / "runs").rglob("*.pt")}
    done = chain(job)
    assert done.returncode == 0 and done.stdout.count("(finished)") == len(RECIPES) * len(SEEDS)
    assert {p: p.stat().st_mtime_ns for p in (job / "runs").rglob("*.pt")} == before


def test_the_checkpoint_gives_the_stored_predictions(job, tmp_path):
    """The one link the checker cannot follow without the detector: from the weights to the prediction file."""
    from mocs.data.lists import predict

    folder = job / "runs" / "synthetic" / "mocs2_s1"
    truth = job / "datasets" / "synthetic" / "annotations" / "val.json"
    again = json.loads(predict(folder / "weights" / "best.pt", truth, tmp_path / "again.json", imgsz=96).read_text())
    assert again == json.loads((folder / "predictions.json").read_text())


# -- changed files -------------------------------------------------------------------------------------------------------
def changed_json(name: str, change):
    def apply(folder: Path) -> None:
        content = json.loads((folder / name).read_text())
        change(content)
        (folder / name).write_text(json.dumps(content))

    return apply


def changed_text(name: str, old: str, new: str):
    def apply(folder: Path) -> None:
        text = (folder / name).read_text()
        assert old in text, f"{old!r} is not in {name}"
        (folder / name).write_text(text.replace(old, new, 1))

    return apply


def changed_cell(name: str, column: str, change):
    def apply(folder: Path) -> None:
        with (folder / name).open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows[-1][column] = change(rows[-1][column])
        with (folder / name).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    return apply


def without_member(folder: Path) -> None:
    path = folder / "outputs" / "mocs_full.zip"
    with zipfile.ZipFile(path) as archive:
        members = {n: archive.read(n) for n in archive.namelist()}
    members.pop("runs/synthetic/mocs2_s0/metrics.json")
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)


RUN, DATA = "runs/synthetic/mocs2_s0", "datasets/synthetic"
CHANGES = {
    "a box of the annotations moved by a pixel": changed_json(
        f"{DATA}/annotations/val.json", lambda c: c["annotations"][0]["bbox"].__setitem__(0, c["annotations"][0]["bbox"][0] + 1)
    ),
    "an ignore region turned into a person": changed_json(
        f"{DATA}/annotations/val.json", lambda c: next(a for a in c["annotations"] if a["iscrowd"]).update(iscrowd=0)
    ),
    "a label file emptied": lambda folder: max(
        (folder / DATA / "labels" / "train").glob("*.txt"), key=lambda p: p.stat().st_size
    ).write_text(""),
    "a picture missing": lambda folder: next((folder / DATA / "images" / "val").glob("*.png")).unlink(),
    "a training picture among the validation pictures": lambda folder: shutil.copy(
        folder / DATA / "images" / "train" / "train_0000.png", folder / DATA / "images" / "val" / "val_0000.png"
    ),
    "a score raised": changed_json(f"{RUN}/predictions.json", lambda c: c[-1].update(score=0.9)),
    "a box shifted": changed_json(f"{RUN}/predictions.json", lambda c: c[0]["bbox"].__setitem__(2, c[0]["bbox"][2] * 1.6)),
    "a prediction dropped": changed_json(f"{RUN}/predictions.json", lambda c: c.pop(0)),
    "an unknown category": changed_json(f"{RUN}/predictions.json", lambda c: c[5].update(category_id=2)),
    "an AP raised by a tenth of a point": changed_json(f"{RUN}/metrics.json", lambda c: c.update(AP50=c["AP50"] + 0.1)),
    "a miss rate lowered": changed_json(f"{RUN}/metrics.json", lambda c: c.update({"MR^-2": c["MR^-2"] - 0.01})),
    "a share of the accounting moved": changed_json(
        f"{RUN}/diagnostics.json", lambda c: c["accounting"]["shares"].update(D=c["accounting"]["shares"]["D"] + 1e-4)
    ),
    "a deficit at one threshold": changed_json(
        f"{RUN}/diagnostics.json", lambda c: c["deficit"]["geometric_by_threshold"].__setitem__(9, 99.0)
    ),
    "a component lost": changed_json(f"{RUN}/diagnostics.json", lambda c: c["projection"].update(components=1)),
    "an uncertified projection": changed_json(f"{RUN}/diagnostics.json", lambda c: c["projection"].update(largest_gap=0.01)),
    "a reference above the oracle": changed_json(f"{RUN}/diagnostics.json", lambda c: c["headroom"].update(R1=101.0)),
    "another recipe under the name": changed_text(f"{RUN}/mocs.yaml", "second: free", "second: none"),
    "another seed under the name": changed_text(f"{RUN}/args.yaml", "seed: 0", "seed: 7"),
    "an epoch missing in the log": changed_cell(f"{RUN}/mocs_targets.csv", "epoch", lambda v: str(int(v) + 1)),
    "a level that is no multiple of 0.1": changed_cell(f"{RUN}/mocs_targets.csv", "target_mass", lambda v: str(float(v) + 0.03)),
    "a loss that is not a number": changed_cell(f"{RUN}/results.csv", "train/cls_loss", lambda v: "nan"),
    "a damaged checkpoint": lambda folder: (folder / RUN / "weights" / "best.pt").write_bytes(b"weights"),
    "another base detector": lambda folder: shutil.copy(folder / RUN / "weights" / "last.pt", folder / "runs/synthetic/base.pt"),
    "the same predictions for two seeds": lambda folder: [
        shutil.copy(folder / RUN / name, folder / "runs/synthetic/mocs2_s1" / name)
        for name in ("predictions.json", "metrics.json", "diagnostics.json")
    ],
    "a file missing": lambda folder: (folder / RUN / "diagnostics.json").unlink(),
    "an error in a log": lambda folder: (folder / "logs" / "synthetic_mocs2_s0.err").write_text(
        "Traceback (most recent call last)"
    ),
    "a cell of the table": changed_cell("outputs/summary.csv", "AP_glob_100", lambda v: str(float(v) + 0.01)),
    "an interval of the summary": changed_text("outputs/summary.md", "[", "[1"),
    "an archive without one file": without_member,
}


def test_the_page_states_the_number_of_changes():
    assert f"changes {len(CHANGES)} things" in (ROOT / "validation" / "synthetic" / "README.md").read_text()
    assert f"{len(CHANGES)} changes to its files" in (ROOT / "docs" / "verification.md").read_text()


def test_an_unchanged_copy_is_accepted(copy):
    assert not problems(copy)


@pytest.mark.parametrize("change", CHANGES)
def test_a_changed_file_is_noticed(copy, change):
    CHANGES[change](copy)
    assert problems(copy), change


# -- the statistics of the checker ---------------------------------------------------------------------------------------
def test_student_quantiles():
    from scipy import stats

    for freedom in (1, 2, 3, 4, 9, 30):
        assert checker.student(0.975, freedom) == pytest.approx(stats.t.ppf(0.975, freedom), rel=1e-7)
