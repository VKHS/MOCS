"""Short training runs through the Ultralytics trainer on generated images."""

import csv
from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from PIL import Image
from ultralytics.cfg import get_cfg

from mocs.config import MOCSConfig
from mocs.hosts.yolo26 import install, trainer_for
from mocs.hosts.yolo26.teach import train_teacher
from mocs.hosts.yolo26.trainer import export_released

COMMON = dict(
    model="yolo26n.yaml", epochs=1, imgsz=64, batch=4, device="cpu", workers=0, plots=False, verbose=False, close_mosaic=0,
    exist_ok=True, warmup_epochs=0, optimizer="SGD", amp=False, cache=False,
)  # fmt: skip


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    """Eight images of coloured rectangles, two classes, in the trainer's layout."""
    root = tmp_path_factory.mktemp("shapes")
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for n in range(8):
            canvas = rng.integers(0, 60, (64, 64, 3), dtype=np.uint8)
            rows = []
            for c in rng.integers(0, 2, 3):
                w, h = rng.integers(12, 30, 2)
                x, y = rng.integers(0, 64 - w), rng.integers(0, 64 - h)
                canvas[y : y + h, x : x + w] = (250, 90, 60) if c else (60, 120, 250)
                rows.append(f"{c} {(x + w / 2) / 64} {(y + h / 2) / 64} {w / 64} {h / 64}")
            Image.fromarray(canvas).save(root / "images" / split / f"{n}.jpg")
            (root / "labels" / split / f"{n}.txt").write_text("\n".join(rows))
    path = root / "data.yaml"
    path.write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: blue\n  1: red\n")
    return path


def run(dataset, tmp_path, config, **overrides):
    trainer = trainer_for("detect")(
        overrides={**COMMON, "data": str(dataset), "project": str(tmp_path), "name": "run", "mocs": config, **overrides}
    )
    trainer.train()
    return trainer


def test_run_writes_its_recipe_and_exports_a_released_checkpoint(dataset, tmp_path):
    trainer = run(dataset, tmp_path, MOCSConfig(workers=2))
    folder = tmp_path / "run"
    assert MOCSConfig.load(folder / "mocs.yaml") == MOCSConfig(workers=2)
    rows = list(csv.DictReader((folder / "mocs_targets.csv").open()))
    assert len(rows) == 1 and float(rows[0]["images"]) == 8
    released = torch.load(export_released(trainer.last, tmp_path / "released.pt"), map_location="cpu", weights_only=False)
    model = released.get("ema") or released["model"]
    assert type(model).__module__ == "ultralytics.nn.tasks" and type(model.model[-1]).__module__ == "ultralytics.nn.modules.head"


def test_second_layers_survive_a_restart(dataset, tmp_path):
    trainer = run(dataset, tmp_path, MOCSConfig(second="free", workers=2))
    saved = torch.load(trainer.last, map_location="cpu", weights_only=False)
    weights = saved.get("ema") or saved["model"]
    again = trainer_for("detect")(overrides={
        **COMMON, "data": str(dataset), "project": str(tmp_path), "name": "again", "mocs": MOCSConfig(second="free", workers=2),
    })  # fmt: skip
    restored = again.get_model("yolo26n.yaml", saved, verbose=False)
    name = "model.23.mocs_cls.0.weight"
    assert torch.allclose(restored.state_dict()[name], weights.float().state_dict()[name], atol=1e-6)


@pytest.mark.parametrize("second", ["none", "free"])
def test_stage_d_changes_the_cross_entropy_only(dataset, tmp_path, second):
    """A teacher fitted for two steps on a frozen checkpoint, then the same batch with and without it."""
    config = MOCSConfig(second=second, floor=1e-6, workers=2)
    checkpoint = run(dataset, tmp_path, config).last
    path = tmp_path / "teacher.pt"
    fitted = train_teacher(str(checkpoint), str(dataset), str(path), batch=4, imgsz=64, budget=20, workers=0, max_steps=2)
    assert fitted["steps"] == 2 and np.isfinite(fitted["last_loss"])

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = (saved.get("ema") or saved["model"]).float()
    weights.args = get_cfg(overrides={"imgsz": 64})
    generator = torch.Generator().manual_seed(0)
    data = {
        "img": torch.rand(2, 3, 64, 64, generator=generator), "batch_idx": torch.tensor([0.0, 0.0, 1.0]),
        "cls": torch.tensor([[0.0], [1.0], [0.0]]),
        "bboxes": torch.tensor([[0.4, 0.4, 0.4, 0.4], [0.6, 0.5, 0.5, 0.4], [0.5, 0.5, 0.3, 0.6]]),
    }  # fmt: skip
    losses = []
    for teacher in ("", str(path)):
        model = install(deepcopy(weights), config.with_(teacher=teacher)).train()
        losses.append(model.loss({k: v.clone() for k, v in data.items()})[1])
    plain, taught = (list(items.values()) for items in losses)
    assert torch.allclose(plain[0], taught[0]) and torch.allclose(plain[2], taught[2])  # box and distance terms
    assert not torch.allclose(plain[1], taught[1])  # classification
