"""Convert crowded-scene datasets to the layout the trainer reads and the annotation file the evaluators read.

Every converter writes YOLO text labels, a COCO-format annotation file in which ignore regions carry ``iscrowd = 1``, and
the dataset YAML. Boxes are clipped to the image. Images are linked, not copied.
"""

from __future__ import annotations

import configparser
import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image

CROWDPOSE_SIGMAS = [0.079, 0.079, 0.072, 0.072, 0.062, 0.062, 0.107, 0.107, 0.087, 0.087, 0.089, 0.089, 0.079, 0.079]
CROWDPOSE_FLIP = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 12, 13]
BOX_KEYS = {"full": "fbox", "visible": "vbox", "head": "hbox"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MOT_IGNORED = {2, 7, 8, 12}
"""MOT classes that act as ignore regions: person on vehicle, static person, distractor, reflection."""


@dataclass
class Split:
    """Annotations of one split under construction."""

    images: list[dict] = field(default_factory=list)
    annotations: list[dict] = field(default_factory=list)
    labels: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    """Label lines per image stem."""

    def image(self, path: Path, name: str | None = None, **extra) -> dict:
        with Image.open(path) as handle:
            width, height = handle.size
        record = {"id": len(self.images) + 1, "file_name": name or path.name, "width": width, "height": height, **extra}
        self.images.append(record)
        self.labels[Path(record["file_name"]).stem] = []
        return record

    def add(self, image: dict, box: list[float], ignore: bool, keypoints: list[float] | None = None, **extra) -> None:
        """Add one object given as ``x, y, width, height``; ignore regions enter the annotation file only."""
        width, height = image["width"], image["height"]
        x1, y1 = max(0.0, box[0]), max(0.0, box[1])
        x2, y2 = min(float(width), box[0] + box[2]), min(float(height), box[1] + box[3])
        if x2 <= x1 or y2 <= y1:
            return
        w, h = x2 - x1, y2 - y1
        record = {
            "id": len(self.annotations) + 1, "image_id": image["id"], "category_id": 1, "bbox": [x1, y1, w, h],
            "area": w * h, "iscrowd": int(ignore), **extra,
        }  # fmt: skip
        if keypoints is not None:
            record["keypoints"] = keypoints
            record["num_keypoints"] = sum(v > 0 for v in keypoints[2::3])
        self.annotations.append(record)
        if ignore:
            return
        values = [(x1 + w / 2) / width, (y1 + h / 2) / height, w / width, h / height]
        if keypoints is not None:
            for x, y, v in zip(keypoints[::3], keypoints[1::3], keypoints[2::3]):
                inside = v > 0 and 0 <= x <= width and 0 <= y <= height
                values += [x / width, y / height, v] if inside else [0, 0, 0]
        stem = Path(image["file_name"]).stem
        self.labels[stem].append("0 " + " ".join(f"{v:.6g}" for v in values))

    def write(self, root: Path, split: str, sources: dict[str, Path], category: dict) -> None:
        """Write labels, links and the annotation file of the split."""
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "annotations").mkdir(parents=True, exist_ok=True)
        for record in self.images:
            stem = Path(record["file_name"]).stem
            (root / "labels" / split / f"{stem}.txt").write_text("\n".join(self.labels[stem]))
            link = root / "images" / split / record["file_name"]
            if not link.exists():
                os.symlink(Path(sources[record["file_name"]]).resolve(), link)
        content = {
            "info": {"image_folder": str((root / "images" / split).resolve())}, "images": self.images,
            "annotations": self.annotations, "categories": [category],
        }  # fmt: skip
        (root / "annotations" / f"{split}.json").write_text(json.dumps(content))


def write_yaml(root: Path, splits: tuple[str, str], extra: dict | None = None) -> Path:
    """Dataset description for the trainer."""
    path = root / "data.yaml"
    content = {
        "path": str(root.resolve()), "train": f"images/{splits[0]}", "val": f"images/{splits[1]}",
        "names": {0: "person"}, **(extra or {}),
    }  # fmt: skip
    path.write_text(yaml.safe_dump(content, sort_keys=False))
    return path


def crowdhuman(source: str | Path, output: str | Path, boxes: str = "full", splits: tuple[str, ...] = ("train", "val")) -> Path:
    """CrowdHuman from ``annotation_<split>.odgt`` and an ``Images`` folder, for full, visible or head boxes."""
    source, output, key = Path(source), Path(output), BOX_KEYS[boxes]
    for split in splits:
        built, sources = Split(), {}
        for line in (source / f"annotation_{split}.odgt").read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            path = source / "Images" / f"{record['ID']}.jpg"
            image = built.image(path)
            sources[image["file_name"]] = path
            for item in record["gtboxes"]:
                if key not in item:
                    continue
                attributes = item.get("head_attr" if boxes == "head" else "extra", {})
                ignore = item["tag"] != "person" or int(attributes.get("ignore", 0)) == 1
                built.add(image, item[key], ignore, visible=item.get("vbox"))
        built.write(output, split, sources, {"id": 1, "name": "person"})
    return write_yaml(output, (splits[0], splits[-1]))


def crowdpose(source: str | Path, output: str | Path, splits: tuple[str, ...] = ("trainval", "test")) -> Path:
    """CrowdPose from ``json/crowdpose_<split>.json`` and an ``images`` folder: 14 joints, evaluator constants included."""
    source, output = Path(source), Path(output)
    for split in splits:
        content = json.loads((source / "json" / f"crowdpose_{split}.json").read_text())
        by_image = defaultdict(list)
        for annotation in content["annotations"]:
            by_image[annotation["image_id"]].append(annotation)
        built, sources = Split(), {}
        for record in content["images"]:
            path = source / "images" / record["file_name"]
            image = built.image(path, crowdIndex=record.get("crowdIndex", 0.0))
            sources[image["file_name"]] = path
            for annotation in by_image[record["id"]]:
                built.add(image, annotation["bbox"], bool(annotation.get("iscrowd", 0)), annotation["keypoints"])
        built.write(output, split, sources, {"id": 1, "name": "person", "keypoints": [f"joint_{j}" for j in range(14)]})
    extra = {"kpt_shape": [14, 3], "flip_idx": CROWDPOSE_FLIP, "kpt_oks_sigmas": CROWDPOSE_SIGMAS}
    return write_yaml(output, (splits[0], splits[-1]), extra)


def mot20(source: str | Path, output: str | Path, held_out: str, stride: int = 5, visible: float = 0.25) -> Path:
    """MOT20 leaving one training sequence out: every ``stride``-th frame of the others trains, the held-out one validates.

    Pedestrians are objects; distractor classes and pedestrians less visible than ``visible`` become ignore regions.
    """
    source, output = Path(source), Path(output)
    sequences = sorted(p for p in (source / "train").iterdir() if (p / "gt" / "gt.txt").exists())
    if held_out not in [p.name for p in sequences]:
        raise ValueError(f"{held_out!r} is not one of {[p.name for p in sequences]}")
    parts = {"train": Split(), "val": Split()}
    sources: dict[str, dict[str, Path]] = {"train": {}, "val": {}}
    for sequence in sequences:
        split = "val" if sequence.name == held_out else "train"
        settings = configparser.ConfigParser()
        settings.read(sequence / "seqinfo.ini")
        folder = settings.get("Sequence", "imDir", fallback="img1")
        suffix = settings.get("Sequence", "imExt", fallback=".jpg")
        frames = defaultdict(list)
        for line in (sequence / "gt" / "gt.txt").read_text().splitlines():
            values = line.split(",")
            frames[int(values[0])].append([float(v) for v in values[2:6]] + [int(float(values[7])), float(values[8])])
        for frame in sorted(frames):
            if (frame - 1) % stride:
                continue
            path = sequence / folder / f"{frame:06d}{suffix}"
            image = parts[split].image(path, f"{sequence.name}_{path.name}")
            sources[split][image["file_name"]] = path
            for *box, kind, visibility in frames[frame]:
                if kind == 1 or kind in MOT_IGNORED:
                    parts[split].add(image, box, kind != 1 or visibility < visible, visibility=visibility)
    for split, part in parts.items():
        part.write(output, split, sources[split], {"id": 1, "name": "person"})
    return write_yaml(output, ("train", "val"))


def yolo_annotations(source: str | Path, output: str | Path, split: str = "val") -> Path:
    """COCO-format box annotations of one split of a dataset that exists only as YOLO labels.

    ``source`` is anything the trainer accepts as ``data``, a packaged name such as ``coco8.yaml`` included. Categories are
    numbered from 1 in the order of the class names, as :func:`mocs.data.lists.predict` expects.
    """
    from ultralytics.data.utils import check_det_dataset, img2label_paths

    description = check_det_dataset(str(source))
    folder = Path(description[split])
    if folder.is_dir():
        paths = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    else:  # a list of image files
        paths = [(folder.parent / line.strip()).resolve() for line in folder.read_text().splitlines() if line.strip()]
    images, annotations = [], []
    for path, label in zip(paths, map(Path, img2label_paths([str(p) for p in paths]))):
        with Image.open(path) as handle:
            width, height = handle.size
        images.append({"id": len(images) + 1, "file_name": str(path), "width": width, "height": height})
        for line in label.read_text().splitlines() if label.exists() else []:
            c, x, y, w, h = (float(v) for v in line.split()[:5])
            box = [(x - w / 2) * width, (y - h / 2) * height, w * width, h * height]
            annotations.append({
                "id": len(annotations) + 1, "image_id": images[-1]["id"], "category_id": int(c) + 1, "bbox": box,
                "area": box[2] * box[3], "iscrowd": 0,
            })  # fmt: skip
    categories = [{"id": c + 1, "name": name} for c, name in sorted(description["names"].items())]
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps({"images": images, "annotations": annotations, "categories": categories}))
    return Path(output)
