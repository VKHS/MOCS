"""Candidate lists: COCO-format predictions against COCO-format annotations, for boxes, keypoints and masks."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..evaluation.ap import ImageResult
from ..scenes import iou_matrix

COCO_SIGMAS = np.array([26, 25, 25, 35, 35, 79, 79, 72, 72, 62, 62, 107, 107, 87, 87, 89, 89]) / 1000.0


@dataclass
class CandidateSet:
    """Lists of a split with what the diagnostics need besides the evaluator's similarity."""

    images: list[ImageResult]
    boxes: list[np.ndarray]
    """Predicted boxes ``x1 y1 x2 y2``, in the order of the scores."""
    objects: list[np.ndarray]
    names: list[int]
    task: str


def corners(boxes: list[list[float]]) -> np.ndarray:
    """``x, y, w, h`` rows as corner boxes."""
    out = np.asarray(boxes, dtype=np.float64).reshape(-1, 4).copy()
    out[:, 2:] += out[:, :2]
    return out


def overlap_with_regions(boxes: np.ndarray, regions: np.ndarray) -> np.ndarray:
    """Share of every box covered by every region, the overlap the evaluator uses for ignore regions."""
    wh = np.minimum(boxes[:, None, 2:], regions[None, :, 2:]) - np.maximum(boxes[:, None, :2], regions[None, :, :2])
    area = np.maximum((boxes[:, 2:] - boxes[:, :2]).prod(1), 1e-12)
    return np.clip(wh, 0, None).prod(-1) / area[:, None]


def oks_matrix(predicted: np.ndarray, objects: np.ndarray, area: np.ndarray, sigmas: np.ndarray) -> np.ndarray:
    """Evaluator's OKS of keypoint sets ``(H, J, 2+)`` against objects ``(G, J, 3)`` over labelled joints."""
    visible = objects[..., 2] > 0
    d2 = ((predicted[:, None, :, :2] - objects[None, :, :, :2]) ** 2).sum(-1)
    e = d2 / (2 * np.maximum(area, 1e-12)[None, :, None] * (2 * sigmas) ** 2)
    return (np.exp(-e) * visible).sum(-1) / np.maximum(visible.sum(-1), 1)


def load(predictions: str | Path, annotations: str | Path, task: str = "bbox", sigmas: np.ndarray | None = None) -> CandidateSet:
    """Read lists for ``bbox``, ``keypoints`` or ``segm``. Crowd annotations, and persons without labelled joints for
    keypoints, become ignore regions."""
    truth = json.loads(Path(annotations).read_text())
    by_image, listed = defaultdict(list), defaultdict(list)
    for annotation in truth["annotations"]:
        by_image[annotation["image_id"]].append(annotation)
    for prediction in json.loads(Path(predictions).read_text()):
        listed[int(prediction["image_id"])].append(prediction)
    sigmas = COCO_SIGMAS if sigmas is None else np.asarray(sigmas)
    out = CandidateSet([], [], [], [], task)
    for record in truth["images"]:
        found = sorted(listed[record["id"]], key=lambda p: -p["score"])
        everything = by_image[record["id"]]
        ignored = [a for a in everything if a.get("iscrowd") or (task == "keypoints" and not a.get("num_keypoints"))]
        kept = [a for a in everything if a not in ignored]
        score = np.array([p["score"] for p in found], dtype=np.float64)
        cls = np.array([p["category_id"] for p in found], dtype=np.int64)
        object_cls = np.array([a["category_id"] for a in kept], dtype=np.int64)
        boxes = corners([p.get("bbox", [0, 0, 0, 0]) for p in found])
        objects, regions = corners([a["bbox"] for a in kept]), corners([a["bbox"] for a in ignored])
        if task == "keypoints":
            joints = np.array([p["keypoints"] for p in found], dtype=np.float64).reshape(len(found), -1, 3)
            goal = np.array([a["keypoints"] for a in kept], dtype=np.float64).reshape(len(kept), -1, 3)
            similarity = oks_matrix(joints, goal, np.array([a["area"] for a in kept], dtype=np.float64), sigmas)
        elif task == "segm":
            similarity = _mask_iou(found, kept, record, [0] * len(kept))
        else:
            similarity = iou_matrix(boxes, objects)
        ignore = np.zeros(len(found))
        if ignored and found:
            same = cls[:, None] == np.array([a["category_id"] for a in ignored])[None, :]
            cover = (
                _mask_iou(found, ignored, record, [1] * len(ignored)) if task == "segm" else overlap_with_regions(boxes, regions)
            )
            ignore = np.where(same, cover, 0.0).max(1)
        out.images.append(ImageResult(score, cls, similarity, object_cls, ignore))
        out.boxes.append(boxes)
        out.objects.append(objects)
        out.names.append(record["id"])
    return out


def _mask_iou(found: list[dict], objects: list[dict], record: dict, crowd: list[int]) -> np.ndarray:
    """Mask IoU through the evaluator's run-length encoding (needs ``pycocotools``)."""
    from pycocotools import mask as codec

    def encode(segmentation) -> dict:
        if isinstance(segmentation, list):
            return codec.merge(codec.frPyObjects(segmentation, record["height"], record["width"]))
        if isinstance(segmentation["counts"], list):
            return codec.frPyObjects(segmentation, record["height"], record["width"])
        return segmentation

    if not found or not objects:
        return np.zeros((len(found), len(objects)))
    return np.asarray(codec.iou([encode(p["segmentation"]) for p in found], [encode(a["segmentation"]) for a in objects], crowd))


def predict(
    weights: str | Path, annotations: str | Path, output: str | Path, images: str | Path | None = None, imgsz: int = 640,
    budget: int = 300, floor: float = 1e-3, device: str = "cpu", end2end: bool = True,
) -> Path:  # fmt: skip
    """Decode a trained detector over the images of an annotation file and write COCO-format box predictions.

    ``images`` is the folder of the image files; by default the one that the converters store in the annotation file.
    """
    from ultralytics import YOLO

    truth = json.loads(Path(annotations).read_text())
    categories = sorted(c["id"] for c in truth["categories"])
    folder = Path(images or truth.get("info", {}).get("image_folder", "."))
    model = YOLO(str(weights))
    out = []
    for record in truth["images"]:
        result = model.predict(
            folder / record["file_name"], imgsz=imgsz, conf=floor, max_det=budget, device=device, verbose=False,
            nms=False if end2end else None,
        )[0]  # fmt: skip
        found = result.boxes
        for (x1, y1, x2, y2), score, c in zip(found.xyxy.tolist(), found.conf.tolist(), found.cls.tolist()):
            out.append({
                "image_id": record["id"], "category_id": categories[int(c)], "score": score,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
            })  # fmt: skip
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(out))
    return Path(output)
