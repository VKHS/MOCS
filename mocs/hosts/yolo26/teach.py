"""Training and loading of the stage-D teacher on the frozen lists of a MOCS model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset

from ...core.engine import Labeller, SparseLadder, label_image
from ...core.profile import Profile
from ...losses import paired_iou
from ...stage_d import HypothesisList, SetScorer, Teacher, expected_level, scorer_loss


def load_detector(weights: str | Path, device: torch.device | str) -> torch.nn.Module:
    """Detector stored in an Ultralytics checkpoint, in evaluation mode and single precision."""
    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    model = checkpoint.get("ema") or checkpoint["model"]
    return model.float().to(device).eval()


def frozen_list(
    detector: torch.nn.Module, images: Tensor, budget: int, floor: float = 1e-3
) -> tuple[list[Tensor], HypothesisList]:
    """Neck features and the end-to-end list of a frozen detector: the top pairs of every image above the floor."""
    head = detector.model[-1]
    seen: list[list[Tensor]] = []
    handle = head.register_forward_pre_hook(lambda _, inputs: seen.append(list(inputs[0])))
    try:
        with torch.no_grad():
            predictions = detector(images)[1]["one2one"]
    finally:
        handle.remove()
    boxes = head._get_decode_boxes(predictions).transpose(1, 2)
    if not (head.end2end or head.xyxy):  # the released decoder returns centre and size on the one-to-many path
        boxes = torch.cat([boxes[..., :2] - boxes[..., 2:] / 2, boxes[..., :2] + boxes[..., 2:] / 2], -1)
    logits = predictions["scores"].transpose(1, 2).float()
    classes = logits.shape[2]
    value, flat = logits.flatten(1).topk(min(budget, logits[0].numel()), dim=1)
    keep = value > float(np.log(floor / (1 - floor)))
    image, slot = torch.nonzero(keep, as_tuple=True)
    pair = flat[image, slot]
    anchor = pair // classes
    listed = HypothesisList(image, boxes[image, anchor].float(), pair % classes, logits[image, anchor, pair % classes])
    return seen[0], listed


def self_consistent_depths(
    listed: HypothesisList, score: Tensor, objects: list[tuple[Tensor, Tensor]], profile: Profile, labeller: Labeller
) -> Tensor:
    """Ladder depths of the self-consistent target of every image under the scorer's own order."""
    jobs = []
    for x, (labels, boxes) in enumerate(objects):
        rows = torch.nonzero(listed.image == x).flatten()
        iou = paired_iou(listed.boxes[rows][:, None], boxes[None]) if len(boxes) else rows.new_zeros(len(rows), 0).float()
        iou = torch.where(listed.cls[rows][:, None] == labels[None], iou, torch.zeros_like(iou)).cpu().numpy()
        hyp, obj = np.nonzero(iou >= profile.u[0])
        ladder = SparseLadder.from_edges(len(rows), len(boxes), profile, hyp, obj, iou[hyp, obj])
        jobs.append((rows.cpu().numpy(), ladder, score[rows].detach().double().cpu().numpy()))
    results = labeller.map(
        lambda job: label_image(job[1], profile, job[2], generator="greedy").depth, jobs, cost=lambda job: job[1].col.size
    )
    depth = np.zeros(listed.image.numel(), dtype=np.int64)
    for (rows, _, _), found in zip(jobs, results):
        depth[rows] = found
    return torch.as_tensor(depth, device=listed.image.device)


def train_teacher(
    weights: str, data: str, output: str, profile: str = "ap", epochs: int = 6, batch: int = 16, imgsz: int = 640,
    budget: int = 100, blocks: int = 2, width: int = 256, rate: float = 2e-4, device: str = "cpu", workers: int = 4,
    max_steps: int | None = None,
) -> dict[str, float]:  # fmt: skip
    """Fit the set scorer on the frozen lists of ``weights`` and save it with the path of its detector."""
    omega = Profile.named(profile)
    detector = load_detector(weights, device)
    info = check_det_dataset(data)
    args = detector.args if not isinstance(detector.args, dict) else None
    from ultralytics.cfg import get_cfg

    cfg = get_cfg(overrides={"imgsz": imgsz, "task": "detect", "mode": "val", "rect": False}) if args is None else args
    dataset = build_yolo_dataset(cfg, info["train"], batch, info, mode="val", rect=False)
    loader = build_dataloader(dataset, batch, workers, shuffle=True)
    head = detector.model[-1]
    channels = [branch[0].conv.in_channels for branch in head.one2one_cv2]
    scorer = SetScorer(channels, [int(s) for s in head.stride], head.nc, omega.k, width, blocks).to(device)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=rate, weight_decay=0.05)
    total = max_steps or epochs * len(loader)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total)
    labeller = Labeller(workers)
    history: list[float] = []
    while len(history) < total:
        for item in loader:
            if len(history) == total:
                break
            images = item["img"].to(device).float() / 255
            size = torch.tensor([images.shape[3], images.shape[2]] * 2, device=device)
            centre, side = item["bboxes"][:, :2].to(device), item["bboxes"][:, 2:].to(device)
            corners = torch.cat([centre - side / 2, centre + side / 2], 1) * size
            owner, label = item["batch_idx"].to(device).long(), item["cls"].to(device).view(-1).long()
            objects = [(label[owner == x], corners[owner == x]) for x in range(images.shape[0])]
            features, listed = frozen_list(detector, images, budget)
            logits = scorer(features, listed, tuple(images.shape[-2:]))
            depth = self_consistent_depths(listed, expected_level(logits, omega, as_logit=True), objects, omega, labeller)
            loss = scorer_loss(logits, depth, listed.image, omega)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            history.append(float(loss.detach()))
    torch.save(
        {
            "scorer": scorer.state_dict(), "channels": channels, "strides": [int(s) for s in head.stride],
            "classes": head.nc, "profile": profile, "width": width, "blocks": blocks, "detector": str(Path(weights).resolve()),
        },
        output,
    )  # fmt: skip
    return {"first_loss": history[0], "last_loss": float(np.mean(history[-5:])), "steps": len(history)}


def load_teacher(path: str, device: torch.device | str) -> Teacher:
    """Teacher saved by :func:`train_teacher`, with its frozen detector."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    profile = Profile.named(saved["profile"])
    scorer = SetScorer(saved["channels"], saved["strides"], saved["classes"], profile.k, saved["width"], saved["blocks"])
    scorer.load_state_dict(saved["scorer"])
    return Teacher(load_detector(saved["detector"], device), scorer.to(device), profile).to(device).eval()
