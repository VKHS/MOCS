"""Command line of the package: ``python -m mocs <command>``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml


def _overrides(pairs: list[str]) -> dict:
    """``key=value`` pairs with YAML-typed values."""
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"expected key=value, got {pair!r}")
        out[key] = yaml.safe_load(value)
    return out


def verify(args) -> int:
    from .verify import main

    return main(args.output, args.only)


def read_config(paths: list[str]) -> tuple[dict, dict]:
    """Merge the ``train`` and ``mocs`` sections of one or more YAML files, later files winning."""
    host, recipe = {}, {}
    for path in paths:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        unknown = sorted(set(raw) - {"train", "mocs"})
        if unknown:
            raise SystemExit(f"{path}: unknown sections {unknown}; a configuration has 'train' and 'mocs'")
        host.update(raw.get("train") or {})
        recipe.update(raw.get("mocs") or {})
    return host, recipe


def train(args) -> int:
    """Fine-tune a released checkpoint: a ``train`` section for the host trainer and a ``mocs`` section for the recipe."""
    from .config import MOCSConfig
    from .hosts.yolo26 import trainer_for

    host, recipe = read_config(args.config)
    host.update(_overrides(args.set))
    recipe = MOCSConfig.from_dict({**recipe, **_overrides(args.mocs)})
    if args.seed is not None:
        host["seed"] = args.seed
    if host.get("project"):  # the trainer would place a relative folder under its own runs directory
        host["project"] = str(Path(host["project"]).resolve())
    trainer = trainer_for(host.get("task", "detect"))(overrides={**host, "mocs": recipe})
    trainer.train()
    print(json.dumps({"weights": str(trainer.best), "recipe": recipe.target, "second": recipe.second}))
    return 0


def export(args) -> int:
    from .hosts.yolo26.trainer import export_released

    print(export_released(args.weights, args.output))
    return 0


def teacher(args) -> int:
    from .hosts.yolo26.teach import train_teacher

    print(json.dumps(train_teacher(
        args.weights, args.data, args.output, args.profile, args.epochs, args.batch, args.imgsz, args.budget,
        device=args.device, workers=args.workers, max_steps=args.max_steps,
    )))  # fmt: skip
    return 0


def predict(args) -> int:
    from .data.lists import predict as run

    print(run(args.weights, args.annotations, args.output, args.images, args.imgsz, args.budget, device=args.device,
              end2end=not args.one_to_many))  # fmt: skip
    return 0


def evaluate(args) -> int:
    """Official and exact AP, and the pedestrian metrics for single-class sets."""
    from .core.profile import Profile
    from .data.lists import load
    from .evaluation import evaluate as average_precision
    from .evaluation import jaccard_index, miss_rate

    lists = load(args.predictions, args.annotations, args.task).images
    ap, ap50 = Profile.ap(), Profile.ap50()
    out = {
        "images": len(lists), "AP_COCO": average_precision(lists, ap, 100, per_category=True).ap,
        f"AP_glob_{args.budget}": average_precision(lists, ap, args.budget).ap,
        f"AP_exact_{args.budget}": average_precision(lists, ap, args.budget, exact=True).ap,
        "AP50": average_precision(lists, ap50, args.budget).ap,
    }  # fmt: skip
    if args.pedestrian:
        out["MR^-2"] = miss_rate(lists)
        out["JI"], out["JI_threshold"] = jaccard_index(lists)
    text = json.dumps({k: round(v, 4) for k, v in out.items()}, indent=1)
    if args.output:
        Path(args.output).write_text(text)
    print(text)
    return 0


def diagnose(args) -> int:
    """Everything that can be read off a fixed list: gap accounting, headroom, deficit, wedge share, certificates."""
    from dataclasses import asdict

    import numpy as np

    from .core.profile import Profile
    from .data.lists import load
    from .diagnostics.accounting import account
    from .diagnostics.deficit import candidate_deficit, projection_statistics
    from .diagnostics.headroom import headroom
    from .diagnostics.wedge import wedge_share
    from .scenes import iou_matrix

    found = load(args.predictions, args.annotations, args.task)
    profile = Profile.named(args.profile)
    ladders = [image.ladder(profile) for image in found.images]
    deficit = candidate_deficit(ladders, profile)
    books = account(found.images, profile, args.budget)
    bound = headroom(found.images, profile, args.budget, exact=not args.official, search=args.search)
    logits = [np.log(np.clip(i.score, 1e-6, 1 - 1e-6) / (1 - np.clip(i.score, 1e-6, 1 - 1e-6))) for i in found.images]
    out = {
        "images": len(found.images), "objects": deficit.objects,
        "accounting": asdict(books),
        "headroom": {"oracle": bound.oracle, **bound.references, "upper_bound": bound.bound,
                     "non_expressible_mass": bound.non_expressible},
        "deficit": {"total": deficit.total, "geometric": deficit.geometric, "competition": deficit.competition,
                    "geometric_by_threshold": deficit.geometric_by_threshold.tolist(),
                    "competition_by_threshold": deficit.competition_by_threshold.tolist(),
                    "by_budget": {k: candidate_deficit(ladders, profile, k).total for k in (1, 3, 10, 30, 100, 300)}},
        "wedge_share": wedge_share([iou_matrix(b[:100], b[:100]) for b in found.boxes],
                                   [i.cls[:100] for i in found.images], profile),
        "projection": projection_statistics(ladders, logits, profile),
    }  # fmt: skip
    text = json.dumps(out, indent=1, default=float)
    if args.output:
        Path(args.output).write_text(text)
    print(text)
    return 0


def census(args) -> int:
    """Certified shareable mass of the boxes of a COCO-format annotation file."""
    from collections import defaultdict

    import numpy as np

    from .core.profile import Profile
    from .diagnostics.census import shareable_mass

    truth = json.loads(Path(args.annotations).read_text())
    boxes, classes = defaultdict(list), defaultdict(list)
    for annotation in truth["annotations"]:
        if not annotation.get("iscrowd"):
            x, y, w, h = annotation["bbox"]
            boxes[annotation["image_id"]].append((x, y, x + w, y + h))
            classes[annotation["image_id"]].append(annotation["category_id"])
    names = [image["id"] for image in truth["images"]]
    mass = shareable_mass(
        [np.array(boxes[n], dtype=float).reshape(-1, 4) for n in names], [np.array(classes[n]) for n in names],
        Profile.named(args.profile),
    )  # fmt: skip
    print(json.dumps({
        "images": len(names), "objects": mass.objects, "objects_per_image": mass.objects / max(len(names), 1),
        "same_class_pairs": mass.pairs, "shareable_mass_percent": [100 * mass.lower, 100 * mass.upper],
        "shareable_objects_by_threshold": mass.by_threshold.tolist(),
    }, indent=1))  # fmt: skip
    return 0


def convert(args) -> int:
    from .data import convert as tools

    if args.dataset == "yolo":
        path = tools.yolo_annotations(args.source, args.output, args.split)
    elif args.dataset == "crowdhuman":
        path = tools.crowdhuman(args.source, args.output, args.boxes)
    elif args.dataset == "crowdpose":
        path = tools.crowdpose(args.source, args.output)
    else:
        path = tools.mot20(args.source, args.output, args.held_out)
    print(path)
    return 0


def synthesize(args) -> int:
    from .data.synthetic import synthesize as render

    print(render(args.output, args.train, args.val, args.size, args.seed))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m mocs", description="Matching-oracle coverage supervision.")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, function, text: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=text, description=text)
        command.set_defaults(function=function)
        return command

    c = add("verify", verify, "recompute the printed instances and test the statements by enumeration")
    c.add_argument("--output", help="folder for REPORT.md and report.json")
    c.add_argument("--only", nargs="*", help="names of single checks")

    c = add("train", train, "fine-tune a released YOLO26 checkpoint with a recipe")
    c.add_argument("--config", nargs="+", required=True, help="YAML files, later ones override earlier ones")
    c.add_argument("--seed", type=int)
    c.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override trainer settings")
    c.add_argument("--mocs", nargs="*", metavar="KEY=VALUE", help="override recipe settings")

    c = add("export", export, "write a checkpoint that the released package loads (one hypothesis per anchor)")
    c.add_argument("weights")
    c.add_argument("output")

    c = add("teacher", teacher, "train the stage-D teacher on the frozen lists of a checkpoint")
    c.add_argument("--weights", required=True)
    c.add_argument("--data", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--profile", default="ap")
    c.add_argument("--epochs", type=int, default=6)
    c.add_argument("--batch", type=int, default=16)
    c.add_argument("--imgsz", type=int, default=640)
    c.add_argument("--budget", type=int, default=100)
    c.add_argument("--device", default="0")
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--max-steps", type=int)

    c = add("predict", predict, "decode a detector into COCO-format predictions")
    c.add_argument("--weights", required=True)
    c.add_argument("--annotations", required=True)
    c.add_argument("--images", help="image folder; converted datasets carry it in their annotation file")
    c.add_argument("--output", required=True)
    c.add_argument("--imgsz", type=int, default=640)
    c.add_argument("--budget", type=int, default=300)
    c.add_argument("--device", default="0")
    c.add_argument("--one-to-many", action="store_true", help="decode the one-to-many head with NMS instead")

    for name, function, text in (
        ("evaluate", evaluate, "official AP, exact AP and pedestrian metrics of a prediction file"),
        ("diagnose", diagnose, "gap accounting, headroom, candidate deficit, wedge share of a prediction file"),
    ):
        c = add(name, function, text)
        c.add_argument("--predictions", required=True)
        c.add_argument("--annotations", required=True)
        c.add_argument("--task", default="bbox", choices=("bbox", "keypoints", "segm"))
        c.add_argument("--budget", type=int, default=100)
        c.add_argument("--output", help="JSON file for the result")
        if name == "evaluate":
            c.add_argument("--pedestrian", action="store_true", help="add MR^-2 and JI")
        else:
            c.add_argument("--profile", default="ap")
            c.add_argument("--official", action="store_true", help="headroom under the official matcher")
            c.add_argument("--search", action="store_true", help="add the coordinate-search reference R3")

    c = add("census", census, "certified shareable mass of an annotation file")
    c.add_argument("--annotations", required=True)
    c.add_argument("--profile", default="ap")

    c = add("convert", convert, "convert CrowdHuman, CrowdPose or MOT20, or write the annotation file of a YOLO dataset")
    c.add_argument("dataset", choices=("crowdhuman", "crowdpose", "mot20", "yolo"))
    c.add_argument("--source", required=True, help="dataset folder, or the dataset YAML for 'yolo'")
    c.add_argument("--output", required=True, help="output folder, or the annotation file for 'yolo'")
    c.add_argument("--split", default="val", help="split of the dataset YAML for 'yolo'")
    c.add_argument("--boxes", default="full", choices=("full", "visible", "head"))
    c.add_argument("--held-out", default="MOT20-01")

    c = add("synthesize", synthesize, "render a small crowd dataset from a seed, for checks without a download")
    c.add_argument("--output", required=True, help="dataset folder")
    c.add_argument("--train", type=int, default=128, help="training images")
    c.add_argument("--val", type=int, default=24, help="validation images")
    c.add_argument("--size", type=int, default=192, help="side of the square images in pixels")
    c.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.function(args)
