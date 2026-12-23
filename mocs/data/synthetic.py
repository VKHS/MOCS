"""Rendered crowds: a small person dataset drawn from a seed, for checks that need images and no download.

People stand in groups, nearer ones in front of farther ones, and keep their full box where another one hides them.
Some reach over the image border, and some images show a far crowd whose members are not annotated one by one: it is an
ignore region. Every edge lies on a whole pixel, so all overlaps between objects are rational numbers.
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw

from .convert import Split, write_yaml

SKIN = ((241, 194, 160), (198, 134, 92), (141, 85, 54), (92, 58, 40))
CLOTHES = ((196, 56, 52), (42, 110, 187), (236, 178, 46), (58, 146, 92), (128, 84, 160), (230, 230, 226), (224, 122, 62),
           (44, 50, 62))  # fmt: skip
OUTLINE = (24, 24, 28)
Box = tuple[int, int, int, int]
"""``x1, y1, x2, y2`` in pixels, the last two exclusive."""


def draw_person(draw: ImageDraw.ImageDraw, box: Box, rng: random.Random) -> None:
    """One standing figure that touches all four edges of its box."""
    x1, y1, x2, y2 = box
    wide, high = x2 - x1, y2 - y1
    coat, trousers, skin = rng.choice(CLOTHES), rng.choice(CLOTHES), rng.choice(SKIN)
    at = lambda u, v: (x1 + round(u * (wide - 1)), y1 + round(v * (high - 1)))  # noqa: E731
    for left, right in ((0.16, 0.47), (0.53, 0.84)):
        draw.rectangle([at(left, 0.55), at(right, 1.0)], fill=trousers, outline=OUTLINE)
    draw.rounded_rectangle([at(0.0, 0.2), at(1.0, 0.6)], radius=max(2, wide // 5), fill=coat, outline=OUTLINE)
    draw.ellipse([at(0.27, 0.0), at(0.73, 0.22)], fill=skin, outline=OUTLINE)


def draw_background(size: int, rng: random.Random) -> Image.Image:
    """Sky, ground and a few plain blocks."""
    image = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(image)
    sky, ground = rng.randint(150, 205), rng.randint(95, 145)
    horizon = round(size * rng.uniform(0.3, 0.5))
    draw.rectangle([0, 0, size, horizon], fill=(sky - 20, sky, sky + 20))
    draw.rectangle([0, horizon, size, size], fill=(ground, ground - 4, ground - 14))
    for _ in range(rng.randint(2, 5)):
        x, w, h = rng.randint(-10, size), rng.randint(size // 10, size // 4), rng.randint(size // 10, size // 4)
        shade = rng.randint(70, 180)
        draw.rectangle([x, horizon - h, x + w, horizon + rng.randint(0, 12)], fill=(shade, shade, shade - 12))
    return image


def draw_far_crowd(draw: ImageDraw.ImageDraw, size: int, rng: random.Random) -> Box:
    """A row of figures too small to annotate one by one; returns the box of the row."""
    high, x, y = size // 9, rng.randint(0, size // 2), rng.randint(size // 4, size // 2)
    count, wide, step = rng.randint(6, 10), high * 2 // 5, max(high // 4, 1)
    for n in range(count):
        draw_person(draw, (x + n * step, y, x + n * step + wide, y + high), rng)
    return x, y, x + (count - 1) * step + wide, y + high


def place_people(size: int, rng: random.Random, most: int = 8) -> list[Box]:
    """Boxes of up to three groups, from back to front. Neighbours of a group are 0.25 to 0.8 widths apart.

    One image in twenty shows nobody.
    """
    out: list[Box] = []
    for _ in range(rng.randint(1, 3) if rng.random() >= 0.05 else 0):
        feet, high = rng.uniform(0.62, 1.0) * size, rng.uniform(0.3, 0.5) * size
        x = rng.uniform(-0.05, 0.75) * size
        for _ in range(rng.randint(1, 4)):
            tall = high * rng.uniform(0.88, 1.12)
            wide, bottom = tall * rng.uniform(0.36, 0.46), feet + rng.uniform(-0.03, 0.03) * size
            out.append((round(x), round(bottom - tall), round(x + wide), round(bottom)))
            x += wide * rng.uniform(0.25, 0.8)
    inside = [b for b in out if min(b[2], size) - max(b[0], 0) >= 0.5 * (b[2] - b[0])]
    return sorted(inside[:most], key=lambda b: b[3])


def synthesize(output: str | Path, train: int = 128, val: int = 24, size: int = 192, seed: int = 0) -> Path:
    """Write images, labels, annotation files and the dataset YAML; returns the path of the YAML.

    The same arguments give the same boxes on every machine, and the same pixels for one version of Pillow.
    """
    output = Path(output)
    for split, count in (("train", train), ("val", val)):
        folder, built = output / "images" / split, Split()
        folder.mkdir(parents=True, exist_ok=True)
        for kind, suffix in (("images", "png"), ("labels", "txt")):  # leave nothing of an earlier, larger set
            for old in (output / kind / split).glob(f"{split}_*.{suffix}"):
                old.unlink()
        for n in range(count):
            rng = random.Random(f"{seed}/{split}/{n}")
            picture = draw_background(size, rng)
            draw = ImageDraw.Draw(picture)
            regions = [draw_far_crowd(draw, size, rng)] if rng.random() < 0.3 else []
            people = place_people(size, rng)
            for box in people:
                draw_person(draw, box, rng)
            path = folder / f"{split}_{n:04d}.png"
            picture.save(path)
            image = built.image(path)
            for box, ignore in [*((b, False) for b in people), *((b, True) for b in regions)]:
                built.add(image, [box[0], box[1], box[2] - box[0], box[3] - box[1]], ignore)
        built.write(output, split, {}, {"id": 1, "name": "person"})
    return write_yaml(output, ("train", "val"))
