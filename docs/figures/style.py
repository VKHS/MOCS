"""Drawing kit of the documentation figures: one palette, one type scale, and primitives for block diagrams.

Diagrams are laid out on a canvas whose width is 100 units; ``y`` grows downward, so coordinates read like a page. Text
sizes are in points at the drawn width of 11 inches, the size at which the figures stay legible in a README column.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from matplotlib.path import Path as Outline

FOLDER = Path(__file__).resolve().parent
WIDTH = 11.0
DPI = 200

INK, GREY, LIGHT, RULE, MUTED = "#1B1F24", "#5C636B", "#F3F4F6", "#C9CDD2", "#9AA1A9"
# objects of the worked examples
OBJECT_A, OBJECT_B, OBJECT_H = "#2F72C9", "#A87400", "#6B7A1E"
# hypotheses and the parts of the system
FIRST, SECOND, TEAL, ALARM = "#C44B22", "#83257A", "#0B7A75", "#B3261E"
RELEASED, NETWORK, TARGET, LOSS, OPTIONAL = GREY, OBJECT_A, FIRST, TEAL, OBJECT_B
TINT = {
    INK: "#F3F4F6", GREY: "#F3F4F6", OBJECT_A: "#E6EFFB", OBJECT_B: "#FBF1D8", OBJECT_H: "#F0F3DC", FIRST: "#FBE9E2",
    SECOND: "#F4E5F2", TEAL: "#DFF1F0", ALARM: "#FBE4E2",
}  # fmt: skip
TITLE, BODY, SMALL = 12.5, 10.0, 9.0


def setup() -> None:
    """Type and line defaults of every figure."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    family = next(
        (f for f in ("Inter", "Helvetica Neue", "Helvetica", "Arial", "Liberation Sans") if f in installed), "DejaVu Sans"
    )
    plt.rcParams.update({
        "font.family": family, "font.size": BODY, "mathtext.fontset": "custom", "mathtext.rm": family,
        "mathtext.it": f"{family}:italic", "mathtext.bf": f"{family}:bold", "mathtext.cal": "cmsy10",
        "mathtext.fallback": "stixsans", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9,
        "axes.edgecolor": GREY, "axes.labelcolor": INK, "axes.labelsize": BODY, "axes.titlesize": BODY + 0.5,
        "axes.titlelocation": "left", "axes.titlepad": 8, "xtick.color": GREY, "ytick.color": GREY, "xtick.labelsize": SMALL,
        "ytick.labelsize": SMALL, "legend.frameon": False, "legend.fontsize": SMALL, "text.color": INK, "lines.linewidth": 1.8,
        "savefig.dpi": DPI, "savefig.facecolor": "white", "figure.facecolor": "white", "axes.grid": False,
        "grid.color": "#E4E6E9", "grid.linewidth": 0.7, "axes.axisbelow": True,
    })  # fmt: skip


def save(figure, name: str, folder: Path | None = None) -> Path:
    """Write a figure at its drawn size and close it."""
    path = (folder or FOLDER) / f"{name}.png"
    figure.savefig(path, dpi=DPI)
    plt.close(figure)
    return path


def tint(color: str) -> str:
    return TINT.get(color, LIGHT)


def dashes(on: bool, pattern=(4, 2.6)):
    return (0, pattern) if on else "solid"


@dataclass
class Canvas:
    """A block diagram on a 100-unit-wide page of the given height."""

    height: float
    width_in: float = WIDTH
    figure: plt.Figure = field(init=False)
    ax: plt.Axes = field(init=False)
    owned: list[tuple[object, tuple[float, float, float, float], str]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.figure = plt.figure(figsize=(self.width_in, self.width_in * self.height / 100))
        self.ax = self.figure.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(self.height, 0)
        self.ax.axis("off")

    @property
    def unit(self) -> float:
        """Points per canvas unit."""
        return self.width_in * 72 / 100

    # -- text -----------------------------------------------------------------------------------------------------
    def text(self, x, y, s, size=BODY, color=INK, weight="normal", ha="left", va="center", inside=None, **kw):
        """Text at a point. ``inside`` names the rectangle it must stay in; :meth:`check` verifies it."""
        t = self.ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)
        if inside is not None:
            self.owned.append((t, inside, s))
        return t

    def lines(self, x, y, rows, size=SMALL, color=GREY, ha="left", leading=1.5, inside=None, **kw) -> float:
        """Stacked lines; a row is a string or ``(string, options)``. Returns the ``y`` after the last line."""
        step = size * leading / self.unit
        for row in rows:
            s, options = row if isinstance(row, tuple) else (row, {})
            options = {"size": size, "color": color, "ha": ha, **kw, **options}
            y += options.pop("gap", 0.0)
            if s:
                self.text(x, y, s, inside=inside, **options)
            y += step * options.get("size", size) / size
        return y

    def label(self, x, y, s, color=GREY, size=SMALL, ha="center", **kw):
        """Text on a white background, for labels that sit on a line."""
        return self.text(
            x, y, s, size=size, color=color, ha=ha, zorder=6, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, **kw
        )

    # -- shapes ---------------------------------------------------------------------------------------------------
    def rect(self, x, y, w, h, color=GREY, fill=None, lw=1.2, dash=False, radius=0.9, z=2):
        patch = FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", linewidth=lw, edgecolor=color,
            facecolor=fill if fill is not None else "white", linestyle=dashes(dash), zorder=z,
        )  # fmt: skip
        self.ax.add_patch(patch)
        return patch

    def zone(self, x, y, w, h, label="", color=LIGHT, ink=GREY):
        """Background region with a small bold label."""
        self.ax.add_patch(
            FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", linewidth=0, facecolor=color, zorder=0)
        )
        if label:
            self.text(x + 1.3, y + 1.7, label, size=SMALL, color=ink, weight="bold")

    def box(self, x, y, w, h, title="", body=(), color=GREY, fill=None, align="left", size=SMALL, title_size=BODY + 0.5,
            dash=False, lw=1.4, pad=1.1, leading=1.45, top=None, z=2, ink=GREY):  # fmt: skip
        """Rounded block with a bold title and body lines. Returns its rectangle ``(x, y, w, h)``."""
        rectangle = (x, y, w, h)
        self.rect(x, y, w, h, color, tint(color) if fill is None else fill, lw, dash, z=z)
        xx = x + pad if align == "left" else x + w / 2
        ha = "left" if align == "left" else "center"
        rows = list(body)
        title_step = title_size * 1.5 / self.unit
        if not rows and title:
            self.text(xx, y + h / 2, title, size=title_size, weight="bold", ha=ha, inside=rectangle, zorder=z + 1)
            return rectangle
        yy = y + (pad + 0.75 if top is None else top)
        if title:
            self.text(xx, yy, title, size=title_size, weight="bold", ha=ha, inside=rectangle, zorder=z + 1)
            yy += title_step
        self.lines(xx, yy, rows, size=size, ha=ha, leading=leading, inside=rectangle, zorder=z + 1, color=ink)
        return rectangle

    def circle(self, x, y, r, label="", color=INK, fill="white", lw=1.6, size=BODY, ink=None, weight="bold", dash=False, z=4):
        self.ax.add_patch(
            Circle((x, y), r, linewidth=lw, edgecolor=color, facecolor=fill, zorder=z, linestyle=dashes(dash, (3, 2)))
        )
        if label:
            self.text(x, y, label, size=size, color=ink or color, weight=weight, ha="center", zorder=z + 1)

    def square(self, x, y, r, label="", color=INK, fill="white", lw=1.6, size=BODY, ink=None, dash=False, z=4):
        self.ax.add_patch(
            Rectangle(
                (x - r, y - r),
                2 * r,
                2 * r,
                linewidth=lw,
                edgecolor=color,
                facecolor=fill,
                zorder=z,
                linestyle=dashes(dash, (3, 2)),
            )
        )
        if label:
            self.text(x, y, label, size=size, color=ink or color, weight="bold", ha="center", zorder=z + 1)

    def tensor(self, x, y, w, h, depth=1.4, color=OBJECT_A, label="", size=SMALL):
        """Feature map drawn as a shallow block."""
        d, face = depth, tint(color)
        top = [(x, y), (x + d, y - d * 0.7), (x + w + d, y - d * 0.7), (x + w, y)]
        side = [(x + w, y), (x + w + d, y - d * 0.7), (x + w + d, y + h - d * 0.7), (x + w, y + h)]
        self.ax.add_patch(Polygon(top, closed=True, facecolor="white", edgecolor=color, lw=1.1, zorder=2))
        self.ax.add_patch(Polygon(side, closed=True, facecolor=color, alpha=0.35, edgecolor=color, lw=1.1, zorder=2))
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=color, lw=1.1, zorder=3))
        if label:
            self.text(x + w / 2, y + h / 2, label, size=size, ha="center", color=INK, zorder=5)

    # -- connections ----------------------------------------------------------------------------------------------
    def arrow(self, *points, color=GREY, lw=1.6, dash=False, head=True, radius=0.9, z=1.5, scale=11):
        """Arrow through the given points with rounded corners."""
        pts = [tuple(map(float, p)) for p in points]
        vertices, codes = [pts[0]], [Outline.MOVETO]
        for before, corner, after in zip(pts, pts[1:], pts[2:]):
            a, b = _toward(corner, before, radius), _toward(corner, after, radius)
            vertices += [a, corner, b]
            codes += [Outline.LINETO, Outline.CURVE3, Outline.CURVE3]
        vertices.append(pts[-1])
        codes.append(Outline.LINETO)
        self.ax.add_patch(FancyArrowPatch(
            path=Outline(vertices, codes), arrowstyle="-|>" if head else "-", mutation_scale=scale, color=color, linewidth=lw,
            linestyle=dashes(dash), zorder=z, shrinkA=0, shrinkB=0, joinstyle="round", capstyle="round",
        ))  # fmt: skip

    def line(self, *points, color=RULE, lw=1.0, dash=False, z=1):
        xs, ys = zip(*points)
        self.ax.plot(xs, ys, color=color, lw=lw, linestyle=dashes(dash), zorder=z, solid_capstyle="round")

    def bracket(self, x0, x1, y, drop=0.9, color=GREY, lw=1.1):
        """Horizontal bracket whose ends point toward larger ``y`` for a positive drop."""
        self.line((x0, y + drop), (x0, y), (x1, y), (x1, y + drop), color=color, lw=lw)

    def cells(self, x, y, w, h, fills, texts=None, edge="white", lw=1.0, size=SMALL, ink=None, gap=0.0, weight="normal"):
        """Row of cells of width ``w``; ``fills`` are colours (None leaves the neutral cell)."""
        for n, fill in enumerate(fills):
            self.ax.add_patch(
                Rectangle(
                    (x + n * w + gap, y + gap),
                    w - 2 * gap,
                    h - 2 * gap,
                    facecolor=fill or "#E9EBEE",
                    edgecolor=edge,
                    lw=lw,
                    zorder=3,
                )
            )
            if texts and texts[n]:
                self.text(
                    x + (n + 0.5) * w,
                    y + h / 2,
                    texts[n],
                    size=size,
                    ha="center",
                    color=(ink[n] if ink else INK),
                    zorder=5,
                    weight=weight,
                )

    def heading(self, letter: str, title: str, x: float, y: float, size=TITLE) -> None:
        """Panel letter and plain-language title; a single-panel figure has no letter."""
        if letter:
            self.text(x, y, f"({letter})", size=size, weight="bold")
        self.text(x + 3.0 * bool(letter), y, title, size=size, weight="bold")

    def inset(self, x, y, w, h) -> plt.Axes:
        """Data axes placed in canvas coordinates (upper-left corner, width, height)."""
        return self.figure.add_axes((x / 100, 1 - (y + h) / self.height, w / 100, h / self.height))

    # -- checks ---------------------------------------------------------------------------------------------------
    def check(self) -> list[str]:
        """Texts that leave their block or the page, and texts that collide."""
        self.figure.canvas.draw()
        renderer = self.figure.canvas.get_renderer()
        to_page = self.ax.transData.inverted()

        def extent(t) -> tuple[float, float, float, float]:
            (x0, y1), (x1, y0) = to_page.transform(t.get_window_extent(renderer).get_points())
            return x0, y0, x1, y1

        problems = []
        for t, (x, y, w, h), s in self.owned:
            x0, y0, x1, y1 = extent(t)
            if x0 < x - 0.05 or x1 > x + w + 0.05 or y0 < y - 0.05 or y1 > y + h + 0.05:
                problems.append(
                    f"{s!r} spans ({x0:.1f}, {y0:.1f})-({x1:.1f}, {y1:.1f}), block ({x:.1f}, {y:.1f})-({x + w:.1f}, {y + h:.1f})"
                )
        shown = [(t.get_text(), extent(t)) for t in self.ax.texts if t.get_text().strip()]
        for s, (x0, y0, x1, y1) in shown:
            if x0 < 0 or y0 < 0 or x1 > 100 or y1 > self.height:
                problems.append(f"{s!r} leaves the page: ({x0:.1f}, {y0:.1f})-({x1:.1f}, {y1:.1f})")
        for (s, a), (r, b) in combinations(shown, 2):
            across, down = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            if across > 0.15 and down > 0.35:
                problems.append(
                    f"{s!r} and {r!r} overlap by {across:.1f} x {down:.1f} at ({max(a[0], b[0]):.1f}, {max(a[1], b[1]):.1f})"
                )
        return problems


def _toward(origin, target, distance):
    dx, dy = target[0] - origin[0], target[1] - origin[1]
    length = max((dx * dx + dy * dy) ** 0.5, 1e-9)
    step = min(distance, length / 2)
    return origin[0] + dx / length * step, origin[1] + dy / length * step
