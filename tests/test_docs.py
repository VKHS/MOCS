"""The documentation runs and points somewhere: Python blocks execute, links and figures resolve."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted([ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "validation").rglob("*.md")])
LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)\)|(?:src|href)=\"([^\"]+)\"")


def headings(path: Path) -> set[str]:
    """Anchors that GitHub gives to the headings of a page."""
    text = re.sub(r"```.*?```", "", path.read_text(), flags=re.S)
    out = set()
    for title in re.findall(r"^#{1,6}\s+(.+?)\s*$", text, flags=re.M):
        plain = re.sub(r"[^\w\- ]", "", re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title).lower())
        out.add(plain.replace(" ", "-"))
    return out


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_resolve(page):
    text = re.sub(r"```.*?```", "", page.read_text(), flags=re.S)
    for match in LINK.finditer(text):
        target = match.group(1) or match.group(2)
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        name, _, anchor = target.partition("#")
        path = (page.parent / name).resolve() if name else page
        assert path.exists(), f"{page.name}: {target}"
        if anchor and path.suffix == ".md":
            assert anchor in headings(path), f"{page.name}: {target}"


@pytest.mark.parametrize("page", [p for p in PAGES if "```python" in p.read_text()], ids=lambda p: str(p.relative_to(ROOT)))
def test_python_blocks_run(page, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    scope: dict = {"__name__": "documentation"}
    for block in re.findall(r"```python\n(.*?)```", page.read_text(), flags=re.S):
        exec(compile(block, str(page), "exec"), scope)


def test_every_figure_is_drawn_and_explained():
    names = re.findall(r'^    "(\w+)":', (ROOT / "docs" / "figures" / "make_figures.py").read_text(), flags=re.M)
    expected = {f"fig{number:02d}_{name}.png" for number, name in enumerate(names, start=1)}
    assert expected == {p.name for p in (ROOT / "docs" / "figures").glob("*.png")}
    pages = "\n".join(p.read_text() for p in PAGES)
    for name in expected:
        assert name in pages, name


def test_result_tables_repeat_the_stored_values():
    """Every number in the tables of the results page is one of the reported values."""

    def numbers(node):
        if isinstance(node, dict):
            node = list(node.values())
        if isinstance(node, list):
            return {v for item in node for v in numbers(item)}
        return {round(abs(float(node)), 6)} if isinstance(node, (int, float)) and not isinstance(node, bool) else set()

    known = numbers(json.loads((ROOT / "mocs" / "data" / "reported.json").read_text()))
    lines = (ROOT / "docs" / "results.md").read_text().splitlines()
    for line, following in zip(lines, [*lines[1:], ""]):
        if not line.startswith("| ") or following.startswith("|---") or "· 10" in line:  # header rows, adjusted p-values
            continue
        for cell in line.split("|")[2:-1]:  # the first column names the row
            plain = re.sub(r"\$`.*?`\$|YOLO26|D-FINE|SKU-110K|K = \d+|AP\d+|MOCS-2|-2\b", "", cell)
            for value in re.findall(r"\d+(?:\.\d+)?", plain.replace(",", "")):
                assert round(float(value), 6) in known, line
