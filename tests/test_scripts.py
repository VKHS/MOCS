"""The collector of the chained runs."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_collect_writes_the_table_and_both_archives(tmp_path):
    for recipe, gain in (("mocs2", 5.0), ("control", 0.0), ("mocs", 4.0)):
        for seed in range(3):
            folder = tmp_path / "runs" / "crowdhuman" / f"{recipe}_s{seed}"
            (folder / "weights").mkdir(parents=True)
            (folder / "weights" / "best.pt").write_bytes(b"weights")
            (folder / "metrics.json").write_text(
                json.dumps({"images": 9, "AP_COCO": 44.0, "AP_glob_100": 45 + gain + 0.1 * seed})
            )
            (folder / "diagnostics.json").write_text(json.dumps({"deficit": {"geometric": 19.0, "competition": 11.0}}))
            (folder / "predictions.json").write_text("[]")
    command = [sys.executable, str(ROOT / "scripts" / "collect.py"), "--datasets", "crowdhuman", "coco"]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    summary = (tmp_path / "outputs" / "summary.md").read_text()
    assert "| mocs | +4.00 [4.00, 4.00] |" in summary and "No finished run." in summary
    rows = [line.split("|")[1].strip() for line in summary.splitlines() if line.startswith("|")]
    assert rows[2:5] == ["control", "mocs", "mocs2"]
    minimal, full = (set(zipfile.ZipFile(tmp_path / "outputs" / f"mocs_{n}.zip").namelist()) for n in ("minimal", "full"))
    assert any(n.endswith("best.pt") for n in full) and any(n.endswith("predictions.json") for n in full)
    assert not any(n.endswith((".pt", "predictions.json")) for n in minimal) and minimal < full


def test_chain_script_is_valid_bash():
    subprocess.run(["bash", "-n", str(ROOT / "scripts" / "run_all.sh")], check=True)
