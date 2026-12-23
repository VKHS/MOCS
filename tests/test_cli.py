"""The command line on small files."""

import json

import pytest

from mocs.cli import main


@pytest.fixture
def files(tmp_path):
    truth = {
        "images": [{"id": 1}, {"id": 2}], "categories": [{"id": 1}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 100, 100]},
            {"image_id": 1, "category_id": 1, "bbox": [26, 0, 100, 100]},
            {"image_id": 2, "category_id": 1, "bbox": [0, 0, 50, 50]},
        ],
    }  # fmt: skip
    found = [
        {"image_id": 1, "category_id": 1, "bbox": [4, 0, 96, 100], "score": 0.9},
        {"image_id": 1, "category_id": 1, "bbox": [-9, 0, 80, 100], "score": 0.5},
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 50, 26], "score": 0.8},
        {"image_id": 2, "category_id": 1, "bbox": [70, 70, 9, 9], "score": 0.7},
    ]
    (tmp_path / "truth.json").write_text(json.dumps(truth))
    (tmp_path / "found.json").write_text(json.dumps(found))
    return ["--predictions", str(tmp_path / "found.json"), "--annotations", str(tmp_path / "truth.json")]


def test_verify_writes_a_report(tmp_path, capsys):
    assert main(["verify", "--only", "ladder_of_matchings", "--output", str(tmp_path)]) == 0
    assert "11 of 11 agree" in capsys.readouterr().out
    assert "| ranks r_u |" in (tmp_path / "REPORT.md").read_text()
    assert all(row["passed"] for row in json.loads((tmp_path / "report.json").read_text()))


def test_evaluate(files, capsys):
    assert main(["evaluate", *files, "--pedestrian"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["images"] == 2 and out["AP_exact_100"] >= out["AP_glob_100"] and {"MR^-2", "JI"} <= set(out)


def test_diagnose(files, capsys):
    assert main(["diagnose", *files, "--search"]) == 0
    out = json.loads(capsys.readouterr().out)
    # the example of the method section pooled with a second image: oracle 46.83, best single assignment 42.72
    assert out["headroom"]["oracle"] == pytest.approx(46.83, abs=5e-3)
    assert out["headroom"]["R3"] == pytest.approx(42.72, abs=5e-3)
    assert out["deficit"]["total"] == pytest.approx(out["deficit"]["geometric"] + out["deficit"]["competition"])


def test_census(files, capsys):
    assert main(["census", "--annotations", files[3]]) == 0
    out = json.loads(capsys.readouterr().out)
    low, high = out["shareable_mass_percent"]
    assert out["objects"] == 3 and out["same_class_pairs"] == 1 and 0 < low <= high < 100


def test_overrides_must_be_pairs():
    from mocs.cli import _overrides

    assert _overrides(["gamma=0.2", "second=free", "union=false"]) == {"gamma": 0.2, "second": "free", "union": False}
    with pytest.raises(SystemExit):
        _overrides(["gamma"])
