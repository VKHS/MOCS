"""Dataset converters and list loading on miniature copies of the original layouts."""

import json

import numpy as np
import pytest
import yaml
from PIL import Image

from mocs.data import convert
from mocs.data.lists import COCO_SIGMAS, load


def picture(path, width=100, height=80):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height)).save(path)


def test_crowdhuman(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "out"
    person = {
        "tag": "person",
        "fbox": [10, 10, 20, 40],
        "vbox": [12, 12, 10, 20],
        "hbox": [14, 10, 6, 6],
        "extra": {},
        "head_attr": {"ignore": 1},
    }
    crowd = {"tag": "mask", "fbox": [-10, 0, 40, 40], "vbox": [0, 0, 5, 5], "hbox": [0, 0, 5, 5], "extra": {"ignore": 1}}
    for split in ("train", "val"):
        picture(source / "Images" / f"{split},1.jpg")
        (source / f"annotation_{split}.odgt").write_text(json.dumps({"ID": f"{split},1", "gtboxes": [person, crowd]}) + "\n")
    path = convert.crowdhuman(source, output, "full")
    assert yaml.safe_load(path.read_text())["names"] == {0: "person"}
    truth = json.loads((output / "annotations" / "val.json").read_text())
    assert [a["iscrowd"] for a in truth["annotations"]] == [0, 1]
    assert truth["annotations"][1]["bbox"] == [0.0, 0.0, 30.0, 40.0]  # clipped to the image
    label = (output / "labels" / "val" / "val,1.txt").read_text().split()
    assert [float(v) for v in label] == pytest.approx([0, 0.2, 0.375, 0.2, 0.5])
    assert (output / "images" / "val" / "val,1.jpg").exists()
    convert.crowdhuman(source, tmp_path / "head", "head")
    head = json.loads((tmp_path / "head" / "annotations" / "val.json").read_text())
    assert [a["iscrowd"] for a in head["annotations"]] == [1, 1]  # the head box carries its own ignore flag


def test_crowdpose(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "out"
    joints = [v for j in range(14) for v in (10 + j, 20 + j, 2 if j % 2 else 0)]
    (source / "json").mkdir(parents=True)
    for split in ("trainval", "test"):
        picture(source / "images" / f"{split}.jpg")
        content = {
            "images": [{"id": 7, "file_name": f"{split}.jpg", "crowdIndex": 0.4}],
            "annotations": [{"image_id": 7, "bbox": [5, 5, 40, 50], "keypoints": joints, "iscrowd": 0}],
        }
        (source / "json" / f"crowdpose_{split}.json").write_text(json.dumps(content))
    settings = yaml.safe_load(convert.crowdpose(source, output).read_text())
    assert settings["kpt_shape"] == [14, 3] and len(settings["kpt_oks_sigmas"]) == 14
    truth = json.loads((output / "annotations" / "test.json").read_text())
    assert truth["images"][0]["crowdIndex"] == 0.4 and truth["annotations"][0]["num_keypoints"] == 7
    values = [float(v) for v in (output / "labels" / "test" / "test.txt").read_text().split()]
    assert len(values) == 5 + 3 * 14 and values[5:8] == [0, 0, 0] and values[8:11] == pytest.approx([0.11, 21 / 80, 2])


def test_mot20_leaves_one_sequence_out(tmp_path):
    source, output = tmp_path / "raw", tmp_path / "out"
    for name in ("MOT20-01", "MOT20-02"):
        folder = source / "train" / name
        for frame in (1, 2, 6):
            picture(folder / "img1" / f"{frame:06d}.jpg")
        (folder / "seqinfo.ini").write_text("[Sequence]\nimDir=img1\nimExt=.jpg\n")
        (folder / "gt").mkdir()
        rows = [
            f"{f},{n},10,10,20,30,1,{kind},{seen}"
            for f in (1, 2, 6)
            for n, kind, seen in ((1, 1, 0.9), (2, 1, 0.1), (3, 7, 1), (4, 3, 1))
        ]
        (folder / "gt" / "gt.txt").write_text("\n".join(rows))
    convert.mot20(source, output, "MOT20-01")
    val, train = (json.loads((output / "annotations" / f"{s}.json").read_text()) for s in ("val", "train"))
    assert [i["file_name"] for i in val["images"]] == ["MOT20-01_000001.jpg", "MOT20-01_000006.jpg"]  # every fifth frame
    assert all(i["file_name"].startswith("MOT20-02") for i in train["images"])
    assert [a["iscrowd"] for a in val["annotations"][:3]] == [0, 1, 1]  # hidden pedestrian and static person are ignored
    with pytest.raises(ValueError):
        convert.mot20(source, output, "MOT20-09")


def test_annotations_of_a_yolo_dataset(tmp_path):
    pytest.importorskip("ultralytics")
    for split in ("train", "val"):
        picture(tmp_path / "images" / split / "a.jpg")
        (tmp_path / "labels" / split).mkdir(parents=True)
        (tmp_path / "labels" / split / "a.txt").write_text("1 0.5 0.5 0.2 0.5\n")
    (tmp_path / "data.yaml").write_text(f"path: {tmp_path}\ntrain: images/train\nval: images/val\nnames: [cat, dog]\n")
    truth = json.loads(convert.yolo_annotations(tmp_path / "data.yaml", tmp_path / "out" / "val.json").read_text())
    assert [c["id"] for c in truth["categories"]] == [1, 2] and truth["annotations"][0]["category_id"] == 2
    assert truth["annotations"][0]["bbox"] == pytest.approx([40, 20, 20, 40])
    assert truth["images"][0]["file_name"].endswith("a.jpg")


def write(tmp_path, truth, found):
    (tmp_path / "truth.json").write_text(json.dumps(truth))
    (tmp_path / "found.json").write_text(json.dumps(found))
    return tmp_path / "found.json", tmp_path / "truth.json"


def test_load_boxes(tmp_path):
    truth = {
        "images": [{"id": 1}, {"id": 2}], "categories": [{"id": 1}, {"id": 3}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0},
            {"image_id": 1, "category_id": 1, "bbox": [20, 0, 40, 40], "iscrowd": 1},
        ],
    }  # fmt: skip
    found = [
        {"image_id": 1, "category_id": 1, "bbox": [22, 0, 10, 10], "score": 0.4},
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 5], "score": 0.9},
        {"image_id": 1, "category_id": 3, "bbox": [22, 0, 10, 10], "score": 0.2},
    ]
    lists = load(*write(tmp_path, truth, found))
    first, empty = lists.images
    assert first.score.tolist() == [0.9, 0.4, 0.2] and first.similarity[:, 0].tolist() == [0.5, 0.0, 0.0]
    assert first.ignore.tolist() == [0.0, 1.0, 0.0]  # crowd regions cover boxes of their own class only
    assert empty.score.size == 0 and empty.object_cls.size == 0


def test_load_keypoints_and_masks(tmp_path):
    pytest.importorskip("pycocotools")
    joints = [v for j in range(17) for v in (float(j), float(2 * j), 2)]
    square = lambda x, y, s: [[x, y, x + s, y, x + s, y + s, x, y + s]]
    truth = {
        "images": [{"id": 1, "width": 60, "height": 60}], "categories": [{"id": 1}],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "area": 400, "iscrowd": 0, "keypoints": joints,
             "num_keypoints": 17, "segmentation": square(0, 0, 20)},
            {"image_id": 1, "category_id": 1, "bbox": [30, 30, 20, 20], "area": 400, "iscrowd": 0, "keypoints": [0] * 51,
             "num_keypoints": 0, "segmentation": square(30, 30, 20)},
        ],
    }  # fmt: skip
    found = [
        {
            "image_id": 1,
            "category_id": 1,
            "score": 0.9,
            "keypoints": joints,
            "bbox": [0, 0, 20, 20],
            "segmentation": square(0, 0, 10),
        }
    ]
    paths = write(tmp_path, truth, found)
    keypoints = load(*paths, task="keypoints", sigmas=COCO_SIGMAS).images[0]
    assert keypoints.similarity.tolist() == [[1.0]]  # the person without labelled joints is no object
    masks = load(*paths, task="segm").images[0]
    assert np.allclose(masks.similarity, [[0.25, 0.0]], atol=0.02)
