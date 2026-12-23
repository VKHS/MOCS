"""The YOLO26 integration on randomly initialized models: head, criterion, second hypothesis, export."""

import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ultralytics")

from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel, PoseModel, SegmentationModel

from mocs.config import MOCSConfig
from mocs.hosts.similarity import MaskSimilarity
from mocs.hosts.yolo26 import install, installed, uninstall

SIZE = 160
TASKS = {
    "detect": ("yolo26n.yaml", DetectionModel, 3), "segment": ("yolo26n-seg.yaml", SegmentationModel, 3),
    "pose": ("yolo26n-pose.yaml", PoseModel, 1),
}  # fmt: skip


def build(task: str):
    path, kind, classes = TASKS[task]
    torch.manual_seed(0)
    model = kind(path, nc=classes, verbose=False)
    model.args = get_cfg()
    return model


def batch(task: str, model=None, images: int = 2) -> dict:
    """Random images with four objects each. With a model, the objects are read off four of its own predictions, so that
    its hypotheses reach them also by keypoint similarity and mask IoU."""
    rng = np.random.default_rng(0)
    classes = TASKS[task][2]
    out = {
        "img": torch.rand(images, 3, SIZE, SIZE, generator=torch.Generator().manual_seed(1)),
        "batch_idx": torch.arange(images).repeat_interleave(4).float(),
        "cls": torch.as_tensor(rng.integers(0, classes, (4 * images, 1))).float(),
        "bboxes": torch.as_tensor(
            np.concatenate([rng.uniform(0.3, 0.7, (4 * images, 2)), rng.uniform(0.15, 0.4, (4 * images, 2))], 1)
        ).float(),
    }
    if model is None:
        return out
    model.criterion = model.init_criterion()
    loss = model.criterion.one2one
    with torch.no_grad():
        predictions = model(out["img"])["one2one"]
        anchors, strides = loss._cached_anchors(predictions["feats"])
        boxes = loss.bbox_decode(anchors, predictions["boxes"].permute(0, 2, 1).contiguous()) * strides
        # interior cells of the middle level; the second object sits next to the first one and is not reached at 0.95
        cells = torch.tensor([22, 23 if task == "segment" else 22, 26, 66]) + (SIZE // 8) ** 2
        corners = boxes[:, cells].reshape(-1, 4) / SIZE
        corners[1::4, ::2] += 4 / SIZE
        out["bboxes"] = torch.cat([(corners[:, :2] + corners[:, 2:]) / 2, corners[:, 2:] - corners[:, :2]], 1)
        if task == "pose":
            joints = (loss._keypoints(predictions, anchors)[..., :2] * strides[:, None])[:, cells].reshape(-1, 17, 2) / SIZE
            joints[1::4, :, 0] += 4 / SIZE
            out["keypoints"] = torch.cat([joints, torch.full_like(joints[..., :1], 2.0)], -1)
        if task == "segment":
            proto = predictions["proto"][0] if isinstance(predictions["proto"], tuple) else predictions["proto"]
            grid = proto.shape[-1]
            kernel = MaskSimilarity(
                predictions["mask_coefficient"].permute(0, 2, 1), proto, boxes, torch.full((images,), grid / SIZE),
                torch.zeros(images, 1, grid, grid),
            )  # fmt: skip
            out["masks"], out["sem_masks"] = torch.zeros(images, grid, grid), torch.zeros(images, grid, grid)
            for x in range(images):
                for n, cell in enumerate(cells.tolist()):
                    logits = kernel.coefficients[x, cell] @ proto[x].flatten(1)
                    hard = (logits > 0) & kernel._inside(kernel.boxes[x, cell][None] * kernel.scale[x])[0]
                    out["masks"][x][hard.view(grid, grid)] = n + 1
    return out


def flat(output) -> torch.Tensor:
    """Decoded predictions of an evaluation pass."""
    first = output[0]
    while not torch.is_tensor(first):
        first = first[0]
    return first


@pytest.mark.parametrize("second", ["none", "free"])
@pytest.mark.parametrize("task", list(TASKS))
def test_one_step(task, second):
    """A forward and backward pass reaches every trainable weight, the second output layers included."""
    model = install(build(task), MOCSConfig(second=second, workers=2)).train()
    loss, _ = model.loss(batch(task, model))
    assert torch.isfinite(loss).all()
    loss.sum().backward()
    stats = model.criterion.stats
    assert stats["images"] == 2 and stats["carriers"] > 0
    silent = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not silent, silent
    if second == "free":
        assert stats["destinations"] > 0
        moved = [n for n, p in model.named_parameters() if ".mocs_" in n and p.grad.abs().sum() > 0]
        assert any("mocs_box" in n for n in moved) and any("mocs_cls" in n for n in moved)


def rounded(value, dtype):
    """Predictions as a network returns them under mixed precision."""
    if isinstance(value, dict):
        return {k: rounded(v, dtype) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(rounded(v, dtype) for v in value)
    return value.to(dtype) if torch.is_tensor(value) and value.is_floating_point() else value


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["float16", "bfloat16"])
@pytest.mark.parametrize("task", list(TASKS))
def test_mixed_precision_changes_no_similarity(task, dtype):
    """With 16-bit predictions under autocast, the criterion sees the similarities of single precision, and trains."""
    model = install(build(task), MOCSConfig(second="free", workers=2)).train()
    data = batch(task, model)
    loss = model.criterion.one2one
    inner, seen = loss.mocs_similarity, []
    loss.mocs_similarity = lambda *args: seen.append(inner(*args)) or seen[-1]
    predictions = rounded(model(data["img"]), dtype)
    b, a = (v.flatten() for v in torch.meshgrid(torch.arange(2), torch.arange(0, 525, 3), indexing="ij"))
    matrices, values = [], []
    for mixed in (False, True):
        given = predictions if mixed else rounded(predictions, torch.float32)
        with torch.autocast("cpu", dtype=dtype, enabled=mixed):
            total, _ = model.criterion(given, data)
            matrices += [kernel.matrix(b, a) for kernel in seen]
            values += [kernel.paired(b, a, b * 0) for kernel in seen]
        assert torch.isfinite(total).all() and model.criterion.stats["carriers"] > 0
        seen.clear()
    single, mixed = (torch.stack(m) for m in (matrices[:2], matrices[2:]))
    assert single.dtype == torch.float64 and single.max() > 0.5 and torch.equal(single, mixed)
    assert torch.equal(torch.stack(values[:2]), torch.stack(values[2:]))
    total.sum().backward()
    assert all(torch.isfinite(p.grad).all() for n, p in model.named_parameters() if ".mocs_" in n and p.grad is not None)


def test_released_loss_is_untouched_under_the_control():
    """``target: control`` with a detached one-to-one branch is the released model, term by term."""
    data = batch("detect")
    released = build("detect").train()
    ours = install(build("detect"), MOCSConfig(target="control", gamma=0.0)).train()
    values = [m.loss({k: v.clone() for k, v in data.items()})[0] for m in (released, ours)]
    assert torch.allclose(*values, atol=1e-6)


def test_coupling_changes_gradients_but_no_value():
    data = batch("detect")
    losses, gradients = [], []
    for gamma in (0.0, 0.1, 0.2):
        model = install(build("detect"), MOCSConfig(gamma=gamma, workers=1, time_cap=float("inf"))).train()
        model.requires_grad_(True)
        model.criterion = model.init_criterion()
        predictions = model(data["img"])
        value = model.criterion.one2one.loss(model.criterion.one2one.parse_output(predictions)["one2one"], data)[0].sum()
        weight = model.model[0].conv.weight
        losses.append(value.item())
        gradients.append(torch.autograd.grad(value, weight, allow_unused=True)[0])
    assert losses[0] == pytest.approx(losses[1], rel=1e-6) and losses[1] == pytest.approx(losses[2], rel=1e-6)
    assert gradients[0] is None  # the released detach
    assert torch.allclose(2 * gradients[1], gradients[2], rtol=1e-3, atol=1e-6)


def test_second_hypothesis_starts_as_a_copy_and_doubles_the_list():
    model = install(build("detect"), MOCSConfig(second="free")).eval()
    images = batch("detect")["img"]
    with torch.no_grad():
        predictions = model(images)[1]["one2one"]
    anchors = predictions["scores"].shape[2]
    assert torch.equal(predictions["scores"], predictions["second_scores"])
    assert torch.equal(predictions["boxes"], predictions["second_boxes"])
    decoded = model.model[-1]._inference(predictions)
    assert decoded.shape[2] == 2 * anchors


@pytest.mark.parametrize("task, classes, extra", [("detect", 80, 19644), ("segment", 80, 22812), ("pose", 1, 22329)])
def test_size_of_the_second_hypothesis(task, classes, extra):
    """One 1x1 convolution per output and level, at the class numbers of the released checkpoints."""
    path, kind, _ = TASKS[task]
    model = kind(path, nc=classes, verbose=False)
    before = sum(p.numel() for p in model.parameters())
    install(model, MOCSConfig(second="free"))
    assert sum(p.numel() for p in model.parameters()) - before == extra


def test_uninstall_returns_the_released_model():
    model = build("detect")
    images = batch("detect")["img"]
    names = list(model.state_dict())
    with torch.no_grad():
        before = flat(model.eval()(images)).clone()
    install(model, MOCSConfig())
    assert installed(model)
    with torch.no_grad():
        assert torch.equal(flat(model(images)), before)  # the deployed graph computes what the released one does
    uninstall(model)
    assert type(model) is DetectionModel and list(model.state_dict()) == names
    assert not any(name.startswith("mocs") for name in vars(model.model[-1])) and not hasattr(model, "mocs_config")
    with torch.no_grad():
        assert torch.equal(flat(model(images)), before)


def test_a_second_hypothesis_cannot_be_removed():
    with pytest.raises(ValueError):
        uninstall(install(build("detect"), MOCSConfig(second="free")))


@pytest.mark.parametrize("second", ["none", "free"])
def test_fused_model_keeps_its_predictions(second):
    model = install(build("detect"), MOCSConfig(second=second)).eval()
    images = batch("detect")["img"]
    with torch.no_grad():
        before = flat(model(images)).clone()
        after = flat(copy.deepcopy(model).fuse(verbose=False)(images))
    assert before.shape == after.shape and torch.allclose(before, after, atol=1e-2, rtol=1e-3)


def test_only_yolo26_models_are_accepted():
    with pytest.raises(TypeError):
        install(DetectionModel("yolo11n.yaml", nc=3, verbose=False), MOCSConfig())
