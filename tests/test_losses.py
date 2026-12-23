"""Losses against direct implementations of their formulas."""

import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F

from mocs.core.profile import Profile
from mocs.losses import (
    LevelMemory,
    level_cross_entropy,
    list_mle,
    paired_iou,
    pooled_level_sorting,
    sample_background,
    scale_gradient,
    support_hinge,
)  # fmt: skip


def random_levels(n: int, share: float) -> torch.Tensor:
    return torch.where(torch.rand(n) < share, torch.randint(1, 11, (n,)) / 10.0, torch.zeros(n))


def naive_sorting(z, t, g, z_mem, t_mem, g_mem, kappa):
    """Equation (8) written as loops: inversions below lower levels, and above higher levels of the memory."""
    total, count = z.sum() * 0, 0
    for i in range(len(z)):
        if t[i] <= 0:
            continue
        error, weight = 0.0, 0.0
        for j in range(len(z)):
            if g[j] == g[i] and t[i] - t[j] > 1e-6:
                weight += t[i] - t[j]
                error = error + (t[i] - t[j]) * torch.sigmoid((z[j] - z[i]) / kappa)
        for j in range(len(z_mem)):
            gap = t[i] - t_mem[j]
            if g_mem[j] == g[i] and abs(gap) > 1e-6:
                weight += abs(gap)
                error = error + abs(gap) * torch.sigmoid(torch.sign(gap) * (z_mem[j] - z[i]) / kappa)
        if weight > 0:
            total, count = total + error / weight, count + 1
    return total / max(count, 1)


@pytest.mark.parametrize("block", [3, 256])
def test_sorting_matches_the_formula(block):
    torch.manual_seed(0)
    for _ in range(10):
        z, t, g = torch.randn(40, requires_grad=True), random_levels(40, 0.4), torch.randint(0, 3, (40,))
        memory = LevelMemory(2)
        for _ in range(3):  # the first entry falls out of a memory of two
            memory.write(torch.randn(15), random_levels(15, 0.5), torch.randint(0, 3, (15,)))
        assert len(memory) == 2
        value = pooled_level_sorting(z, t, g, memory, ratio=100, update=False, block=block)
        chosen = torch.cat([torch.nonzero(t > 0).flatten(), sample_background(z.detach(), t, g, 100)])
        expected = naive_sorting(z[chosen], t[chosen], g[chosen], *memory.read(z.detach()), 0.5)
        assert value.item() == pytest.approx(expected.item(), abs=1e-5)
        assert torch.allclose(*(torch.autograd.grad(v, z)[0] for v in (value, expected)), atol=1e-6)


def test_equal_levels_stay_unordered():
    z = torch.randn(6, requires_grad=True)
    pooled_level_sorting(z, torch.full((6,), 0.4), torch.zeros(6, dtype=torch.long)).backward()
    assert not z.grad.any()


def test_memory_entries_are_constants():
    memory = LevelMemory(4)
    old = torch.tensor([3.0], requires_grad=True)
    memory.write(old, torch.tensor([0.2]), torch.tensor([0]))
    new = torch.tensor([0.0], requires_grad=True)
    pooled_level_sorting(new, torch.tensor([0.9]), torch.tensor([0]), memory).backward()
    assert new.grad.item() < 0 and old.grad is None  # descent raises the new positive above the remembered lower level


def test_background_is_the_highest_scored_and_capped_per_group():
    logits = torch.tensor([5.0, 1.0, 3.0, 2.0, 9.0, 8.0])
    level = torch.tensor([0.5, 0.0, 0.0, 0.0, 0.0, 0.0])
    group = torch.tensor([0, 0, 0, 0, 1, 1])
    assert sample_background(logits, level, group, 2).tolist() == [2, 3]  # group 1 has no positive


def test_gradient_coupling():
    x = torch.randn(7, requires_grad=True)
    for gamma in (0.1, 1.0):
        y = scale_gradient(x, gamma)
        assert torch.equal(x, y)
        assert torch.allclose(torch.autograd.grad(y.sum(), x)[0], torch.full((7,), gamma))
    assert not scale_gradient(x, 0.0).requires_grad


def test_one_logit_receives_the_sum_of_the_threshold_losses():
    profile = Profile.ap()
    depth = torch.tensor([0, 3, 10, 7])
    omega = torch.tensor(profile.omega, dtype=torch.float32)
    member = (depth[:, None] >= torch.arange(1, 11)).float()
    z = torch.randn(4, requires_grad=True)
    by_threshold = (F.binary_cross_entropy_with_logits(z[:, None].expand(4, 10), member, reduction="none") * omega).sum()
    joint = level_cross_entropy(z, torch.tensor(profile.levels, dtype=torch.float32)[depth], 1.0)
    assert joint.item() == pytest.approx(by_threshold.item(), rel=1e-5)
    assert torch.allclose(*(torch.autograd.grad(v, z)[0] for v in (joint, by_threshold)), atol=1e-6)


def test_hinge_vanishes_inside_the_margin():
    similarity = torch.tensor([0.60, 0.52, 0.55], requires_grad=True)
    value = support_hinge(similarity, torch.full((3,), 0.5), torch.full((3,), 0.1), margin=0.05)
    assert value.item() == pytest.approx(0.1 * 0.03, abs=1e-6)
    assert torch.allclose(torch.autograd.grad(value, similarity)[0], torch.tensor([0.0, -0.1, 0.0]), atol=1e-6)


def test_paired_iou():
    a = torch.tensor([[0.0, 0.0, 2.0, 2.0], [0.0, 0.0, 1.0, 1.0]])
    b = torch.tensor([[1.0, 0.0, 3.0, 2.0], [2.0, 2.0, 3.0, 3.0]])
    assert paired_iou(a, b).tolist() == pytest.approx([1 / 3, 0.0])


def test_list_likelihood_prefers_the_right_order():
    level, group = torch.tensor([0.9, 0.5, 0.0]), torch.zeros(3, dtype=torch.long)
    good, bad = (list_mle(torch.tensor(z), level, group) for z in ([2.0, 1.0, 0.0], [0.0, 1.0, 2.0]))
    assert good < bad
