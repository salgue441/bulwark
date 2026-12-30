import torch
import torch.nn.functional as F

from bulwark.attacks.base import NoAttack, evasion_loss, project_linf

EPS = 8 / 255


def test_evasion_loss_is_mean_binary_cross_entropy():
    logits = torch.tensor([2.0, -1.0, 0.5, -3.0])
    labels = torch.tensor([1.0, 0.0, 0.0, 1.0])

    expected = F.binary_cross_entropy_with_logits(logits, labels)
    torch.testing.assert_close(evasion_loss(logits, labels), expected)


def test_evasion_loss_accepts_integer_labels():
    logits = torch.tensor([2.0, -1.0, 0.5, -3.0])
    labels = torch.tensor([1, 0, 0, 1])

    expected = F.binary_cross_entropy_with_logits(logits, labels.float())
    torch.testing.assert_close(evasion_loss(logits, labels), expected)


def test_evasion_loss_is_a_scalar():
    assert evasion_loss(torch.zeros(4), torch.ones(4)).shape == ()


def test_project_linf_stays_within_epsilon_of_original(images):
    noise = torch.randn(images.shape, generator=torch.Generator().manual_seed(1))

    projected = project_linf(images + noise, images, EPS)

    assert (projected - images).abs().max() <= EPS + 1e-6


def test_project_linf_stays_within_unit_range(images):
    noise = torch.randn(images.shape, generator=torch.Generator().manual_seed(1))

    projected = project_linf(images + noise, images, EPS)

    assert projected.min() >= 0.0
    assert projected.max() <= 1.0


def test_project_linf_leaves_points_inside_the_ball_unchanged():
    x = torch.full((1, 3, 4, 4), 0.5)
    x_adv = x + torch.linspace(-EPS / 2, EPS / 2, 48).reshape(1, 3, 4, 4)

    torch.testing.assert_close(project_linf(x_adv, x, EPS), x_adv)


def test_project_linf_clips_to_ball_edge():
    x = torch.full((1, 3, 2, 2), 0.5)

    projected = project_linf(x + 1.0, x, EPS)

    torch.testing.assert_close(projected, x + EPS)


def test_no_attack_returns_images_unchanged(images, fake_labels):
    torch.testing.assert_close(NoAttack()(images, fake_labels), images, rtol=0, atol=0)
