import torch

from bulwark.attacks.base import NoAttack
from bulwark.attacks.pgd import PGD
from bulwark.attacks.registry import build_attack
from bulwark.config import AttackConfig


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def test_none_builds_no_attack(make_recording_model):
    attack = build_attack(AttackConfig(kind="none"), [make_recording_model()])

    assert isinstance(attack, NoAttack)


def test_pgd_builds_pgd(make_recording_model):
    attack = build_attack(AttackConfig(kind="pgd"), [make_recording_model()], _generator())

    assert isinstance(attack, PGD)


def test_pgd_uses_configured_epsilon(make_recording_model, images, fake_labels):
    config = AttackConfig(kind="pgd", epsilon=0.01, step_size=0.005, steps=2)
    attack = build_attack(config, [make_recording_model()], _generator())

    delta = (attack(images, fake_labels) - images).abs().max()

    assert 0 < delta <= 0.01 + 1e-6


def test_pgd_scores_untransformed_inputs(make_recording_model, images, fake_labels):
    model = make_recording_model()
    config = AttackConfig(kind="pgd", steps=2)

    build_attack(config, [model], _generator())(images, fake_labels)

    assert set(model.shapes) == {(4, 3, 32, 32)}


def test_di_builds_pgd(make_recording_model):
    attack = build_attack(AttackConfig(kind="di"), [make_recording_model()], _generator())

    assert isinstance(attack, PGD)


def test_di_scores_diverse_inputs(make_recording_model, images, fake_labels):
    model = make_recording_model()
    config = AttackConfig(kind="di", steps=2, di_probability=1.0, di_resize_ratio=1.5)

    build_attack(config, [model], _generator())(images, fake_labels)

    assert set(model.shapes) == {(4, 3, 48, 48)}
