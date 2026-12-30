import torch

from bulwark.attacks.base import evasion_loss
from bulwark.attacks.pgd import PGD

EPS = 8 / 255
STEP = 2 / 255


def _mean_loss(models, x, labels) -> float:
    with torch.no_grad():
        return sum(evasion_loss(m(x), labels).item() for m in models) / len(models)


def _within_budget(adv, x, eps=EPS) -> bool:
    return bool((adv - x).abs().max() <= eps + 1e-6 and adv.min() >= 0.0 and adv.max() <= 1.0)


def test_output_has_input_shape(make_detector, images, fake_labels):
    attack = PGD([make_detector()], epsilon=EPS, step_size=STEP, steps=2)

    assert attack(images, fake_labels).shape == images.shape


def test_output_stays_in_epsilon_ball_and_unit_range(make_detector, images, fake_labels):
    attack = PGD(
        [make_detector()],
        epsilon=EPS,
        step_size=STEP,
        steps=5,
        generator=torch.Generator().manual_seed(0),
    )

    assert _within_budget(attack(images, fake_labels), images)


def test_output_stays_in_budget_with_oversized_step(make_detector, images, fake_labels):
    attack = PGD([make_detector()], epsilon=EPS, step_size=0.5, steps=3, random_start=False)

    assert _within_budget(attack(images, fake_labels), images)


def test_raises_evasion_loss_over_clean_images(make_detector, images, fake_labels):
    model = make_detector()
    attack = PGD([model], epsilon=EPS, step_size=STEP, steps=10, random_start=False)

    adv = attack(images, fake_labels)

    assert _mean_loss([model], adv, fake_labels) > _mean_loss([model], images, fake_labels)


def test_model_parameters_receive_no_gradient(make_detector, images, fake_labels):
    model = make_detector()

    PGD([model], epsilon=EPS, step_size=STEP, steps=3)(images, fake_labels)

    assert all(p.grad is None for p in model.parameters())


def test_models_are_put_in_eval_mode(make_detector, images, fake_labels):
    model = make_detector().train()

    PGD([model], epsilon=EPS, step_size=STEP, steps=1)(images, fake_labels)

    assert not model.training


def test_ensemble_raises_mean_loss_and_stays_in_budget(make_detector, images, fake_labels):
    models = [make_detector(seed=0), make_detector(seed=1)]
    attack = PGD(models, epsilon=EPS, step_size=STEP, steps=10, random_start=False)

    adv = attack(images, fake_labels)

    assert _within_budget(adv, images)
    assert _mean_loss(models, adv, fake_labels) > _mean_loss(models, images, fake_labels)


def test_ensemble_scores_every_model(make_recording_model, images, fake_labels):
    models = [make_recording_model(), make_recording_model()]

    PGD(models, epsilon=EPS, step_size=STEP, steps=3)(images, fake_labels)

    assert all(len(m.shapes) >= 3 for m in models)


def test_momentum_raises_loss_and_stays_in_budget(make_detector, images, fake_labels):
    model = make_detector()
    attack = PGD([model], epsilon=EPS, step_size=STEP, steps=10, momentum=0.9, random_start=False)

    adv = attack(images, fake_labels)

    assert _within_budget(adv, images)
    assert _mean_loss([model], adv, fake_labels) > _mean_loss([model], images, fake_labels)


def test_without_random_start_attack_is_deterministic(make_detector, images, fake_labels):
    model = make_detector()

    first = PGD([model], epsilon=EPS, step_size=STEP, steps=3, random_start=False)(
        images, fake_labels
    )
    second = PGD([model], epsilon=EPS, step_size=STEP, steps=3, random_start=False)(
        images, fake_labels
    )

    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_without_random_start_images_are_perturbed(make_detector, images, fake_labels):
    attack = PGD([make_detector()], epsilon=EPS, step_size=STEP, steps=3, random_start=False)

    assert not torch.equal(attack(images, fake_labels), images)


def _random_start_attack(model, seed):
    return PGD(
        [model], epsilon=EPS, step_size=STEP, steps=1, generator=torch.Generator().manual_seed(seed)
    )


def test_random_start_is_reproducible_with_seeded_generator(make_detector, images, fake_labels):
    model = make_detector()

    first = _random_start_attack(model, 7)(images, fake_labels)
    second = _random_start_attack(model, 7)(images, fake_labels)

    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_random_start_depends_on_generator_seed(make_detector, images, fake_labels):
    model = make_detector()

    first = _random_start_attack(model, 7)(images, fake_labels)
    second = _random_start_attack(model, 8)(images, fake_labels)

    assert not torch.equal(first, second)


def test_input_transform_is_applied_before_forward_passes(
    make_recording_model, images, fake_labels
):
    model = make_recording_model()
    calls = []

    def transform(x):
        calls.append(tuple(x.shape))
        return torch.nn.functional.pad(x, (1, 1, 1, 1))

    PGD([model], epsilon=EPS, step_size=STEP, steps=3, input_transform=transform)(
        images, fake_labels
    )

    assert len(calls) >= 3
    assert all(shape == (4, 3, 34, 34) for shape in model.shapes)
