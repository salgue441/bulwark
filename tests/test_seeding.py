import os
import random
import subprocess
import sys

import numpy as np
import torch

from bulwark.seeding import derive_seed, seed_everything


def test_derive_seed_is_repeatable_within_a_process() -> None:
    assert derive_seed(7, "light", 3) == derive_seed(7, "light", 3)


def test_derive_seed_returns_int_in_31_bit_range() -> None:
    for seed in range(20):
        for index in range(20):
            value = derive_seed(seed, "chain", index)
            assert isinstance(value, int)
            assert 0 <= value < 2**31


def test_derive_seed_differs_across_keys() -> None:
    seeds = {derive_seed(0, "heavy", index) for index in range(200)}
    assert len(seeds) == 200


def test_derive_seed_differs_across_string_keys() -> None:
    assert derive_seed(0, "light", 0) != derive_seed(0, "heavy", 0)


def test_derive_seed_differs_across_base_seeds() -> None:
    assert derive_seed(0, "light", 0) != derive_seed(1, "light", 0)


def test_derive_seed_without_keys_is_repeatable() -> None:
    assert derive_seed(5) == derive_seed(5)


def test_derive_seed_is_stable_across_processes() -> None:
    code = "from bulwark.seeding import derive_seed; print(derive_seed(3, 'light', 'x', 9))"
    outputs = set()
    for hash_seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed}
        result = subprocess.run(
            [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
        )
        outputs.add(int(result.stdout.strip()))
    assert outputs == {derive_seed(3, "light", "x", 9)}


# seed_everything seeds the legacy global NumPy state, so the draw must read that state.
def _draw() -> tuple[float, float, float]:
    legacy_numpy = float(np.random.rand())  # noqa: NPY002
    return random.random(), legacy_numpy, float(torch.rand(1).item())


def test_seed_everything_makes_global_generators_repeatable() -> None:
    seed_everything(123)
    first = _draw()
    seed_everything(123)
    assert _draw() == first


def test_seed_everything_depends_on_the_seed() -> None:
    seed_everything(1)
    first = _draw()
    seed_everything(2)
    second = _draw()
    assert all(a != b for a, b in zip(first, second, strict=True))


def test_seed_everything_enables_deterministic_cudnn() -> None:
    seed_everything(0)
    assert torch.backends.cudnn.deterministic is True
