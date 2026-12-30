"""Global seeding and stable derived seeds."""

import hashlib
import json
import random

import numpy as np
import torch

_SEED_MODULUS = 2**31


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch global state and make cuDNN deterministic.

    This is the only place in the package that touches global random state.

    Args:
        seed: The seed.
    """
    random.seed(seed)
    # The legacy global NumPy state is seeded on purpose: third-party code may still read it.
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def derive_seed(seed: int, *keys: str | int) -> int:
    """Derive a seed from a base seed and a sequence of keys.

    The result depends only on the values (SHA-256, not ``hash()``), so it is the same across
    processes, platforms and ``PYTHONHASHSEED`` values. ``1`` and ``"1"`` are different keys.

    Args:
        seed: Base seed.
        *keys: Strings or integers identifying the use, e.g. a chain name and an image index.

    Returns:
        A seed in ``[0, 2**31)``.
    """
    payload = json.dumps([seed, *keys], separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % _SEED_MODULUS
