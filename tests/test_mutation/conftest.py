"""Shared knobs for the syntax-aware mutation suite.

The default collection is short and fixed (see ``corpus.short_documents``).
Set ``MDIT_MUTATION_HEAVY=1`` to opt into the long bounded round; the number
of rounds can be overridden with ``MDIT_MUTATION_ROUNDS``.
"""

from __future__ import annotations

import os
import random

import pytest

from .corpus import SEED


def heavy_rounds(default: int = 3, heavy: int = 50) -> int:
    """Return the configured number of bounded rounds.

    Light runs (the default) use ``default``; ``MDIT_MUTATION_HEAVY`` switches to
    ``heavy`` and ``MDIT_MUTATION_ROUNDS`` overrides either value.
    """
    override = os.environ.get("MDIT_MUTATION_ROUNDS")
    if override is not None:
        return int(override)
    return heavy if os.environ.get("MDIT_MUTATION_HEAVY") else default


@pytest.fixture
def heavy(request: pytest.FixtureRequest) -> bool:
    return bool(int(os.environ.get("MDIT_MUTATION_HEAVY", "0")))


def fixed_rng(label: str) -> random.Random:
    """Deterministic per-feature RNG derived from the master fixed seed."""
    digest = sum(ord(ch) * (i + 1) for i, ch in enumerate(label))
    return random.Random(SEED ^ digest)
