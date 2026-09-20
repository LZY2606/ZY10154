"""Shared options: short suite by default, heavy rounds opt-in."""

from __future__ import annotations

import os

from pytest import FixtureRequest, Parser


def pytest_addoption(parser: Parser) -> None:
    group = parser.getgroup("mutation")
    group.addoption(
        "--heavy-mutation",
        action="store_true",
        help="run the full bounded number of generated variant/mutation rounds",
    )
    group.addoption(
        "--mutation-rounds",
        type=int,
        default=None,
        help="explicit number of generated rounds (overrides the default/heavy cap)",
    )


def rounds_for(request: FixtureRequest, default: int, heavy: int) -> int:
    explicit: int | None = request.config.getoption("--mutation-rounds")
    if explicit is not None:
        return int(explicit)
    if request.config.getoption("--heavy-mutation"):
        return heavy
    if os.environ.get("MARKDOWN_IT_MUTATION_HEAVY"):
        return heavy
    return default
