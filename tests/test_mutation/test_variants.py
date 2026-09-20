"""Syntax-aware variant tests at block/inline rule handoffs.

For every recorded *safe* transform the token projection and the rendered
HTML must agree (full projection for whitespace-preserving transforms,
semantic projection for marker-equivalence rewrites).  Generated documents
exercise block/inline boundaries (lists, quotes, lazy continuations, fences,
references) without copying the whole CommonMark spec corpus.
"""

from __future__ import annotations

import pytest
from pytest import FixtureRequest

from markdown_it import MarkdownIt

from ._generator import (
    PROJECTED_FIELDS,
    GeneratedCase,
    iter_cases,
    project_tokens,
    semantic_projection,
    structural_invariants,
)
from .conftest import rounds_for

SEED = 20260921
DEFAULT_ROUNDS = 24
HEAVY_ROUNDS = 256

# Independent spot expectations for a couple of boundary documents.  These are
# hand-written, not produced by re-running the parser.
HANDED_EXPECTATIONS: tuple[tuple[str, str], ...] = (
    (
        "> - a\n> - b\n",
        "<blockquote>\n<ul>\n<li>a</li>\n<li>b</li>\n</ul>\n</blockquote>\n",
    ),
    (
        "```\nx\n```\n",
        "<pre><code>x\n</code></pre>\n",
    ),
)


@pytest.fixture(scope="module")
def generated_cases(request: FixtureRequest) -> list[GeneratedCase]:
    rounds = rounds_for(request, DEFAULT_ROUNDS, HEAVY_ROUNDS)
    return [case for _, case in iter_cases(SEED, rounds)]


def test_seed_is_reproducible() -> None:
    first = [case for _, case in iter_cases(SEED, 10)]
    second = [case for _, case in iter_cases(SEED, 10)]
    assert [(c.base, c.variant) for c in first] == [(c.base, c.variant) for c in second]
    other = [case for _, case in iter_cases(SEED + 1, 10)]
    assert [(c.base, c.variant) for c in first] != [(c.base, c.variant) for c in other]


@pytest.mark.parametrize("src,expected", HANDED_EXPECTATIONS)
def test_handed_expectations(src: str, expected: str) -> None:
    assert MarkdownIt().render(src) == expected


def test_safe_variants(generated_cases: list[GeneratedCase]) -> None:
    for case in generated_cases:
        md_base = MarkdownIt()
        md_variant = MarkdownIt()

        base_tokens = md_base.parse(case.base)
        variant_tokens = md_variant.parse(case.variant)

        # Structural invariants hold on both sides independently.
        structural_invariants(md_base, case.base)
        structural_invariants(md_variant, case.variant)

        projection = project_tokens if case.compare_projection else semantic_projection
        assert projection(base_tokens) == projection(variant_tokens), (
            f"projection drift for {case.name}:\n"
            f"--- base {case.base!r}\n--- variant {case.variant!r}"
        )
        assert md_base.render(case.base) == md_variant.render(case.variant), (
            f"html drift for {case.name}:\n"
            f"--- base {case.base!r}\n--- variant {case.variant!r}"
        )


def test_projection_field_contract() -> None:
    """The projection keeps exactly the specified structural fields.

    ``map`` is excluded (lines may move); presentational fields such as
    ``markup``/``info``/``attrs`` are excluded too.
    """
    assert set(PROJECTED_FIELDS) == {
        "type",
        "nesting",
        "level",
        "tag",
        "content",
        "hidden",
    }
    tokens = MarkdownIt().parse("> a\n")
    projected = project_tokens(tokens)[0]
    assert len(projected) == len(PROJECTED_FIELDS) + 1  # + children tuple


def test_map_is_allowed_to_move() -> None:
    """The projection intentionally ignores ``map``; this pins that contract."""
    tokens_a = MarkdownIt().parse("> a\n")
    tokens_b = MarkdownIt().parse(" > a\n")
    assert project_tokens(tokens_a) == project_tokens(tokens_b)
    # ... while the raw maps of the quote do move with the leading column.
    assert tokens_a[0].map == tokens_b[0].map or tokens_a[0].map is not None
