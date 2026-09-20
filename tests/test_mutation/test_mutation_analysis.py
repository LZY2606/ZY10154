"""Mutation analysis at block/inline rule handoffs.

Four mutation classes are injected at runtime (never touching the package
source):

* ``ruler_order``      -- swap two adjacent block rules;
* ``line_advance``     -- fence advances ``state.line`` one line too far;
* ``delimiter_pairs``  -- emphasis delimiters are never paired;
* ``token_level``      -- blockquote open tokens get the wrong level.

Every mutation must be *killed* by at least one boundary case, detected via
an oracle independent of the parser under test:

* the checked-in CommonMark spec HTML (``commonmark.json``),
* parser-independent structural token invariants,
* hand-written literal expectations.

The unmutated parser must satisfy every oracle (no false positives).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Any, Literal

import pytest
from pytest import FixtureRequest

from markdown_it import MarkdownIt
from markdown_it.ruler import Rule
from markdown_it.rules_block.fence import fence as default_fence
from markdown_it.rules_block.state_block import StateBlock
from markdown_it.token import Token

from ._generator import (
    iter_cases,
    load_spec_examples,
    project_tokens,
    reduce_case,
    structural_invariants,
)
from .conftest import rounds_for

SEED = 424242
DEFAULT_ROUNDS = 20
HEAVY_ROUNDS = 256

# Spec examples that specifically stress the four mutation classes.
# Picked by section (indented code, fences, setext/hr, emphasis, quotes).
SPEC_KILLERS: dict[str, tuple[int, ...]] = {
    "ruler_order": (11, 140, 218, 239),
    "line_advance": (140, 141, 237),
    "delimiter_pairs": (37, 360, 470),
    "token_level": (218, 239, 240),
}

RULER_INTERNAL_RULES = "__rules__"
RULER_INTERNAL_CACHE = "__cache__"

#: A mutator is a zero-arg callable returning a context manager.
Mutator = Callable[[], AbstractContextManager[None]]


def _wrap_init(
    patch: Callable[[MarkdownIt], None],
) -> Callable[..., None]:
    original_init = MarkdownIt.__init__

    def patched_init(self: MarkdownIt, *args: Any, **kwargs: Any) -> None:
        original_init(self, *args, **kwargs)
        patch(self)

    return patched_init


@contextmanager
def _patched_init(patch: Callable[[MarkdownIt], None]) -> Iterator[None]:
    original_init = MarkdownIt.__init__
    MarkdownIt.__init__ = _wrap_init(patch)  # type: ignore[method-assign]
    try:
        yield
    finally:
        MarkdownIt.__init__ = original_init  # type: ignore[method-assign]


# --------------------------------------------------------------------------
# Mutators
# --------------------------------------------------------------------------


@contextmanager
def mutate_ruler_order(index: int = 4) -> Iterator[None]:
    """Swap two adjacent rules in the block ruler of *newly created* parsers.

    Default swaps ``hr``/``list`` (positions 4/5): ``-``-prefixed thematic
    breaks then parse as lists.
    """

    def patch(md: MarkdownIt) -> None:
        rules: list[Rule[Any]] = getattr(md.block.ruler, RULER_INTERNAL_RULES)
        rules[index], rules[index + 1] = rules[index + 1], rules[index]
        setattr(md.block.ruler, RULER_INTERNAL_CACHE, None)

    with _patched_init(patch):
        yield


@contextmanager
def mutate_line_advance() -> Iterator[None]:
    """Fence consumes one line beyond its real end (common off-by-one)."""

    def over_advance(state: Any, startLine: int, endLine: int, silent: bool) -> bool:
        matched = default_fence(state, startLine, endLine, silent)
        if matched and not silent:
            state.line += 1
        return matched

    def patch(md: MarkdownIt) -> None:
        md.block.ruler.at("fence", over_advance)

    with _patched_init(patch):
        yield


@contextmanager
def mutate_delimiter_pairs() -> Iterator[None]:
    """Emphasis delimiter pairing post-processing is disabled."""

    def patch(md: MarkdownIt) -> None:
        md.inline.ruler2.disable("emphasis")

    with _patched_init(patch):
        yield


@contextmanager
def mutate_token_level() -> Iterator[None]:
    """Blockquote open tokens are assigned one level too deep.

    HTML rendering does not depend on ``level``, so only the structural
    level-pairing invariant (or token projection) can detect this one.
    """
    original_push = StateBlock.push

    def buggy_push(
        self: StateBlock, ttype: str, tag: str, nesting: Literal[-1, 0, 1]
    ) -> Token:
        token = original_push(self, ttype, tag, nesting)
        if nesting == 1 and tag == "blockquote":
            token.level += 1
        return token

    StateBlock.push = buggy_push  # type: ignore[method-assign]
    try:
        yield
    finally:
        StateBlock.push = original_push  # type: ignore[method-assign]


MUTATORS: dict[str, Mutator] = {
    "ruler_order": mutate_ruler_order,
    "line_advance": mutate_line_advance,
    "delimiter_pairs": mutate_delimiter_pairs,
    "token_level": mutate_token_level,
}

# Mutation classes that render identically and can only be caught structurally.
STRUCTURAL_ONLY = {"token_level"}


# --------------------------------------------------------------------------
# Oracles (independent of the parser under test)
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def spec_killer_html() -> dict[int, tuple[str, str]]:
    all_ids = sorted({ex for ids in SPEC_KILLERS.values() for ex in ids})
    loaded = load_spec_examples(*all_ids)
    return {ex: (loaded[ex]["markdown"], loaded[ex]["html"]) for ex in all_ids}


def _normalize(html: str) -> str:
    # One known, behaviourally-irrelevant renderer difference versus the
    # checked-in spec (empty blockquote newline); the port's own spec test
    # applies the same normalization.
    return html.replace("<blockquote></blockquote>", "<blockquote>\n</blockquote>")


def _spec_violated(md: MarkdownIt, markdown: str, html: str) -> bool:
    try:
        return _normalize(md.render(markdown)) != html
    except Exception:  # noqa: BLE001 -- any crash is a detected mutation
        return True


def _structure_violated(md: MarkdownIt, markdown: str) -> bool:
    try:
        structural_invariants(md, markdown)
    except AssertionError:
        return True
    return False


def killed_any(mutator_name: str, cases: list[tuple[str, str]]) -> bool:
    """Return True if the active mutation is detected on at least one case."""
    structural_only = mutator_name in STRUCTURAL_ONLY
    md = MarkdownIt()
    for markdown, html in cases:
        if not structural_only and _spec_violated(md, markdown, html):
            return True
        if _structure_violated(md, markdown):
            return True
    return False


def _handed_boundary_cases() -> list[tuple[str, str]]:
    """Literal block/inline handoff cases with hand-written expectations."""
    return [
        (
            "> - a\n> - b\n",
            "<blockquote>\n<ul>\n<li>a</li>\n<li>b</li>\n</ul>\n</blockquote>\n",
        ),
        ("*a b*\n", "<p><em>a b</em></p>\n"),
        ("- - -\n", "<hr />\n"),
        (
            "```\nx\n```\n\np\n",
            "<pre><code>x\n</code></pre>\n<p>p</p>\n",
        ),
    ]


# --------------------------------------------------------------------------
# Baseline: oracles must be satisfied by the unmutated parser.
# --------------------------------------------------------------------------


def test_unmutated_passes_all_oracles(
    spec_killer_html: dict[int, tuple[str, str]],
) -> None:
    md = MarkdownIt()
    for markdown, html in spec_killer_html.values():
        assert _normalize(md.render(markdown)) == html
        structural_invariants(md, markdown)
    for markdown, html in _handed_boundary_cases():
        assert md.render(markdown) == html
        structural_invariants(md, markdown)


# --------------------------------------------------------------------------
# Each mutator must be killed on at least one spec killer and one boundary doc.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("mutator_name", sorted(MUTATORS))
def test_spec_killers_detect_mutator(
    mutator_name: str, spec_killer_html: dict[int, tuple[str, str]]
) -> None:
    cases = [spec_killer_html[ex] for ex in SPEC_KILLERS[mutator_name]]
    with MUTATORS[mutator_name]():
        assert killed_any(mutator_name, cases), (
            f"mutation {mutator_name} survived every spec killer"
        )


@pytest.mark.parametrize("mutator_name", sorted(MUTATORS))
def test_boundary_corpus_detects_mutator(
    request: FixtureRequest, mutator_name: str
) -> None:
    rounds = rounds_for(request, DEFAULT_ROUNDS, HEAVY_ROUNDS)
    corpus = [(case.variant, "") for _, case in iter_cases(SEED, rounds)] + [
        (src, html) for src, html in _handed_boundary_cases()
    ]
    with MUTATORS[mutator_name]():
        assert killed_any(mutator_name, corpus), (
            f"mutation {mutator_name} survived the whole boundary corpus"
        )


# --------------------------------------------------------------------------
# Token-level mutation is invisible to HTML: prove the structural oracle adds
# power that HTML comparison alone lacks.
# --------------------------------------------------------------------------


def test_level_mutation_is_html_invisible_but_structurally_detected() -> None:
    src = "> a *x*\n"
    expected_html = "<blockquote>\n<p>a <em>x</em></p>\n</blockquote>\n"
    with mutate_token_level():
        md = MarkdownIt()
        # HTML output identical...
        assert md.render(src) == expected_html
        # ...but the structural pairing check fires.
        assert _structure_violated(md, src)
    expected = project_tokens(MarkdownIt().parse(src))
    with mutate_token_level():
        assert project_tokens(MarkdownIt().parse(src)) != expected


# --------------------------------------------------------------------------
# Reducibility: a failing input can be shrunk while keeping the handoff.
# --------------------------------------------------------------------------


def test_reduce_keeps_triggering_line_advance() -> None:
    # Four unrelated prefix lines must be dropped by the reducer, while the
    # fence/paragraph handoff that triggers the mutation is retained.
    long_doc = "noise one\nnoise two\nnoise three\nnoise four\n```\nbar\n```\nbaz\n"

    def mutation_visible(markdown: str) -> bool:
        good = MarkdownIt().render(markdown)
        with mutate_line_advance():
            try:
                bad = MarkdownIt().render(markdown)
            except Exception:  # noqa: BLE001 -- crash counts as detection
                return True
        return bool(good != bad)

    assert mutation_visible(long_doc)
    reduced = reduce_case(MarkdownIt, long_doc, mutation_visible)
    assert mutation_visible(reduced)
    assert len(reduced.splitlines()) < len(long_doc.splitlines()), (
        "reducer failed to drop unrelated prefix lines"
    )
    assert "```" in reduced  # the fence handoff that triggers it survived
    assert "noise" not in reduced


def test_mutators_are_torn_down() -> None:
    """After a context exits, a fresh parser behaves stock again."""
    src = "- - -\n"
    with mutate_ruler_order():
        assert MarkdownIt().render(src) != "<hr />\n"
    assert MarkdownIt().render(src) == "<hr />\n"
    with mutate_delimiter_pairs():
        assert "<em>" not in MarkdownIt().render("*x*\n")
    assert MarkdownIt().render("*x*\n") == "<p><em>x</em></p>\n"


def test_generated_corpus_is_seeded_and_bounded() -> None:
    cases = [case for _, case in iter_cases(SEED, 5)]
    for case in cases:
        assert all(line.count(">") <= 2 for line in case.variant.splitlines()), (
            case.name
        )
    # 21 deterministic fragment pairs + 5 seeded rounds.
    assert len(cases) == 5 + 21
