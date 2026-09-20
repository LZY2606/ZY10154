"""Injectable implementation mutants for the four named boundary branches.

Each mutant factory returns a fresh, configured :class:`MarkdownIt` instance
that contains exactly one deliberate deviation from the reference behaviour:

``ruler_order``
    The block ruler is rewired so ``paragraph`` runs before ``blockquote``;
    block-quote continuation is then mis-attributed (ordering fault).

``line_advance``
    The heading rule is replaced by one that sets ``state.line`` one past the
    consumed line, dropping the following block (line-advance fault).

``delimiter_pair``
    The inline emphasis post-processor is neutralised so opening and closing
    delimiters are never paired (delimiter-pairing fault).

``token_level``
    ``StateBlock.push`` assigns every opening token a level one too high
    (level-accounting fault).

The test suite treats a mutant as *killed* when at least one structural or
projection predicate fails.  The predicate library never derives expectations
from the mutated parser.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from markdown_it import MarkdownIt, rules_block
from markdown_it.rules_block.state_block import StateBlock

_ORIGINAL_PUSH = StateBlock.push

MUTANT_NAMES: tuple[str, ...] = (
    "ruler_order",
    "line_advance",
    "delimiter_pair",
    "token_level",
)


def make_mutant(name: str, *, preset: str = "commonmark") -> MarkdownIt:
    """Construct a parser instance carrying one named mutant."""
    if name not in MUTANT_NAMES:
        raise KeyError(f"unknown mutant {name!r}; expected one of {MUTANT_NAMES}")
    return _BUILDERS[name](preset)


# ---------------------------------------------------------------------------
# ruler order
# ---------------------------------------------------------------------------


def _mutant_ruler_order(preset: str) -> MarkdownIt:
    md = MarkdownIt(preset)
    rules = md.block.ruler
    # Force paragraph to precede blockquote by replacing blockquote at the
    # paragraph position's *after* slot: simplest faithful swap is moving the
    # raw rule list order.  Reach into the ruler's ordered Rule records.
    records = rules.__rules__
    names = [r.name for r in records]
    qi = names.index("blockquote")
    pi = names.index("paragraph")
    quote_record = records.pop(qi)
    records.insert(pi, quote_record)
    rules.__cache__ = None
    return md


# ---------------------------------------------------------------------------
# line advance
# ---------------------------------------------------------------------------


def _buggy_heading(
    state: StateBlock, startLine: int, endLine: int, silent: bool
) -> bool:
    matched = rules_block.heading(state, startLine, endLine, silent)
    if matched:
        # Fault: a heading must consume exactly its own line.  Over-advancing
        # skips the following blank line and swallows the next non-empty block
        # (or, without a separating blank line, the immediately next line).
        state.line = min(endLine, startLine + 3)
    return matched


def _mutant_line_advance(preset: str) -> MarkdownIt:
    md = MarkdownIt(preset)
    md.block.ruler.at("heading", _buggy_heading)
    return md


# ---------------------------------------------------------------------------
# delimiter pairing
# ---------------------------------------------------------------------------


def _mutant_delimiter_pair(preset: str) -> MarkdownIt:
    md = MarkdownIt(preset)

    def _noop_emphasis(state: Any) -> None:
        # Fault: skip emphasis post-processing entirely, so paired '*'/'_'
        # delimiters stay as literal text instead of opening/closing emphasis.
        return None

    md.inline.ruler2.at("emphasis", _noop_emphasis)
    return md


# ---------------------------------------------------------------------------
# token level
# ---------------------------------------------------------------------------


def push_too_high(
    self: StateBlock, ttype: str, tag: str, nesting: Literal[-1, 0, 1]
) -> Any:
    """Faulty ``StateBlock.push``: opening tokens report level + 1.

    Tests apply this with ``monkeypatch.setattr`` so the class is restored
    automatically and never leaks across documents or instances.
    """
    token = _ORIGINAL_PUSH(self, ttype, tag, nesting)
    if nesting == 1:
        token.level += 1
    return token


def _mutant_token_level(preset: str) -> MarkdownIt:
    # The parser itself is pristine; the level fault is enabled by the test via
    # ``enable_token_level_fault`` (monkeypatch), keeping class state isolated.
    return MarkdownIt(preset)


def enable_token_level_fault(monkeypatch: Any) -> None:
    """Enable the level fault for the duration of one pytest test."""
    monkeypatch.setattr(StateBlock, "push", push_too_high)


def restore_token_level(md: MarkdownIt | None = None) -> None:
    """No-op kept for API symmetry; restoration is handled by monkeypatch."""
    return


_BUILDERS: dict[str, Callable[[str], MarkdownIt]] = {
    "ruler_order": _mutant_ruler_order,
    "line_advance": _mutant_line_advance,
    "delimiter_pair": _mutant_delimiter_pair,
    "token_level": _mutant_token_level,
}
