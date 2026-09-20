"""The failure reducer shrinks input while retaining the boundary trigger."""

from __future__ import annotations

from markdown_it import MarkdownIt

from . import corpus, mutants
from .oracle import check_stream_invariants, project_stream
from .reducer import reduce_source


def test_reducer_shrinks_but_keeps_failure():
    """The delimiter-pair fault still reproduces on the reduced document."""
    reference = MarkdownIt("commonmark")
    mutant = mutants.make_mutant("delimiter_pair")

    # Build a deliberately verbose failing document.
    doc = (
        "noise paragraph one\n\n"
        "> a quote that stays\n>\n> - quoted item\n\n"
        "noise paragraph two\n\n"
        "trigger *emphasis* here\n\n"
        "trailing paragraph\n"
    )

    def fails(src: str) -> bool:
        return project_stream(mutant.parse(src)) != project_stream(reference.parse(src))

    assert fails(doc)
    reduced = reduce_source(doc, fails)
    assert fails(reduced)
    assert len(reduced) < len(doc)
    # The block that actually carries the delimiter trigger is retained.
    assert "*emphasis*" in reduced


def test_reducer_preserves_block_inline_boundary_kind():
    """Dropping blocks must not delete the last quote/list/fence boundary."""
    # Pick a nested document so a boundary-carrying block exists.
    nested = next(d for d in corpus.short_documents() if d.nested)
    boundary_kinds = {"fence", "list", "blockquote", "indented_code"}
    present = {b.kind for b in nested.blocks} & boundary_kinds
    kinds = [b.kind for b in nested.blocks]

    from .reducer import _kind_of

    # Predicate that "fails" for everything containing a boundary block, so the
    # reducer is free to shrink but must keep one boundary carrier.
    def still_nested(src: str) -> bool:
        surviving = {_kind_of(b) for b in src.split("\n\n") if b.strip()}
        return bool(surviving & boundary_kinds)

    reduced = reduce_source(nested.source, still_nested, kinds=kinds)
    assert still_nested(reduced)
    assert len(reduced) <= len(nested.source)
    assert present  # sanity: the chosen document really had a boundary block


def test_reducer_returns_input_when_predicate_never_fails():
    """If nothing fails there is nothing to reduce; input is returned as-is."""
    src = "# H\n\np\n"
    assert reduce_source(src, lambda s: False) == src


def test_reduced_delimiter_case_still_structurally_parseable():
    """The shrunken failing input still parses without raising."""
    reference = MarkdownIt("commonmark")
    mutant = mutants.make_mutant("delimiter_pair")
    doc = "filler line\n\nkeep *x* marker\n\nmore filler\n"

    def fails(src: str) -> bool:
        return bool(mutant.render(src) != reference.render(src))

    reduced = reduce_source(doc, fails)
    check_stream_invariants(mutant.parse(reduced), source=reduced)
    assert reduced.strip()
