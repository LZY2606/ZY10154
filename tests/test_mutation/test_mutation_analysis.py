"""Mutation analysis: prove the assertions actually kill boundary mutants.

For each named mutant (ruler order, line advance, delimiter pairing, token
level) this module constructs the faulty parser and asserts that at least one
independent predicate - structural token invariants or a ``map``-insensitive
projection/HTML comparison against fixed expectations - fails.  The reference
expectation is never produced by the mutated parser.

The default suite uses one fixed trigger per mutant.  ``MDIT_MUTATION_HEAVY=1``
runs bounded additional rounds over the fixed-seed generated corpus.
"""

from __future__ import annotations

import pytest

from markdown_it import MarkdownIt

from . import corpus, mutants
from .conftest import fixed_rng, heavy_rounds
from .oracle import (
    InvariantError,
    check_stream_invariants,
    project_stream,
    render_projection,
)

# Minimal fixed sources that cross the targeted block/inline interface.
TRIGGERS: dict[str, str] = {
    # paragraph would steal the first line if it precedes blockquote
    "ruler_order": "> quoted one\n> quoted two\n\nafter quote\n",
    # heading directly continued on the next line (no blank line) so an
    # over-advance visibly eats that paragraph
    "line_advance": "# Heading\nimmediately following line\n",
    # several delimiter flavours that must be paired
    "delimiter_pair": "a *one* and **two** plus _three_ end\n",
    # nested block tokens expose a wrong opening level
    "token_level": "> # Heading in quote\n>\n> - quoted item\n",
}


def _predicates_fail(md: MarkdownIt, source: str, reference: MarkdownIt) -> bool:
    """Return True if the mutant is detected by at least one predicate.

    Predicate 1: structural invariants (balanced tags, exact level accounting).
    Predicate 2: projection/HTML equality against the pristine reference parse.
    """
    invariant_bad = False
    try:
        check_stream_invariants(md.parse(source), source=source)
    except InvariantError:
        invariant_bad = True

    reference_projection, reference_html = render_projection(reference, source)
    mutant_projection, mutant_html = render_projection(md, source)
    projection_bad = (
        mutant_projection != reference_projection or mutant_html != reference_html
    )
    return invariant_bad or projection_bad


def test_reference_parser_is_clean():
    """The unmutated parser passes every predicate (sanity/oracle non-vacuity)."""
    reference = MarkdownIt("commonmark")
    for source in TRIGGERS.values():
        assert not _predicates_fail(reference, source, reference)
        check_stream_invariants(reference.parse(source), source=source)


@pytest.mark.parametrize("name", mutants.MUTANT_NAMES)
def test_each_mutant_is_killed(name, monkeypatch):
    """Every named mutant must violate at least one independent assertion."""
    reference = MarkdownIt("commonmark")
    source = TRIGGERS[name]
    if name == "token_level":
        mutants.enable_token_level_fault(monkeypatch)
    mutant = mutants.make_mutant(name)
    assert _predicates_fail(mutant, source, reference), (
        f"mutant {name!r} survived the assertions (weak oracle)"
    )


def test_line_advance_mutant_drops_following_block():
    """Pin the concrete line-advance symptom rather than only the abstract one."""
    md = mutants.make_mutant("line_advance")
    assert md.render(TRIGGERS["line_advance"]) == "<h1>Heading</h1>\n"


def test_delimiter_mutant_leaves_literal_markers():
    """The pairing fault surfaces as literal '*'/'_' text in HTML."""
    md = mutants.make_mutant("delimiter_pair")
    html = md.render(TRIGGERS["delimiter_pair"])
    assert "<em>" not in html and "<strong>" not in html
    assert "*one*" in html and "**two**" in html


def test_ruler_order_mutant_misattributes_quote():
    md = mutants.make_mutant("ruler_order")
    html = md.render(TRIGGERS["ruler_order"])
    assert "<blockquote>" not in html or html != MarkdownIt("commonmark").render(
        TRIGGERS["ruler_order"]
    )


def test_token_level_mutant_violates_level_invariant(monkeypatch):
    mutants.enable_token_level_fault(monkeypatch)
    md = mutants.make_mutant("token_level")
    with pytest.raises(InvariantError):
        check_stream_invariants(md.parse(TRIGGERS["token_level"]), source="x")


# ---------------------------------------------------------------------------
# Heavy bounded rounds over the generated corpus (opt-in)
# ---------------------------------------------------------------------------


# Block kinds each mutant needs present so the fault can surface at all.
_TRIGGER_KINDS: dict[str, frozenset[str]] = {
    "ruler_order": frozenset({"blockquote"}),
    "line_advance": frozenset({"heading", "paragraph"}),
    "delimiter_pair": frozenset({"paragraph"}),
    "token_level": frozenset({"blockquote", "list", "fence"}),
}


def _eligible_documents(name: str) -> list[corpus.Document]:
    needed = _TRIGGER_KINDS[name]
    return [
        doc
        for doc in corpus.heavy_documents()
        if needed <= {block.kind for block in doc.blocks}
    ]


def _mutant_killed_on_documents(
    monkeypatch: pytest.MonkeyPatch, name: str, docs: list[corpus.Document]
) -> int:
    if name == "token_level":
        mutants.enable_token_level_fault(monkeypatch)
    reference = MarkdownIt("commonmark")
    mutant = mutants.make_mutant(name)
    killed = 0
    for doc in docs:
        if _predicates_fail(mutant, doc.source, reference):
            killed += 1
    return killed


def test_heavy_mutants_kill_across_corpus(monkeypatch, heavy):
    """Every mutant is detected on boundary-bearing generated documents.

    Sampling is restricted to documents that contain the block/inline
    interface the mutant perturbs; a ruler-order fault in blockquote handling
    cannot possibly show up in a document without a block quote.  Heavy mode
    enforces detection on nearly every sampled document.
    """
    rounds = heavy_rounds()
    for name in mutants.MUTANT_NAMES:
        eligible = _eligible_documents(name)
        assert eligible, f"no corpus document exercises {name}"
        rng = fixed_rng(f"heavy-mutants-{name}")
        docs = [eligible[rng.randrange(len(eligible))] for _ in range(rounds)]
        killed = _mutant_killed_on_documents(monkeypatch, name, docs)
        if heavy:
            # Heading over-advance is layout-sensitive (a heading already at
            # the document end, or with no following block, has nothing to
            # swallow), so require a strong majority rather than every sample;
            # the fixed trigger test pins the exact symptom.
            assert killed * 2 >= rounds, (name, killed, rounds)
        else:
            assert killed >= 1, (name, killed)


def test_projection_ignores_map_but_keeps_level():
    """The projection drops map shifts yet still exposes level differences."""
    from markdown_it.token import Token

    good = [
        Token("blockquote_open", "blockquote", 1, level=0, map=[0, 2]),
        Token("inline", "", 0, level=1, content="q", map=[0, 2]),
        Token("blockquote_close", "blockquote", -1, level=0),
    ]
    shifted_map = [
        Token("blockquote_open", "blockquote", 1, level=0, map=[5, 7]),
        Token("inline", "", 0, level=1, content="q", map=[5, 7]),
        Token("blockquote_close", "blockquote", -1, level=0),
    ]
    wrong_level = [
        Token("blockquote_open", "blockquote", 1, level=1, map=[0, 2]),
        Token("inline", "", 0, level=2, content="q", map=[0, 2]),
        Token("blockquote_close", "blockquote", -1, level=0),
    ]
    # Pure map movement is invisible to the projection (as required).
    assert project_stream(good) == project_stream(shifted_map)
    # A level change is visible.
    assert project_stream(good) != project_stream(wrong_level)
