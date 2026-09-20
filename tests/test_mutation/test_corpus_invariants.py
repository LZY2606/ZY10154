"""Structural token invariants and safe/unsafe whitespace rewrites."""

from __future__ import annotations

import pytest

from markdown_it import MarkdownIt

from . import corpus
from .conftest import heavy_rounds
from .oracle import (
    InvariantError,
    check_stream_invariants,
    render_projection,
)


def _documents():
    return corpus.short_documents()


def _all_safe_pairs():
    pairs = []
    for doc_idx, doc in enumerate(_documents()):
        for transform in doc.safe_transforms():
            pairs.append((doc_idx, transform))
    return pairs


def test_corpus_contains_nested_boundaries():
    """The fixed short corpus must include list/quote block/inline crossings."""
    docs = _documents()
    assert any(doc.nested for doc in docs)
    kinds = {block.kind for doc in docs for block in doc.blocks}
    # Every fragment class the task calls out is represented.
    assert {
        "list",
        "blockquote",
        "fence",
        "indented_code",
        "html_block",
        "paragraph",
        "reference",
    } <= kinds


def _fingerprint(
    doc: corpus.Document,
) -> tuple[str, tuple[corpus.Block, ...], tuple[tuple[str, object, str], ...]]:
    return (
        doc.source,
        doc.blocks,
        tuple((t.name, t.safety, t.reason) for t in doc.transforms),
    )


def test_corpus_is_deterministic():
    """Two generations from the fixed seed yield identical sources/metadata."""
    a = [_fingerprint(d) for d in corpus.short_documents()]
    b = [_fingerprint(d) for d in corpus.short_documents()]
    assert a == b


@pytest.mark.parametrize("doc_idx", range(len(corpus.short_documents())))
def test_baseline_stream_invariants(doc_idx):
    """Every baseline document yields a structurally valid token stream."""
    md = MarkdownIt("commonmark")
    source = _documents()[doc_idx].source
    check_stream_invariants(md.parse(source), source=source)


@pytest.mark.parametrize("doc_idx,transform", _all_safe_pairs())
def test_safe_transforms_preserve_projection_and_html(doc_idx, transform):
    """Spec-safe rewrites keep the token projection and rendered HTML equal.

    The projection ignores ``map`` (which legitimately shifts) but retains
    type, nesting, level, tag, content and recursive children, so a mutation
    in rule order, line advance, delimiter pairing or level accounting breaks
    this assertion even though no line numbers are compared.
    """
    md = MarkdownIt("commonmark")
    doc = _documents()[doc_idx]
    variant = transform.apply(doc.source)

    base_projection, base_html = render_projection(md, doc.source)
    variant_projection, variant_html = render_projection(md, variant)

    assert variant_html == base_html, transform.reason
    assert variant_projection == base_projection, transform.reason
    # The rewritten stream must also satisfy the structural invariants.
    check_stream_invariants(md.parse(variant), source=variant)


@pytest.mark.parametrize("name,base,variant,reason", corpus.unsafe_counterexamples())
def test_unsafe_counterexamples_differ(name, base, variant, reason):
    """Paired unsafe rewrites MUST change HTML (oracle does not over-accept)."""
    md = MarkdownIt("commonmark")
    assert md.render(base) != md.render(variant), f"{name}: {reason}"
    # Both sides still have to be well-formed token streams.
    check_stream_invariants(md.parse(base), source=base)
    check_stream_invariants(md.parse(variant), source=variant)


def test_invariant_detects_unbalanced_close():
    """The structural oracle is not vacuous: it rejects a broken stream."""
    from markdown_it.token import Token

    broken = [
        Token("paragraph_open", "p", 1, level=0),
        Token("text", "", 0, level=1, content="x"),
        Token("blockquote_close", "blockquote", -1, level=0),
    ]
    with pytest.raises(InvariantError):
        check_stream_invariants(broken, source="synthetic")


def test_invariant_detects_level_skip():
    from markdown_it.token import Token

    broken = [
        Token("bullet_list_open", "ul", 1, level=0),
        # level 2 while the running depth is 1
        Token("list_item_open", "li", 1, level=2),
        Token("list_item_close", "li", -1, level=1),
        Token("bullet_list_close", "ul", -1, level=0),
    ]
    with pytest.raises(InvariantError):
        check_stream_invariants(broken, source="synthetic")


def test_heavy_rounds_constant_is_small_by_default(monkeypatch):
    """Without the opt-in env var the suite must run the short set."""
    monkeypatch.delenv("MDIT_MUTATION_HEAVY", raising=False)
    monkeypatch.delenv("MDIT_MUTATION_ROUNDS", raising=False)
    assert heavy_rounds() <= 5
