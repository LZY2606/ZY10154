"""Negative controls: boundary transforms that *must* change semantics.

Each pair is one step away from a safe-looking whitespace transform (four
spaces vs three, tabs at different columns, a blank line inserted, an extra
delimiter run).  If the safe-variant tests ever accepted any of these as
equal, the projection would be too coarse -- these cases make that failure
loud.
"""

from __future__ import annotations

import pytest

from markdown_it import MarkdownIt

from ._generator import UNSAFE_PAIRS, project_tokens, semantic_projection


@pytest.mark.parametrize("name,base,variant,in_base,in_variant", UNSAFE_PAIRS)
def test_unsafe_pair_changes_html(
    name: str,
    base: str,
    variant: str,
    in_base: str | None,
    in_variant: str | None,
) -> None:
    md = MarkdownIt()
    base_html = md.render(base)
    variant_html = md.render(variant)
    assert base_html != variant_html, (
        f"{name}: real semantic difference was erased:\n"
        f"{base!r} -> {base_html!r}\n{variant!r}"
    )
    if in_base is not None:
        assert in_base in base_html
        assert in_base not in variant_html
    if in_variant is not None:
        assert in_variant in variant_html
        assert in_variant not in base_html


@pytest.mark.parametrize("name,base,variant,_in_base,_in_variant", UNSAFE_PAIRS)
def test_unsafe_pair_changes_projection(
    name: str,
    base: str,
    variant: str,
    _in_base: str | None,
    _in_variant: str | None,
) -> None:
    """At least one of the two projections must detect every boundary pair."""
    md = MarkdownIt()
    full_diff = project_tokens(md.parse(base)) != project_tokens(md.parse(variant))
    semantic_diff = semantic_projection(md.parse(base)) != semantic_projection(
        md.parse(variant)
    )
    assert full_diff or semantic_diff, (
        f"{name}: neither projection detects the boundary difference: {base!r}"
    )
