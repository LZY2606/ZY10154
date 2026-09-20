"""Plugin matrix fixtures: two non-commuting block rules plus a render rule.

The rules are deliberately tiny and free of parser internals so that only the
*ruler ordering* and the renderer dispatch are under test:

* ``alpha_rule`` recognises a block beginning with ``@a`` and emits a fenced
  ``code_block`` carrying marker ``ALPHA``;
* ``beta_rule`` recognises a block beginning with ``@b`` (``@ab`` also starts
  with ``@a``) and emits one carrying marker ``BETA``.

Because ``@ab`` is matched by both, registering alpha-before-beta gives a
different result from beta-before-alpha: the two plugins do not commute.
"""

from __future__ import annotations

from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

ALPHA_PREFIX = "@a"
BETA_PREFIX = "@ab"
SHARED_LINE = "@ab shared"


def alpha_rule(state: Any, startLine: int, endLine: int, silent: bool) -> bool:
    """Consume a single block line beginning with ``@a``."""
    line_text = state.getLines(startLine, startLine + 1, 0, False)
    if not line_text.startswith(ALPHA_PREFIX):
        return False
    if not silent:
        token = state.push("alpha_block", "code", 0)
        token.content = line_text.rstrip("\n")
        token.block = True
        token.map = [startLine, startLine + 1]
    state.line = startLine + 1
    return True


def beta_rule(state: Any, startLine: int, endLine: int, silent: bool) -> bool:
    """Consume a single block line beginning with ``@ab``.

    This is a strict prefix of :data:`ALPHA_PREFIX`'s match, so it must be
    ordered before alpha to ever win the shared input.
    """
    line_text = state.getLines(startLine, startLine + 1, 0, False)
    if not line_text.startswith(BETA_PREFIX):
        return False
    if not silent:
        token = state.push("beta_block", "code", 0)
        token.content = line_text.rstrip("\n")
        token.block = True
        token.map = [startLine, startLine + 1]
    state.line = startLine + 1
    return True


def install_alpha(md: MarkdownIt) -> None:
    md.block.ruler.before("paragraph", "alpha_block", alpha_rule)


def install_beta(md: MarkdownIt) -> None:
    md.block.ruler.before("paragraph", "beta_block", beta_rule)


def install_alpha_before_beta(md: MarkdownIt) -> None:
    """Ruler order is alpha then beta, so alpha wins the shared input."""
    md.block.ruler.before("paragraph", "beta_block", beta_rule)
    md.block.ruler.before("beta_block", "alpha_block", alpha_rule)


def install_beta_before_alpha(md: MarkdownIt) -> None:
    """Ruler order is beta then alpha (the non-commuting arrangement)."""
    md.block.ruler.before("paragraph", "alpha_block", alpha_rule)
    md.block.ruler.before("alpha_block", "beta_block", beta_rule)


def alpha_renderer(
    self: Any, tokens: list[Token], idx: int, options: Any, env: Any
) -> str:
    marker = "ALPHA-EMITTED" if tokens[idx].type == "alpha_block" else "BETA-EMITTED"
    return f'<div class="{marker}">{tokens[idx].content}</div>\n'


def install_render_override(md: MarkdownIt) -> None:
    """Render both custom blocks through one explicit override."""
    md.add_render_rule("alpha_block", alpha_renderer)
    md.add_render_rule("beta_block", alpha_renderer)


# A rule that deliberately raises, used to prove state/env isolation on error.
def exploding_rule(state: Any, startLine: int, endLine: int, silent: bool) -> bool:
    line_text = state.getLines(startLine, startLine + 1, 0, False)
    if line_text.startswith("@boom"):
        raise RuntimeError("intentional rule failure")
    return False


def install_exploding(md: MarkdownIt) -> None:
    md.block.ruler.before("paragraph", "exploding_block", exploding_rule)
