"""Independent oracles and token projections for the mutation suite.

Nothing in this module re-parses the same source with the parser under test to
manufacture an expected value.  Expected values come from one of:

* the vendored CommonMark fixture (``spec_examples``), which is an external,
  fixed oracle shipped in the repository;
* structural invariants that hold for *any* conforming token stream
  (balanced open/close tags, nesting/level consistency, inline containment);
* hand-written HTML literals.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

from markdown_it.token import Token

_SPEC_JSON = Path(__file__).resolve().parents[1] / "test_cmark_spec" / "commonmark.json"

# Token fields the semantic projection preserves.  ``attrs`` and ``markup`` are
# intentionally excluded: attrs are tested separately against the spec HTML and
# markup can vary (``-`` vs ``*``) without changing the rendered structure.
_PROJECTED_FIELDS: tuple[str, ...] = (
    "type",
    "nesting",
    "level",
    "tag",
    "content",
    "hidden",
    "block",
)


def project_token(token: Token) -> dict[str, Any]:
    """Project a token to its spec-stable semantic shape.

    ``map`` is dropped (it is allowed to shift under whitespace rewrites) while
    ``type``, ``nesting``, ``level``, ``tag``, ``content`` and the recursive
    ``children`` projection are retained.
    """
    projected: dict[str, Any] = {
        name: getattr(token, name) for name in _PROJECTED_FIELDS
    }
    if token.children:
        projected["children"] = [project_token(child) for child in token.children]
    else:
        projected["children"] = []
    return projected


def project_stream(tokens: list[Token]) -> list[dict[str, Any]]:
    return [project_token(token) for token in tokens]


def render_projection(md: Any, source: str) -> tuple[list[dict[str, Any]], str]:
    """Return (token projection, rendered HTML) for one parse.

    A fresh parse is used for tokens and HTML so a rendering rule that mutates
    tokens can never be compared against a contaminated token stream.
    """
    tokens = md.parse(source)
    projection = project_stream(tokens)
    html = md.render(source)
    return projection, html


# ---------------------------------------------------------------------------
# Structural invariants (must hold for every conforming parse)
# ---------------------------------------------------------------------------


class InvariantError(AssertionError):
    """Raised when a token stream violates a parser-independent invariant."""


def check_stream_invariants(tokens: list[Token], *, source: str) -> None:
    """Validate token-stream invariants that do not depend on a second parse.

    * every ``*_open`` is matched by a same-tag ``*_close`` in LIFO order;
    * ``nesting`` is +1 / 0 / -1 for open / self-closing / close;
    * the running nesting depth never goes negative and ends at zero;
    * ``token.level`` equals the running depth at the point the token opens;
    * inline tokens only appear inside a block ``inline`` container.
    """
    stack: list[tuple[str, str]] = []
    depth = 0
    for token in tokens:
        if token.nesting == 1:
            if not token.type.endswith("_open"):
                raise InvariantError(
                    f"{token.type!r} has nesting=1 but is not an *_open token"
                )
            if token.level != depth:
                raise InvariantError(
                    f"{token.type!r} level {token.level} != running depth {depth}"
                )
            stack.append((token.type[:-5], token.tag))
            depth += 1
        elif token.nesting == -1:
            if not token.type.endswith("_close"):
                raise InvariantError(
                    f"{token.type!r} has nesting=-1 but is not a *_close token"
                )
            depth -= 1
            if depth < 0:
                raise InvariantError(f"unbalanced close {token.type!r} in {source!r}")
            open_type, open_tag = stack.pop()
            if open_type != token.type[:-6] or open_tag != token.tag:
                raise InvariantError(
                    f"mismatched close {token.type!r}/{token.tag!r} "
                    f"for open {open_type}_open/{open_tag!r}"
                )
            if token.level != depth:
                raise InvariantError(
                    f"{token.type!r} level {token.level} != depth after close {depth}"
                )
        else:
            if token.type.endswith(("_open", "_close")):
                raise InvariantError(f"{token.type!r} must not have nesting=0")
            if token.level != depth:
                raise InvariantError(
                    f"{token.type!r} level {token.level} != running depth {depth}"
                )
        if token.children and token.type != "inline":
            raise InvariantError(
                f"only inline containers may carry children, got {token.type!r}"
            )
        if token.type == "inline":
            _check_inline_children(token.children or [], source)
    if depth != 0 or stack:
        raise InvariantError(f"unclosed tokens {stack} at end of stream for {source!r}")


def _check_inline_children(children: list[Token], source: str) -> None:
    stack: list[tuple[str, str]] = []
    depth = 0
    for token in children:
        if token.nesting == 1:
            if token.level != depth:
                raise InvariantError(
                    f"inline {token.type!r} level {token.level} != depth {depth}"
                )
            stack.append((token.type[:-5], token.tag))
            depth += 1
        elif token.nesting == -1:
            depth -= 1
            if depth < 0:
                raise InvariantError(f"inline unbalanced close {token.type!r}")
            open_type, open_tag = stack.pop()
            if open_type != token.type[:-6] or open_tag != token.tag:
                raise InvariantError(
                    f"inline mismatch close {token.type!r} for {open_type}_open"
                )
        else:
            if token.level != depth:
                raise InvariantError(
                    f"inline {token.type!r} level {token.level} != depth {depth}"
                )
            if token.children:
                raise InvariantError("inline children cannot nest their own children")
    if depth != 0 or stack:
        raise InvariantError(f"inline unclosed pairs {stack} for {source!r}")


# ---------------------------------------------------------------------------
# Vendored CommonMark fixture (external fixed oracle)
# ---------------------------------------------------------------------------


def spec_examples() -> list[dict[str, Any]]:
    """Load the vendored CommonMark examples as (markdown -> expected html)."""
    return cast(list[dict[str, Any]], json.loads(_SPEC_JSON.read_text()))


def spec_expected(example_no: int) -> tuple[str, str]:
    """Return (markdown, html) for one CommonMark example number."""
    for entry in spec_examples():
        if entry["example"] == example_no:
            return entry["markdown"], entry["html"]
    raise KeyError(f"CommonMark example {example_no} not found")
