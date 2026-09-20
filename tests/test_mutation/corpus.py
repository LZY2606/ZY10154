"""Syntax-aware corpus generator for block/inline boundary testing.

The corpus is assembled from a small, deliberately restricted vocabulary of
Markdown fragments that exercise the hand-off points between the block and
inline parsers: list/quote indentation, lazy continuation, fences, reference
definitions, HTML blocks, emphasis/link delimiter pairing, code spans and
entities.

Every generated document carries an explicit list of *transforms*.  A
transform is a whitespace-only rewrite together with the CommonMark reason it
is either safe (semantics must be preserved) or unsafe (the boundary genuinely
moves).  Expected output is never manufactured by re-running the parser under
test; the safety classification is hand encoded from the CommonMark rules and
the curated unsafe pairs are mirrored by explicit counterexamples.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
import random

# Fixed seed: reproducibility is the whole point.
SEED = 20240517

# Bounded nesting keeps documents small and debuggable while still crossing the
# block/inline interface inside lists and block quotes.
MAX_NESTING = 3
SHORT_DOCS = 24
HEAVY_DOCS = 200

# Neighbour pairs for which inserting an *extra* blank line at an already
# blank-line-separated gap genuinely changes the token/HTML projection.
#
# For every other pair reachable from this vocabulary the extra blank line
# falls between two blocks that CommonMark already keeps apart, so it adds no
# tokens.  The single exception is two adjacent indented code blocks: CommonMark
# merges them into one code block and counts the blank line as literal content,
# so adding another blank line changes ``code_block.content``.  This is the
# spec rule (indented code blocks), not an empirical guess; the curated
# ``unsafe_counterexamples`` pin it and the other boundary classes (four-space
# indent, tabs, quote/list continuation, delimiter runs) directly.
_UNSAFE_EXTRA_BLANK: frozenset[tuple[str, str]] = frozenset(
    {("indented_code", "indented_code")}
)


class Safety(str, Enum):
    SAFE = "safe"
    UNSAFE = "unsafe"


@dataclass(frozen=True)
class Transform:
    """A single whitespace rewrite of a document.

    :param name: stable identifier used in test ids and mutation reports.
    :param apply: returns the rewritten source.
    :param safety: whether the rewrite is required to preserve semantics.
    :param reason: CommonMark rule backing the classification.
    """

    name: str
    apply: Callable[[str], str]
    safety: Safety
    reason: str


@dataclass(frozen=True)
class Block:
    """One assembled block: its literal source and its structural kind."""

    kind: str
    text: str


@dataclass(frozen=True)
class Document:
    """A generated Markdown document and the transforms that apply to it."""

    source: str
    blocks: tuple[Block, ...]
    transforms: tuple[Transform, ...]
    nested: bool

    def safe_transforms(self) -> tuple[Transform, ...]:
        return tuple(t for t in self.transforms if t.safety is Safety.SAFE)

    def unsafe_transforms(self) -> tuple[Transform, ...]:
        return tuple(t for t in self.transforms if t.safety is Safety.UNSAFE)


# ---------------------------------------------------------------------------
# Restricted fragment vocabulary
# ---------------------------------------------------------------------------

# Inline text deliberately mixes the terminator characters so the inline ruler
# has to dispatch on emphasis, links, code spans and entities in one pass.
_INLINE_CHOICES: tuple[str, ...] = (
    "plain text",
    "*emphasis* and _more_",
    "**strong** then *em*",
    "a `code span` end",
    "``double ` backtick``",
    "[full](/url 'title') link",
    "[ref][r] usage",
    "entity &amp; and &#65;",
    "mix **b** [i](/x) `c` &copy;",
)


def _paragraph(rng: random.Random, depth: int) -> Block:
    first = rng.choice(_INLINE_CHOICES)
    second = rng.choice(("lazy continuation line", "another line *em*"))
    return Block("paragraph", f"{first}\n{second}")


def _heading(rng: random.Random, depth: int) -> Block:
    level = rng.randint(1, 3)
    return Block("heading", "#" * level + " " + rng.choice(_INLINE_CHOICES))


def _fence(rng: random.Random, depth: int) -> Block:
    info = rng.choice(("", "py", "python"))
    body = rng.choice(("x = 1\nprint(x)", "line one\nline two", "    kept indent"))
    return Block("fence", f"```{info}\n{body}\n```")


def _indented_code(rng: random.Random, depth: int) -> Block:
    return Block("indented_code", "    code line\n    second line")


def _html_block(rng: random.Random, depth: int) -> Block:
    return Block(
        "html_block",
        rng.choice(
            (
                "<div>\nraw html\n</div>",
                "<!-- comment\nspanning lines -->",
                "<table>\n<tr><td>x</td></tr>\n</table>",
            )
        ),
    )


def _reference(rng: random.Random, depth: int) -> Block:
    return Block(
        "reference",
        rng.choice(
            (
                '[r]: /url "title"',
                "[r]: /r",
                "[ref two]: https://example.com/a",
            )
        ),
    )


def _list(rng: random.Random, depth: int) -> Block:
    nested = depth < MAX_NESTING and rng.random() < 0.5
    marker = rng.choice(("-", "*", "1."))
    lines = [f"{marker} first item", "continuation of first"]
    if nested:
        inner_marker = rng.choice(("-", "1."))
        lines += [
            f"  {inner_marker} nested item",
            "    nested continuation",
        ]
    lines.append(f"{rng.choice(('-', '1.'))} second item")
    return Block("list", "\n".join(lines))


def _quote(rng: random.Random, depth: int) -> Block:
    # A nested quote/list/fence is the busiest block/inline hand-off here.
    nested = depth < MAX_NESTING and rng.choice((True, False))
    if nested:
        inner = rng.choice(("> > deep", "> - quoted item", "> ```\n> qcode\n> ```"))
        body = "> quoted line\n> *em* continuation\n>\n" + inner
    else:
        body = "> quoted line\n> *em* continuation\n> lazy?"
    return Block("blockquote", body)


_BUILDERS: tuple[Callable[[random.Random, int], Block], ...] = (
    _paragraph,
    _heading,
    _fence,
    _indented_code,
    _html_block,
    _reference,
    _list,
    _quote,
)


def _build_block(rng: random.Random, depth: int) -> Block:
    return rng.choice(_BUILDERS)(rng, depth + 1)


# ---------------------------------------------------------------------------
# Transform catalogue
# ---------------------------------------------------------------------------


def _global_transforms() -> tuple[Transform, ...]:
    return (
        Transform(
            "crlf",
            lambda s: s.replace("\n", "\r\n"),
            Safety.SAFE,
            "CRLF and CR are normalized to LF before parsing (spec: line endings).",
        ),
        Transform(
            "strip_final_newline",
            lambda s: s.removesuffix("\n"),
            Safety.SAFE,
            "A final line ending is optional and does not change block structure.",
        ),
        Transform(
            "add_trailing_blank_line",
            lambda s: s + "\n",
            Safety.SAFE,
            "A trailing blank line after the last block produces no tokens.",
        ),
    )


def _gap_transforms(blocks: tuple[Block, ...]) -> tuple[Transform, ...]:
    """Extra-blank-line rewrites at each inter-block gap."""
    transforms: list[Transform] = []
    # Recompute the exact insertion offset for each "\n\n" join.
    boundaries: list[tuple[int, str, str]] = []
    pos = 0
    for idx, block in enumerate(blocks[:-1]):
        pos += len(block.text)
        # Insert immediately after the first newline of the joining "\n\n",
        # adding exactly one extra blank line at that gap.
        boundaries.append((pos + 1, block.kind, blocks[idx + 1].kind))
        pos += 2
    for idx, (at, left, right) in enumerate(boundaries):
        captured_at = at

        def _insert(src: str, at: int = captured_at) -> str:
            return src[:at] + "\n" + src[at:]

        unsafe = (left, right) in _UNSAFE_EXTRA_BLANK
        transforms.append(
            Transform(
                f"extra_blank_gap{idx}_{left}__{right}",
                _insert,
                Safety.UNSAFE if unsafe else Safety.SAFE,
                (
                    "Adjacent indented code blocks merge; the blank line is "
                    "literal code_block content."
                    if unsafe
                    else "The gap already separates two terminable blocks, so an "
                    "additional blank line yields no new tokens."
                ),
            )
        )
    return tuple(transforms)


def unsafe_counterexamples() -> tuple[tuple[str, str, str, str], ...]:
    """Paired (name, baseline, variant, reason) genuinely-unsafe rewrites.

    These fixed pairs pin the boundary classes a careless "whitespace never
    matters" oracle would erase: four-space indent, tabs, blank lines inside a
    quote/list, hard breaks and delimiter/backtick runs.  Each pair MUST render
    differently and the tests assert exactly that.
    """

    return (
        (
            "adjacent_indented_code",
            "    first\n\n    second\n",
            "    first\n\n\n    second\n",
            (
                "Two adjacent indented code blocks merge; an extra blank line "
                "is literal content of the single code block."
            ),
        ),
        (
            "four_space_indent",
            "para\n\ncode\n",
            "para\n\n    code\n",
            "Four leading spaces promote the line to an indented code block.",
        ),
        (
            "tab_only_line_loosens_list",
            "- a\n- b\n",
            "- a\n\t\n- b\n",
            (
                "A tab-only line is a blank line (CommonMark blank-line rule), "
                "so it loosens the list; an empty line without the tab keeps "
                "it tight."
            ),
        ),
        (
            "blank_closes_quote",
            "> a\nb\n",
            "> a\n\nb\n",
            "The blank line ends the lazy continuation, so b leaves the quote.",
        ),
        (
            "blank_loosens_list",
            "- a\n- b\n",
            "- a\n\n- b\n",
            "A blank line between items makes the list loose (paragraph tokens).",
        ),
        (
            "blank_splits_quote",
            "> a\n> ```\n> c\n> ```\n",
            "> a\n\n> ```\n> c\n> ```\n",
            "The blank line splits the quote into two block quotes.",
        ),
        (
            "delimiter_run_space",
            "a *b* c\n",
            "a * b* c\n",
            "A flanking space inside the delimiter run opens/closes no emphasis.",
        ),
        (
            "delimiter_run_intraword",
            "a_b_c\n",
            "a _b_ c\n",
            "Underscore emphasis is forbidden at an intraword boundary.",
        ),
        (
            "code_span_backtick_run",
            "``a ` b``\n",
            "`a ` b`\n",
            "Changing the backtick run length changes how the code span closes.",
        ),
        (
            "hard_break_trailing_spaces",
            "a  \nb\n",
            "a\nb\n",
            "Two trailing spaces create a hard line break; removing them drops it.",
        ),
    )


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _assemble(rng: random.Random) -> Document:
    count = rng.randint(3, 5)
    blocks: list[Block] = []
    nested = False
    for depth in range(count):
        block = _build_block(rng, depth)
        # Two adjacent indented code blocks merge, and whether an extra blank
        # line changes ``code_block.content`` then depends on whether they are
        # nested inside a list.  Keep the generated adjacency context-free by
        # refusing to place two indented code blocks next to each other; the
        # top-level unsafe case is pinned by ``adjacent_indented_code`` below.
        if (
            block.kind == "indented_code"
            and blocks
            and blocks[-1].kind == "indented_code"
        ):
            block = Block("fence", "```\nstandalone\n```")
        if block.kind in ("list", "blockquote"):
            nested = True
        blocks.append(block)
    # Guarantee the reference usage has a definition somewhere and vice versa.
    uses_reference = any("[r]" in b.text or "[ref two]" in b.text for b in blocks)
    lacks_definition = not any(b.kind == "reference" for b in blocks)
    if uses_reference and lacks_definition:
        blocks.insert(0, Block("reference", '[r]: /url "title"'))
    # An HTML block is emitted without a trailing newline of its own.  If it is
    # the last block, stripping the document's final newline drops the newline
    # after the raw HTML and changes the byte-identical HTML projection.  Pin a
    # non-HTML paragraph at the end so the EOF transforms are cleanly safe.
    if blocks[-1].kind == "html_block":
        blocks.append(Block("paragraph", "trailing paragraph"))
    source = "\n\n".join(b.text for b in blocks) + "\n"
    transforms = _global_transforms() + _gap_transforms(tuple(blocks))
    return Document(
        source=source,
        blocks=tuple(blocks),
        transforms=transforms,
        nested=nested,
    )


def generate_documents(n: int, *, seed: int = SEED) -> list[Document]:
    """Generate ``n`` deterministic documents from a fixed-seed RNG."""
    rng = random.Random(seed)
    return [_assemble(rng) for _ in range(n)]


def short_documents() -> list[Document]:
    return generate_documents(SHORT_DOCS)


def heavy_documents() -> list[Document]:
    return generate_documents(HEAVY_DOCS, seed=SEED + 1)
