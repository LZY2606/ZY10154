"""Syntax-aware variant generator for block/inline boundary testing.

The generator combines *restricted* Markdown fragments (lists, blockquotes,
fences, HTML blocks, emphasis, links, code spans, entities and reference
definitions) and records which whitespace transforms are semantic-preserving
per the CommonMark spec.

Two equivalence grades are tracked:

* ``projection=True`` groups are whitespace-preserving transforms: the full
  token projection (including ``content``) and the rendered HTML are both
  unchanged.
* ``projection=False`` groups are marker-equivalence rewrites (e.g. ``*x*``
  vs ``_x_``): the raw inline source ``content`` differs, so the *semantic*
  projection (which descends into inline ``children`` instead of comparing
  the inline container's raw content) and the HTML must still match.

It deliberately does **not** contain a second Markdown parser: expected
outputs come from either the checked-in CommonMark spec fixture
(``tests/test_cmark_spec/commonmark.json``) or from structural token
invariants -- never from re-running the parser under test.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

from markdown_it import MarkdownIt
from markdown_it.token import Token

#: Fields of a token that must be invariant under a semantic-preserving
#: transform. ``map`` is deliberately absent: line numbers may legitimately
#: move when markers/blank lines are rewritten.  ``hidden`` is kept because it
#: is the structural difference between tight and loose lists.
PROJECTED_FIELDS: tuple[str, ...] = (
    "type",
    "nesting",
    "level",
    "tag",
    "content",
    "hidden",
)

SPEC_JSON = Path(__file__).resolve().parents[1] / "test_cmark_spec" / "commonmark.json"

# Bounds shared by every generated document so nesting can never run away.
MAX_FRAGMENTS = 5
MAX_NEST_DEPTH = 2


#: Recursive structural projection: scalars plus nested child projections.
Projection = tuple[Any, ...]


def project_tokens(tokens: Sequence[Token]) -> tuple[Projection, ...]:
    """Full structural token projection.

    Keeps ``type``, ``nesting``, ``level``, ``tag``, ``content``, ``hidden``
    and recurses
    into ``children``. Drops ``map`` (and all presentational fields such as
    ``markup``/``info``) whose variation the spec permits.
    """
    projected: list[Projection] = []
    for token in tokens:
        projected.append(
            (
                token.type,
                token.nesting,
                token.level,
                token.tag,
                token.content,
                token.hidden,
                project_tokens(token.children) if token.children else None,
            )
        )
    return tuple(projected)


def semantic_projection(tokens: Sequence[Token]) -> tuple[Projection, ...]:
    """Projection tolerant of marker-equivalence rewrites.

    For inline *container* tokens (the block-level ``inline`` token) the raw
    ``content`` is ignored and the parsed ``children`` are compared instead;
    ``*x*`` and ``_x_`` then compare equal even though their source text
    differs. Every other token keeps its ``content`` (e.g. code spans).
    """
    projected: list[Projection] = []
    for token in tokens:
        content = "" if token.type == "inline" else token.content
        projected.append(
            (
                token.type,
                token.nesting,
                token.level,
                token.tag,
                content,
                token.hidden,
                semantic_projection(token.children) if token.children else None,
            )
        )
    return tuple(projected)


@dataclass(frozen=True)
class VariantGroup:
    """A set of source strings that must parse equivalently.

    :param projection: when True the full projection is identical (whitespace
        transforms); when False only the semantic projection is required
        (marker rewrites that change raw inline content).
    """

    name: str
    forms: tuple[str, ...]
    projection: bool = True


# Each group consists of independently verified equivalent forms.  Every form
# is a self-contained block (or block sequence) so groups can be concatenated
# with blank lines without interacting.
FRAGMENT_GROUPS: tuple[VariantGroup, ...] = (
    # --- block constructs -------------------------------------------------
    VariantGroup("paragraph", ("plain text\n", "plain text")),
    VariantGroup("heading", ("# H\n", "H\n=\n")),
    VariantGroup("emphasis", ("*em*\n", "_em_\n"), projection=False),
    VariantGroup("code_span", ("`` ` ``\n", "``` ` ```\n"), projection=False),
    VariantGroup("fence", ("```\ncode\n```\n", "~~~\ncode\n~~~\n"), projection=False),
    VariantGroup(
        "fence_info", ("```py\nx\n```\n", "```py \nx\n```\n"), projection=False
    ),
    VariantGroup(
        "html_block",
        ("<div>\nx\n</div>\n", "<div>\r\nx\r\n</div>\r\n"),
        projection=False,
    ),
    # --- list / blockquote whitespace ------------------------------------
    VariantGroup("bullet_list", ("- a\n- b\n", "-\ta\n-\tb\n", " - a\n - b\n")),
    VariantGroup("ordered_list", ("1. a\n2. b\n", "1) a\n2) b\n"), projection=False),
    VariantGroup("list_loose", ("- a\n\n  p\n", "-\ta\n\n\tp\n")),
    VariantGroup("blockquote", ("> a\n", ">a\n", " > a\n")),
    VariantGroup("blockquote_lazy", ("> a\n> b\n", "> a\nb\n")),
    VariantGroup("blockquote_list", ("> - a\n> - b\n", " > -\ta\n > -\tb\n")),
    # --- inline constructs ------------------------------------------------
    VariantGroup("hardbreak", ("a\\\nb\n", "a  \nb\n"), projection=False),
    VariantGroup("entity", ("&amp;\n", "&#38;\n", "&#x26;\n"), projection=False),
    VariantGroup(
        "inline_link",
        ("[x](http://z)\n", "[x][l0]\n\n[l0]: http://z\n"),
        projection=False,
    ),
    VariantGroup(
        "reference_title",
        (
            "[r1]: /u 't'\n\n[r1]\n",
            "[r1]: /u (t)\n\n[r1]\n",
            '[r1]: /u "t"\n\n[r1]\n',
        ),
        projection=False,
    ),
)


@dataclass(frozen=True)
class GeneratedCase:
    name: str
    base: str
    variant: str
    compare_projection: bool


def _compose(forms: Sequence[str]) -> str:
    """Join self-contained blocks with a blank line between each.

    A blank separator is required so e.g. an HTML block cannot swallow the
    following fragment.
    """
    return "\n\n".join(form.strip("\n") for form in forms) + "\n"


def _nested_form(depth: int, variant: bool, rng: random.Random) -> str:
    """Build a bounded block/inline handoff fragment.

    The ``variant`` flag only toggles spec-permitted whitespace
    (leading space on quote markers, tab after a list marker), never the
    nesting shape, so base/variant remain projection-identical.
    """
    inner = "para *em* `c`\n"
    for _ in range(depth):
        if rng.random() < 0.5:
            prefix = " > " if variant else "> "
            inner = "".join(
                prefix + line + "\n" for line in inner.rstrip("\n").split("\n")
            )
        else:
            marker = "-\t" if variant else "- "
            lines = inner.rstrip("\n").split("\n")
            inner = (
                marker
                + lines[0]
                + "\n"
                + "".join(
                    ("\t" if variant else "   ") + line + "\n" for line in lines[1:]
                )
            )
    return inner


def iter_cases(seed: int, rounds: int) -> Iterator[tuple[int, GeneratedCase]]:
    """Yield ``(index, GeneratedCase)`` pairs.

    The first sweep walks every fragment-group equivalence pair deterministically
    (base form vs every other form).  Subsequent rounds are seeded compositions
    of multiple fragments with bounded nesting and global whitespace transforms.
    """
    index = 0
    # 1. Every fragment group: all pairs against the first (canonical) form.
    for group in FRAGMENT_GROUPS:
        for form in group.forms[1:]:
            yield (
                index,
                GeneratedCase(
                    f"{group.name}:{index}", group.forms[0], form, group.projection
                ),
            )
            index += 1

    # 2. Seeded combinatorial rounds.
    rng = random.Random(seed)
    for round_idx in range(rounds):
        n = rng.randint(1, MAX_FRAGMENTS)
        groups = [rng.choice(FRAGMENT_GROUPS) for _ in range(n)]
        base_forms = [group.forms[0] for group in groups]
        variant_forms = [rng.choice(group.forms) for group in groups]
        if rng.random() < 0.5:
            depth = rng.randint(1, MAX_NEST_DEPTH)
            nested_seed = rng.getrandbits(64)
            base_forms.append(_nested_form(depth, False, random.Random(nested_seed)))
            variant_forms.append(_nested_form(depth, True, random.Random(nested_seed)))
        base = _compose(base_forms)
        # Normalize any CRLF carried by a fragment variant first, so the
        # global CRLF transform below never doubles the carriage returns.
        variant = _compose(variant_forms).replace("\r\n", "\n")
        # Global whitespace transforms that preserve semantics for *every*
        # document.  Adding/removing the terminal newline is deliberately not
        # here: for fences/HTML blocks the EOF newline is content-bearing and
        # is instead pinned as a fixed regression / an unsafe-boundary pair.
        choice = rng.randint(0, 2)
        if choice == 0:
            # CRLF is normalized away before every rule runs.
            variant = variant.replace("\n", "\r\n")
        elif choice == 1:
            # Remove the blank line between two fragments *only* when safe:
            # paragraph-to-paragraph blocks stay separate via the blank, so
            # instead add a second blank, which every block tolerates.
            variant = variant.replace("\n\n", "\n\n\n", 1)
        # If any chosen fragment is a marker rewrite, the full projection may
        # differ in inline raw content, so compare only the semantic projection.
        compare_projection = all(group.projection for group in groups)
        yield (
            index,
            GeneratedCase(f"combo-r{round_idx}", base, variant, compare_projection),
        )
        index += 1


# --------------------------------------------------------------------------
# Unsafe boundary pairs: each transform is one that the spec says *changes*
# semantics.  They are the negative control proving the projection is not so
# coarse that real four-space/tab/blank-line/delimiter differences vanish.
# --------------------------------------------------------------------------

UNSAFE_PAIRS: tuple[tuple[str, str, str, str | None, str | None], ...] = (
    # (name, base, variant, marker_in_base, marker_in_variant)
    # Four spaces (or a tab at column 0) create an indented code block;
    # three spaces stay a paragraph.
    ("four_space_code", "p\n", "    p\n", None, "<pre><code>"),
    ("three_space_para", "   p\n", "    p\n", None, "<pre><code>"),
    # A blank line splits a paragraph / changes tight vs loose list shape.
    ("blank_splits_para", "a\nb\n", "a\n\nb\n", None, "<p>a</p>"),
    ("loose_list_blank", "- a\n- b\n", "- a\n\n- b\n", "<li>a</li>", "<li>\n<p>a</p>"),
    # Lazy continuation only works *inside* an existing block quote.
    ("lazy_across_blank", "> a\n\nb\n", "> a\n> b\n", None, None),
    # Dropping the closing fence makes later content code.
    ("fence_unclosed", "```\nx\n```\n\np\n", "```\nx\n\np\n", None, None),
    # Delimiter-run pairing boundaries.
    ("delimiter_run", "*a b*\n", "*a *b*\n", "<em>a b</em>", None),
    ("emphasis_vs_strong", "*a*\n", "**a**\n", "<em>", "<strong>"),
    ("code_span_inline_vs_fence", "`a`\n", "```\na\n```\n", "<code>a</code>", "<pre>"),
    # Reference label: dropped whitespace / misplaced title change resolution.
    ("ref_label_no_ws", "[a b]: /u\n\n[a  b]\n", "[a b]: /u\n\n[ab]\n", "<a ", None),
    ("ref_title_inline", "[r]: /u 't'\n\n[r]\n", "[r]: /u t\n\n[r]\n", "<a ", None),
)


# --------------------------------------------------------------------------
# Spec fixture oracle (independent of the parser under test).
# --------------------------------------------------------------------------


def load_spec_examples(*example_ids: int) -> dict[int, dict[str, str]]:
    """Load selected CommonMark spec examples keyed by their example number."""
    data = json.loads(SPEC_JSON.read_text(encoding="utf8"))
    return {
        item["example"]: {"markdown": item["markdown"], "html": item["html"]}
        for item in data
        if item["example"] in example_ids
    }


def structural_invariants(md: MarkdownIt, src: str) -> None:
    """Assert parser-independent structural invariants for ``md.parse(src)``.

    Raises ``AssertionError`` on violation.
    """
    tokens = md.parse(src)

    # Every open token is closed by a matching tag at the same level, and
    # nesting (level bookkeeping) sums to zero.
    stack: list[Token] = []
    for token in tokens:
        if token.nesting == 1:
            if stack:
                assert token.level > stack[-1].level, (
                    f"nested open not deeper than parent: {src!r}"
                )
            stack.append(token)
        elif token.nesting == -1:
            assert stack, f"closing {token.type} with empty stack: {src!r}"
            opener = stack.pop()
            assert opener.tag == token.tag, (
                f"tag mismatch {opener.tag!r} vs {token.tag!r}: {src!r}"
            )
            assert opener.level == token.level, (
                f"open/close level mismatch {opener.level} != {token.level}: {src!r}"
            )
        assert token.level >= 0, f"negative level: {src!r}"
        if token.map is not None:
            begin, end = token.map
            assert 0 <= begin <= end, f"bad map {token.map}: {src!r}"
    assert not stack, f"unclosed tokens {[t.type for t in stack]}: {src!r}"

    def check_children(children: Sequence[Token]) -> None:
        istack: list[Token] = []
        for child in children:
            if child.nesting == 1:
                istack.append(child)
            elif child.nesting == -1:
                assert istack, f"inline close with empty stack: {src!r}"
                opener = istack.pop()
                assert opener.tag == child.tag, (
                    f"inline tag mismatch {opener.tag!r}/{child.tag!r}: {src!r}"
                )
                assert opener.level == child.level, (
                    f"inline open/close level mismatch: {src!r}"
                )
            if child.children:
                check_children(child.children)
        assert not istack, f"unclosed inline tokens: {src!r}"

    for token in tokens:
        if token.children:
            check_children(token.children)


def reduce_case(
    md_factory: Callable[[], MarkdownIt],
    src: str,
    predicate: Callable[[str], bool],
) -> str:
    """Line-level delta debugging: shrink ``src`` while ``predicate`` holds.

    The predicate decides what "still triggers" means, so the reducer works
    for both raised exceptions and output differences; it never rewrites the
    surviving lines, so a remaining block/inline handoff stays intact.
    """
    lines = src.splitlines(keepends=True)

    def try_lines(subset: list[str]) -> bool:
        return predicate("".join(subset))

    if not try_lines(lines):
        return src
    current = list(lines)
    changed = True
    while changed and len(current) > 1:
        changed = False
        mid = len(current) // 2
        for half in (current[:mid], current[mid:]):
            if half and try_lines(half):
                current = half
                changed = True
                break
    return "".join(current)
