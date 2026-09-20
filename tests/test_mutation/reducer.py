"""Deterministic failure reducer for generated documents.

The reducer performs a bounded greedy delta-debug: it tries deleting whole
blocks first, then individual lines inside blocks, keeping a candidate only
while the supplied predicate still fails.

Callers pass ``preserve_boundary=True`` (the default) which forbids deleting
the last block of each kind involved in a block/inline transition (the fence,
list and quote blocks are the corpus' boundary carriers).  This guarantees the
shrunken case still crosses the same parser interface that triggered the
failure instead of collapsing to a single plain paragraph.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_FAIL = Callable[[str], bool]

# Block kinds that carry the block/inline interfaces the suite cares about.
_BOUNDARY_KINDS: frozenset[str] = frozenset(
    {"fence", "list", "blockquote", "indented_code"}
)


def _blocks_of(source: str) -> list[str]:
    return [block for block in source.split("\n\n") if block != ""]


def _is_protected(kind: str, remaining_kinds: list[str]) -> bool:
    return kind in _BOUNDARY_KINDS and remaining_kinds.count(kind) <= 1


def reduce_source(
    source: str,
    fails: _FAIL,
    *,
    kinds: Any = None,
    preserve_boundary: bool = True,
    max_passes: int = 8,
) -> str:
    """Return a smaller source for which ``fails`` is still true.

    :param source: the original failing Markdown source.
    :param fails: predicate returning True while the bug reproduces.
    :param kinds: optional parallel list of block kinds (used for generated
        documents); when omitted block kinds are inferred heuristically.
    :param preserve_boundary: keep at least one boundary-carrying block.
    """
    current = source
    if not fails(current):
        return current

    for _ in range(max_passes):
        reduced = _one_pass(current, fails, kinds, preserve_boundary)
        if reduced == current:
            break
        current = reduced
    return current


def _kind_of(block: str) -> str:
    stripped = block.lstrip()
    if stripped.startswith(("```", "~~~")):
        return "fence"
    if block.startswith(("    ", "\t")):
        return "indented_code"
    if all(line.startswith(">") for line in block.splitlines() if line.strip()):
        return "blockquote"
    first = block.splitlines()[0]
    if first[:2] in ("- ", "* ", "+ ") or (
        len(first) > 1 and first[0].isdigit() and first[1] == "."
    ):
        return "list"
    if first.startswith("#"):
        return "heading"
    if first.startswith("[") and "]:" in first:
        return "reference"
    if first.startswith(("<", "<!--")):
        return "html_block"
    return "paragraph"


def _one_pass(source: str, fails: _FAIL, kinds: Any, preserve_boundary: bool) -> str:
    raw_blocks = source.split("\n\n")
    # Keep separators aligned: rejoin surviving blocks with "\n\n".
    blocks = [b for b in raw_blocks if b != ""]
    block_kinds = (
        list(kinds)
        if kinds is not None and len(kinds) == len(blocks)
        else [_kind_of(b) for b in blocks]
    )

    # Pass 1: drop whole blocks.
    for idx in range(len(blocks)):
        if preserve_boundary and _is_protected(block_kinds[idx], block_kinds):
            continue
        candidate_blocks = blocks[:idx] + blocks[idx + 1 :]
        candidate = "\n\n".join(candidate_blocks) + (
            "\n" if source.endswith("\n") else ""
        )
        if candidate.strip() and fails(candidate):
            return candidate

    # Pass 2: drop individual lines inside the boundary-carrying blocks, but
    # never the opening fence/marker line (that would destroy the structure).
    for bidx, block in enumerate(blocks):
        lines = block.split("\n")
        if len(lines) < 3:
            continue
        for lidx in range(1, len(lines) - 1):
            new_lines = lines[:lidx] + lines[lidx + 1 :]
            candidate_blocks = list(blocks)
            candidate_blocks[bidx] = "\n".join(new_lines)
            candidate = "\n\n".join(candidate_blocks) + (
                "\n" if source.endswith("\n") else ""
            )
            if fails(candidate):
                return candidate
    return source
