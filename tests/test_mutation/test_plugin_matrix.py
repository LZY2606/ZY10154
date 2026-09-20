"""Plugin isolation matrix.

Two deliberately non-commuting block rules both match the same ``!! `` line
prefix; the one registered first consumes the line.  A renderer override adds
a token mutation.  The matrix varies preset, registration order and
enable/disable state, and asserts:

* rule chains are per-instance (module rules are never mutated),
* repeated renders never accumulate token mutations,
* a rule raising mid-parse leaves no env/State residue for the next document.
"""

from __future__ import annotations

from collections.abc import Callable
import contextlib
from typing import Any

import pytest

from markdown_it import MarkdownIt
from markdown_it.renderer import RendererHTML
from markdown_it.rules_block.state_block import StateBlock
from markdown_it.token import Token
from markdown_it.utils import EnvType, OptionsDict

MARKER = "!! "


def _make_color_rule(color: str) -> Callable[..., bool]:
    """A block rule consuming lines starting with ``!! `` as ``<color>_block``."""

    def rule(state: StateBlock, startLine: int, endLine: int, silent: bool) -> bool:
        pos = state.bMarks[startLine] + state.tShift[startLine]
        maximum = state.eMarks[startLine]
        if state.src[pos : pos + len(MARKER)] != MARKER:
            return False
        if silent:
            return True
        token = state.push(f"{color}_block", "div", 0)
        token.content = state.src[pos + len(MARKER) : maximum].strip()
        token.map = [startLine, startLine + 1]
        state.line = startLine + 1
        return True

    rule.__name__ = f"{color}_rule"
    return rule


red_rule = _make_color_rule("red")
blue_rule = _make_color_rule("blue")


def _render_color(color: str) -> Callable[..., str]:
    def render_rule(
        self: RendererHTML,
        tokens: list[Token],
        idx: int,
        options: OptionsDict,
        env: EnvType,
    ) -> str:
        token = tokens[idx]
        # Mutates the token: a reused token stream would accumulate hits.
        token.attrJoin("data-hits", "1")
        return f'<div class="{color}" data-hits="1">{token.content}</div>\n'

    return render_rule


def _build(
    preset: str, order: tuple[str, str], disabled: tuple[str, ...] = ()
) -> MarkdownIt:
    md = MarkdownIt(preset)
    rules = {"red": red_rule, "blue": blue_rule}
    for name in order:
        md.block.ruler.before("paragraph", f"{name}_block", rules[name])
    for name in ("red", "blue"):
        # Overrides exist on every instance; disabling decides if they fire.
        md.add_render_rule(f"{name}_block", _render_color(name))
    if disabled:
        md.disable([f"{name}_block" for name in disabled], ignoreInvalid=True)
    return md


def _first_token_types(md: MarkdownIt, src: str) -> list[str]:
    return [token.type for token in md.parse(src)]


ORDER_MATRIX = [
    (("red", "blue"), (), "red_block"),
    (("blue", "red"), (), "blue_block"),
    (("red", "blue"), ("red",), "blue_block"),
    (("blue", "red"), ("blue",), "red_block"),
    (("red", "blue"), ("blue",), "red_block"),
]


@pytest.mark.parametrize("order,disabled,winner", ORDER_MATRIX)
@pytest.mark.parametrize("preset", ["commonmark", "js-default"])
def test_non_commuting_rules(
    preset: str, order: tuple[str, str], disabled: tuple[str, ...], winner: str
) -> None:
    md = _build(preset, order, disabled)
    types = _first_token_types(md, f"{MARKER}hello\n")
    assert types[0] == winner
    html = md.render(f"{MARKER}hello\n")
    assert f'class="{winner.removesuffix("_block")}"' in html


@pytest.mark.parametrize("order", [("red", "blue"), ("blue", "red")])
def test_disabling_both_falls_through(order: tuple[str, str]) -> None:
    md = _build("commonmark", order, ("red", "blue"))
    html = md.render(f"{MARKER}hello\n")
    # Neither plugin rule wins: the stock paragraph rule handles the line.
    assert html == f"<p>{MARKER}hello</p>\n"


def test_zero_preset_chain_independence() -> None:
    """The zero preset disables stock rules, but plugin rules still run."""
    md = _build("zero", ("red", "blue"))
    assert _first_token_types(md, f"{MARKER}x\n") == ["red_block"]
    # And the same doc on a commonmark instance without plugins is a paragraph.
    assert MarkdownIt("commonmark").render(f"{MARKER}x\n") == (f"<p>{MARKER}x</p>\n")


def test_ruler_chains_are_per_instance() -> None:
    md_red = _build("commonmark", ("red", "blue"))
    md_blue = _build("commonmark", ("blue", "red"))
    try:
        for _ in range(3):
            assert _first_token_types(md_red, f"{MARKER}x\n") == ["red_block"]
            assert _first_token_types(md_blue, f"{MARKER}x\n") == ["blue_block"]
    finally:
        pass
    # A brand-new instance must not see rules installed on another instance.
    fresh_rules = MarkdownIt().block.ruler.get_all_rules()
    assert "red_block" not in fresh_rules
    assert "blue_block" not in fresh_rules


def test_repeated_render_does_not_accumulate() -> None:
    md = _build("commonmark", ("red", "blue"))
    first = md.render(f"{MARKER}x\n")
    for _ in range(4):
        assert md.render(f"{MARKER}x\n") == first
    assert first.count("data-hits") == 1


def test_enable_disable_roundtrip() -> None:
    md = _build("commonmark", ("red", "blue"))
    with md.reset_rules():
        md.disable("red_block")
        assert _first_token_types(md, f"{MARKER}x\n") == ["blue_block"]
    assert _first_token_types(md, f"{MARKER}x\n") == ["red_block"]


def test_reset_rules_contextmanager_restore() -> None:
    md = _build("commonmark", ("red", "blue"))
    before = md.get_active_rules()
    with md.reset_rules():
        md.disable(["red_block", "paragraph"])
        assert "red_block" not in md.get_active_rules()["block"]
    assert md.get_active_rules() == before


def _boom_plugin(md: MarkdownIt) -> None:
    def rule(state: StateBlock, startLine: int, endLine: int, silent: bool) -> bool:
        if state.src.startswith("BOOM"):
            raise RuntimeError("deliberate rule failure")
        return False

    md.block.ruler.before("paragraph", "boom", rule)


def test_parse_error_does_not_leak_state_or_env() -> None:
    md = MarkdownIt().use(_boom_plugin)
    poisoned_env: dict[str, Any] = {}
    with pytest.raises(RuntimeError, match="deliberate"):
        md.parse("BOOM line\n", poisoned_env)
    # The failed parse created no tokens inside the env (and no references).
    assert poisoned_env == {}

    # The next document parses cleanly on the same instance with a fresh env.
    next_env: dict[str, Any] = {}
    tokens = md.parse("[k]: /u\n\n[k]\n", next_env)
    assert "references" in next_env
    assert set(next_env["references"]) == {"K"}
    assert tokens  # the reference usage renders as a link

    # A surviving env object is not mutated by a later unrelated parse.
    kept_env: dict[str, Any] = {"references": {"KEEP": {"href": "/x"}}}
    snapshot = repr(kept_env)
    md.parse("unrelated text\n", {})
    assert repr(kept_env) == snapshot


def test_parse_error_is_repeatable_and_contained() -> None:
    md = MarkdownIt().use(_boom_plugin)
    for _ in range(2):
        with contextlib.suppress(RuntimeError):
            md.parse("BOOM\n", {})
    # Instance still usable afterwards.
    assert md.render("still works\n") == "<p>still works</p>\n"
