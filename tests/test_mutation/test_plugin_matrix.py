"""Plugin matrix: non-commuting rules, renderer override and isolation."""

from __future__ import annotations

from typing import Any

import pytest

from markdown_it import MarkdownIt

from . import plugins

# ---------------------------------------------------------------------------
# Non-commutation and registration order
# ---------------------------------------------------------------------------


def test_plugin_order_is_non_commuting():
    """The two orders must disagree on the shared ``@ab`` input."""
    md_alpha_first = MarkdownIt("commonmark").use(plugins.install_alpha_before_beta)
    md_beta_first = MarkdownIt("commonmark").use(plugins.install_beta_before_alpha)

    alpha_tok = md_alpha_first.parse(plugins.SHARED_LINE)[0].type
    beta_tok = md_beta_first.parse(plugins.SHARED_LINE)[0].type

    assert alpha_tok == "alpha_block"
    assert beta_tok == "beta_block"
    assert alpha_tok != beta_tok
    # The non-shared inputs are still claimed by their own rule in both orders.
    assert md_alpha_first.parse("@a only")[0].type == "alpha_block"
    assert md_beta_first.parse("@ab x")[0].type == "beta_block"


def test_ruler_order_reflects_registration():
    md = MarkdownIt("commonmark").use(plugins.install_beta_before_alpha)
    names = md.block.ruler.get_all_rules()
    assert names.index("beta_block") < names.index("alpha_block")
    assert names.index("alpha_block") < names.index("paragraph")


def test_enable_disable_toggles_custom_rules():
    """enable/disable must reach plugin rules, not just built-ins."""
    md = MarkdownIt("commonmark").use(plugins.install_alpha_before_beta)
    assert md.parse(plugins.SHARED_LINE)[0].type == "alpha_block"

    md.disable("alpha_block")
    # alpha gone -> beta (which also matches @ab) takes over.
    assert md.parse(plugins.SHARED_LINE)[0].type == "beta_block"

    md.disable("beta_block")
    # neither custom rule fires -> ordinary paragraph with raw text.
    assert md.parse(plugins.SHARED_LINE)[0].type == "paragraph_open"

    md.enable("alpha_block")
    assert md.parse(plugins.SHARED_LINE)[0].type == "alpha_block"


def test_disable_unknown_rule_raises():
    md = MarkdownIt("commonmark")
    with pytest.raises(ValueError):
        md.disable("no_such_rule")


def test_plugins_survive_preset_switch_after_use():
    """Rules registered on a configured instance keep their order."""
    for preset in ("commonmark", "default", "zero"):
        md = MarkdownIt(preset).use(plugins.install_beta_before_alpha)
        names = md.block.ruler.get_all_rules()
        if "paragraph" in names:
            assert names.index("beta_block") < names.index("paragraph")
        if preset == "zero":
            # zero starts with no block rules, but the plugin still registered.
            assert "alpha_block" in names and "beta_block" in names


# ---------------------------------------------------------------------------
# Renderer override
# ---------------------------------------------------------------------------


def test_renderer_override_renders_custom_blocks():
    md = (
        MarkdownIt("commonmark")
        .use(plugins.install_beta_before_alpha)
        .use(plugins.install_render_override)
    )
    html = md.render(plugins.SHARED_LINE)
    assert 'class="BETA-EMITTED"' in html
    md_alpha = (
        MarkdownIt("commonmark")
        .use(plugins.install_alpha_before_beta)
        .use(plugins.install_render_override)
    )
    assert 'class="ALPHA-EMITTED"' in md_alpha.render(plugins.SHARED_LINE)


def test_render_override_is_per_instance():
    md_with = MarkdownIt("commonmark").use(plugins.install_render_override)
    md_without = MarkdownIt("commonmark")
    # RendererHTML falls back to default token rendering for unknown types;
    # the override exists only on the instance that requested it.
    assert "alpha_block" in md_with.renderer.rules  # type: ignore[attr-defined]
    assert "alpha_block" not in md_without.renderer.rules  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Rule-chain and state/env isolation
# ---------------------------------------------------------------------------


def test_rule_chains_are_independent_between_instances():
    md_a = MarkdownIt("commonmark").use(plugins.install_alpha_before_beta)
    md_b = MarkdownIt("commonmark")
    assert "alpha_block" in md_a.block.ruler.get_all_rules()
    assert "alpha_block" not in md_b.block.ruler.get_all_rules()
    # A pristine instance still parses normally.
    assert md_b.render("plain") == "<p>plain</p>\n"


def test_repeated_render_does_not_accumulate_tokens():
    """Rendering twice yields identical output and the second parse is fresh."""
    md = (
        MarkdownIt("commonmark")
        .use(plugins.install_alpha_before_beta)
        .use(plugins.install_render_override)
    )
    first = md.render(plugins.SHARED_LINE)
    second = md.render(plugins.SHARED_LINE)
    third = md.render("@a other\n")
    assert first == second
    assert "other" in third and "shared" not in third
    # The tokens from one render are not the same objects as the next parse.
    t1 = md.parse(plugins.SHARED_LINE)
    t2 = md.parse(plugins.SHARED_LINE)
    assert t1 is not t2 and t1[0] is not t2[0]
    assert t1[0].content == t2[0].content == plugins.SHARED_LINE


def test_env_is_not_shared_across_documents():
    """Each parse starts from the env the caller passed; references do not leak."""
    md = MarkdownIt("commonmark")
    env_a: dict[str, Any] = {}
    md.parse("[a]\n\n[a]: /one\n", env_a)
    assert "references" in env_a and "A" in env_a["references"]

    # A separate env for the next document sees none of doc A's references.
    env_b: dict[str, Any] = {}
    md.parse("[b]\n\n[b]: /two\n", env_b)
    assert set(env_b["references"]) == {"B"}
    assert "A" not in env_b.get("references", {})

    # Parsing without an env never mutates some shared implicit store.
    assert md.parse("[a]")[0].type in ("paragraph_open",)


def test_failed_parse_does_not_poison_next_document():
    """A rule that raises leaves no State/env residue for the following parse."""
    md = MarkdownIt("commonmark").use(plugins.install_exploding)
    with pytest.raises(RuntimeError):
        md.parse("@boom")
    # The next, unrelated document parses cleanly and gets a fresh env.
    env: dict[str, Any] = {}
    tokens = md.parse("still works\n", env)
    assert tokens[0].type == "paragraph_open"
    assert "references" not in env


def test_exploding_rule_only_matches_its_marker():
    md = MarkdownIt("commonmark").use(plugins.install_exploding)
    assert md.render("not @ boom") == "<p>not @ boom</p>\n"
    with pytest.raises(RuntimeError):
        md.parse("@boom now")


def test_passed_env_is_used_for_resolution_and_not_copied_globally():
    """Pre-seeded env resolves a link but stays confined to that call."""
    md = MarkdownIt("commonmark")
    seeded = {"references": {"X": {"title": "", "href": "/seeded", "map": None}}}
    html = md.render("[x]", seeded)
    assert 'href="/seeded"' in html
    # A fresh default-env render of the same source cannot resolve [x].
    assert md.render("[x]") == "<p>[x]</p>\n"
