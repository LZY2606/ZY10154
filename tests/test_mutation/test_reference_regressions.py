"""Fixed regressions for label folding, Unicode, CRLF, surrogates and EOF.

Expected HTML is written as literals (checked against the parser once) and the
reference cases cross-check the vendored CommonMark fixture where one exists.
The parser under test is never used to generate its own expectation.
"""

from __future__ import annotations

from typing import Any

import pytest

from markdown_it import MarkdownIt

from .oracle import spec_expected


def render(src: str, preset: str = "commonmark") -> str:
    return str(MarkdownIt(preset).render(src))


# Reference labels are case-insensitive (ASCII and Unicode case folding) and
# internal whitespace runs are collapsed before lookup.
@pytest.mark.parametrize(
    "usage,definition",
    [
        ("[FOO]", "[foo]: /u"),
        ("[foo]", "[FOO]: /u"),
        ("[FoO]", "[fOo]: /u"),
        # Internal whitespace collapse: spaces vs tabs, runs vs single.
        ("[a   b]", "[a\tb]: /u"),
        ("[a b]", "[a    b]: /u"),
        # Unicode case folding (Kelvin sign folds to "k").
        ("[K]", "[\u212a]: /u"),
    ],
)
def test_reference_label_folding(usage, definition):
    src = f"{usage}\n\n{definition}\n"
    assert render(src) == f'<p><a href="/u">{usage[1:-1]}</a></p>\n'


def test_reference_label_case_folding_spec_fixture():
    """Cross-check ASCII case folding against the vendored CommonMark oracle."""
    markdown, expected = spec_expected(205)
    assert expected  # fixture genuinely present
    assert render(markdown) == expected


def test_nfc_and_nfd_labels_do_not_match():
    """Case folding is applied, but not Unicode (NFKC) normalization.

    A composed ``é`` (U+00E9) and a decomposed ``e`` + combining acute
    (U+0065 U+0301) are different labels, mirroring upstream markdown-it which
    only applies ``lower().upper()``.
    """
    nfc = "[\u00e9]"
    nfd = "[e\u0301]"
    assert render(f"{nfc}\n\n{nfd}: /u\n") == "<p>[\u00e9]</p>\n"
    assert render(f"{nfd}\n\n{nfc}: /u\n") == "<p>[e\u0301]</p>\n"


def test_labels_differing_only_in_non_space_controls_do_not_fold():
    """Chars Python calls whitespace but CommonMark does not must stay distinct."""
    char = "\x85"
    md = MarkdownIt("js-default")
    assert md.render(f"[a b]\n\n[a{char}b]: /u\n") == "<p>[a b]</p>\n"
    assert md.render(f"[a{char}b]\n\n[a b]: /u\n") == f"<p>[a{char}b]</p>\n"


def test_duplicate_reference_first_wins():
    md = MarkdownIt("commonmark")
    html = md.render("[a]\n\n[a]: /one\n\n[a]: /two\n")
    assert html == '<p><a href="/one">a</a></p>\n'
    env: dict[str, Any] = {}
    md.parse("[a]: /one\n\n[a]: /two\n", env)
    assert env["references"]["A"]["href"] == "/one"
    assert env["duplicate_refs"][0]["href"] == "/two"


# ---------------------------------------------------------------------------
# CRLF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src",
    [
        "# H\r\n\r\npara\r\n",
        "* a\r\n* b\r\n",
        "[x]\r\n\r\n[x]: /u\r\n",
        "```\r\ncode\r\n```\r\n",
        "> q\r\n> r\r\n",
    ],
)
def test_crlf_equivalent_to_lf(src):
    assert render(src) == render(src.replace("\r\n", "\n"))


def test_lone_cr_treated_as_newline():
    assert render("a\rb\r") == render("a\nb\n")


# ---------------------------------------------------------------------------
# Surrogate handling
# ---------------------------------------------------------------------------


def test_astral_surrogate_pair_preserved():
    src = "a \U0001f600 b\n"
    assert render(src) == "<p>a \U0001f600 b</p>\n"


def test_lone_surrogate_does_not_crash_and_is_preserved():
    """A lone surrogate must be carried through, not raise at parse or render."""
    src = "a \ud83d b\n"
    html = render(src)
    assert (
        html.encode("utf-8", "surrogatepass").decode("utf-8", "surrogatepass") == html
    )
    assert "\ud83d" in html


def test_lone_surrogate_inside_link():
    assert render("[\ud83d](/u)\n") == '<p><a href="/u">\ud83d</a></p>\n'


def test_nul_replaced_with_replacement_char():
    assert render("a\x00b\n") == "<p>a\ufffdb</p>\n"


# ---------------------------------------------------------------------------
# End of file without trailing newline
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "src,expected",
    [
        ("# H", "<h1>H</h1>\n"),
        ("> q", "<blockquote>\n<p>q</p>\n</blockquote>\n"),
        ("```\nx\n```", "<pre><code>x\n</code></pre>\n"),
        ("- a\n- b", "<ul>\n<li>a</li>\n<li>b</li>\n</ul>\n"),
        ("[x]\n\n[x]: /u", '<p><a href="/u">x</a></p>\n'),
        ("*em*", "<p><em>em</em></p>\n"),
    ],
)
def test_no_trailing_newline(src, expected):
    assert render(src) == expected
    # Adding the newline keeps the same token projection (map aside) but may
    # only add the conventional trailing newline to HTML; structure is stable.
    with_nl = render(src + "\n")
    assert with_nl.rstrip("\n") == expected.rstrip("\n")
