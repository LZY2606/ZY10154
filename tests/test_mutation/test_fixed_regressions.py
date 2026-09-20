"""Fixed regressions pinned at block/inline boundaries.

Reference label case-folding, the (lack of) Unicode normalization, CRLF vs
LF line endings, surrogate code points and missing EOF newlines.
"""

from __future__ import annotations

import pytest

from markdown_it import MarkdownIt
from markdown_it.common.utils import normalizeReference

#: "ångström" in composed (NFC) and decomposed (NFD) forms.
NFC = "\u00e5ngstr\u00f6m"
NFD = "a\u030angstro\u0308m"


@pytest.mark.parametrize("defn,usage", [("Foo", "FOO"), ("FOO", "foo")])
def test_reference_label_is_case_insensitive(defn: str, usage: str) -> None:
    md = MarkdownIt()
    src = f"[{defn}]: /u\n\n[{usage}]\n"
    assert md.render(src) == f'<p><a href="/u">{usage}</a></p>\n'
    assert normalizeReference(defn) == normalizeReference(usage)


def test_reference_label_whitespace_collapse() -> None:
    md = MarkdownIt()
    # Spaces/tabs/newlines inside a label collapse to a single space.
    src = "[a  b\tc]: /u\n\n[a b c]\n"
    assert md.render(src) == '<p><a href="/u">a b c</a></p>\n'


def test_reference_labels_are_not_unicode_normalized() -> None:
    """NFC and NFD spellings are distinct labels under CommonMark."""
    md = MarkdownIt()
    # An NFC definition must not resolve an NFD usage (and vice versa).
    assert md.render(f"[{NFC}]: /u\n\n[{NFD}]\n") == f"<p>[{NFD}]</p>\n"
    assert md.render(f"[{NFD}]: /u\n\n[{NFC}]\n") == f"<p>[{NFC}]</p>\n"
    assert normalizeReference(NFC) != normalizeReference(NFD)
    # Same-form references still resolve, of course.
    assert md.render(f"[{NFC}]: /u\n\n[{NFC}]\n") == (
        f'<p><a href="/u">{NFC}</a></p>\n'
    )


@pytest.mark.parametrize(
    "doc",
    [
        "# H\n\npara *em* and `code`\n",
        "> quote\n> two\n",
        "- a\n- b\n",
        "```\nfence\n```\n",
        "[r]: /u 't'\n\n[r]\n",
    ],
)
def test_crlf_equivalent_to_lf(doc: str) -> None:
    md = MarkdownIt()
    assert md.render(doc.replace("\n", "\r\n")) == md.render(doc)


def test_crlf_in_reference_destination() -> None:
    md = MarkdownIt()
    assert md.render("[r]: /u\r\n\r\n[r]\r\n") == '<p><a href="/u">r</a></p>\n'


def test_lone_surrogate_round_trips_without_crash() -> None:
    md = MarkdownIt()
    # A lone surrogate is content: it survives and never raises.
    assert md.render("p\ud83d") == "<p>p\ud83d</p>\n"
    assert md.render("\ude00") == "<p>\ude00</p>\n"
    # Paired surrogate (an emoji) inside emphasis still emphasizes.
    emoji = "\U0001f600"
    assert md.render(f"*{emoji}*\n") == f"<p><em>{emoji}</em></p>\n"


@pytest.mark.parametrize(
    "doc,expected",
    [
        ("# a", "<h1>a</h1>\n"),
        ("> q", "<blockquote>\n<p>q</p>\n</blockquote>\n"),
        ("```\nx", "<pre><code>x</code></pre>\n"),
        ("- a\n- b", "<ul>\n<li>a</li>\n<li>b</li>\n</ul>\n"),
        ("[r]: /u", ""),
    ],
)
def test_missing_trailing_newline(doc: str, expected: str) -> None:
    assert MarkdownIt().render(doc) == expected


def test_map_survives_crlf_and_no_eol() -> None:
    """Line maps stay [0,1] regardless of ending style."""
    for ending in ("# x\n", "# x\r\n", "# x"):
        tokens = MarkdownIt().parse(ending)
        assert tokens[0].map == [0, 1]
