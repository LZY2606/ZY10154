"""Syntax-aware variant and mutation tests for block/inline interfaces.

These tests deliberately do not copy the CommonMark spec examples.  Instead
they generate bounded, fixed-seed Markdown documents from a restricted
vocabulary, assert parser-independent token-stream invariants, compare a
``map``-insensitive token projection plus HTML across spec-safe whitespace
rewrites, and prove the same oracle rejects genuinely unsafe boundary pairs.
"""
