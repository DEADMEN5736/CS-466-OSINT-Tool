"""Send the LLM only the relevant parts of long texts.

Only the first OSINT_MAX_PAGE_CHARS characters of a page or document go to the LLM. For long texts
the start is often the least useful part: a handbook opens with a cover page, table of contents and
mission statement, and a staff page may open with prose before the directory. This module splits a
text into ~250-character pieces, scores each one for what the prompt is looking for, and keeps the
strongest pieces plus one neighbour on each side for context, in their original order, within the
budget. Gaps are marked with an ellipsis.

* people pages: emails, phone numbers, job-title words and capitalised name pairs
* documents: security-relevant procedures (passwords, MFA, VPN, help desk, badges, payments,
  approvals, contacts) - what DOC_PROMPT asks the model to report
"""

from __future__ import annotations

import re
from typing import Callable

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-]\d{4}\b")
TITLE = re.compile(r"\b(director|dean|professor|manager|coordinator|specialist|assistant|associate|president|"
                   r"provost|chair|officer|analyst|engineer|administrator|advis[oe]r|counsel(l)?or|librarian|"
                   r"secretary|chief|vice|lecturer|instructor|technician|supervisor|head|staff|faculty)\b", re.I)
NAME = re.compile(r"\b[A-Z][a-z]+(?:\s[A-Z]\.)?\s[A-Z][a-z'-]+\b")
SECURITY = re.compile(r"\b(password|passphrase|credential|login|log in|sign[- ]?in|account|username|mfa|"
                      r"multi-?factor|two-?factor|duo|authenticat\w*|vpn|remote access|wi-?fi|network|help ?desk|"
                      r"service desk|technology services|it services|reset|badge|id card|key card|access card|"
                      r"keys?|building access|visitor|payment|invoice|purchas\w*|wire|bank|payroll|direct deposit|"
                      r"reimburse\w*|approv\w*|authori[sz]\w*|confidential|sensitive|data|records|email|phone|"
                      r"extension|ext\.|contact|report|incident|phishing|security|software|system|vendor)\b", re.I)
TOC = re.compile(r"(\.{4,}|…{2,}|\s\d{1,3}\s+[A-Z][a-z]+(\s[A-Z][a-z]+){0,4}\s\d{1,3}\s)")
PIECE = 250


def _pieces(text: str) -> list[str]:
    words, out, cur, size = text.split(" "), [], [], 0
    for w in words:
        cur.append(w)
        size += len(w) + 1
        if size >= PIECE:
            out.append(" ".join(cur))
            cur, size = [], 0
    if cur:
        out.append(" ".join(cur))
    return out


def people_score(piece: str) -> int:
    return (3 * len(EMAIL.findall(piece)) + 3 * len(PHONE.findall(piece))
            + len(TITLE.findall(piece)) + len(NAME.findall(piece)))


def security_score(piece: str) -> int:
    if len(TOC.findall(piece)) >= 3:  # table-of-contents lines name topics but say nothing about them
        return 0
    return len(SECURITY.findall(piece)) + 2 * len(EMAIL.findall(piece)) + 2 * len(PHONE.findall(piece))


def focus(text: str, budget: int, scorer: Callable[[str], int], min_score: int = 2) -> str:
    """`text` trimmed to its highest-scoring pieces, at most ~`budget` characters (link hints kept)."""
    body, sep, hints = text.partition("\n[links on page:")
    hints = (sep + hints)[:1500] if sep else ""
    if len(body) <= budget:
        return body + hints
    pieces = _pieces(body)
    scores = [scorer(p) for p in pieces]
    keep = set()
    for i, s in enumerate(scores):
        if s >= min_score:
            keep.update({i - 1, i, i + 1})
    keep = sorted(k for k in keep if 0 <= k < len(pieces))
    if not keep:  # nothing relevant found: fall back to the start of the text
        return body[:budget] + hints
    chosen, used = set(), 0
    for i in sorted(keep, key=lambda i: (-scores[i], i)):  # strongest pieces first
        if used + len(pieces[i]) + 3 <= budget:
            chosen.add(i)
            used += len(pieces[i]) + 3
    out, prev = [], None
    for i in sorted(chosen):  # back in page order
        if prev is not None and i != prev + 1:
            out.append("…")
        out.append(pieces[i])
        prev = i
    return " ".join(out) + hints


def focus_people_text(text: str, budget: int) -> str:
    return focus(text, budget, people_score)


def people_windows(text: str, budget: int, max_windows: int = 4) -> list[str]:
    """Long people pages split into consecutive windows of ~`budget` characters for separate LLM calls.

    A page that fits (or nearly fits) gives one focused window, exactly as before. A big directory is
    first focused to its people-dense parts (up to `max_windows` x `budget`), then cut at piece
    boundaries; each window repeats the previous window's last piece, so a person's card split by
    the cut is still seen whole once. Link hints go with the first window only.
    """
    body, sep, hints = text.partition("\n[links on page:")
    hints = (sep + hints)[:1500] if sep else ""
    if max_windows <= 1 or len(body) <= budget * 1.15:
        return [focus_people_text(text, budget)]
    focused = focus(body, budget * max_windows, people_score)
    pieces = _pieces(focused)
    windows, cur, size = [], [], 0
    for piece in pieces:
        if cur and size + len(piece) + 1 > budget:
            windows.append(" ".join(cur))
            cur, size = [cur[-1]], len(cur[-1]) + 1  # overlap one piece
        cur.append(piece)
        size += len(piece) + 1
    if cur and (not windows or len(cur) > 1):
        windows.append(" ".join(cur))
    windows = windows[:max_windows]
    windows[0] += hints
    return windows


def focus_document_text(text: str, budget: int) -> str:
    return focus(text, budget, security_score)


def coverage(text: str, needles: list[str]) -> float:
    """Share of `needles` that appear in `text`."""
    return sum(1 for n in needles if n in text) / len(needles) if needles else 1.0
