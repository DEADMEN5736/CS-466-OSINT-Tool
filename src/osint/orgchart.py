"""Infer an org chart (who probably reports to whom) from titles, departments and listing pages.

Deterministic and explainable, so it costs no LLM quota and gives the same answer every time:
  1. Each title gets a seniority level (1 = president/CEO ... 7 = assistant/clerk).
  2. People are grouped into units: their department, or else the page that listed them
     (a team page lists one unit).
  3. Inside a unit, each person reports to the closest more senior person there.
  4. A unit's most senior person reports to the executive (level 1-2) whose title shares the most
     words with the unit (e.g. 'Annual Giving Director' -> 'Vice President for Advancement'),
     or else to the top of the organization.

The result is a *hypothesis* an attacker would form from the website - which assistant serves which
executive, whose approval a request would cite - and is labelled as inferred everywhere.
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

# Checked in this order (most specific first); the number is the seniority level.
LEVELS = [
    (7, r"assistant to|executive assistant|administrative assistant|office assistant|receptionist|clerk|secretary"),
    (5, r"associate director|assistant director|associate dean|assistant dean|senior manager|\bmanager\b|supervisor"),
    (3, r"associate provost|assistant provost|associate vice|assistant vice|\bdean\b|executive director"),
    (2, r"\bprovost\b|vice president|vice chancellor|\bchief\b|\bc[fiot]o\b|general counsel"),
    (1, r"\bpresident\b|chancellor"),
    (4, r"\bdirector\b|\bchair\b|department head|head of"),
    (6, r"coordinator|specialist|analyst|engineer|administrator|advis[oe]r|counsel(l)?or|officer|librarian|"
        r"accountant|technician|developer|professor|lecturer|instructor"),
    (7, r"\bassistant\b|\bassociate\b|\baide\b|\bstaff\b"),
]
_STOP = {"of", "the", "and", "for", "to", "a", "in", "contact", "senior", "vice", "president", "director",
         "executive", "associate", "assistant", "interim", "dr", "office", "university", "chief", "officer",
         # words every unit shares: 'staff' tied the Education Department to the CIO's 'IT Staff', 'center'
         # tied a STEM center to the Center for Cybersecurity's CISO
         "department", "division", "faculty", "staff", "team", "center", "centre", "service", "program",
         "institute", "experience", "leadership", "member", "board", "council", "professor", "chair",
         "coordinator", "manager", "specialist", "head", "field", "general", "public", "affair", "operation",
         "initiative", "project", "strategic", "relation", "co", "deputy", "senior", "lead"}


def seniority(title: str | None) -> int:
    t = (title or "").lower()
    if re.search(r"\b(student|faculty|staff) (senate|government|council|association)\b", t):
        t = re.sub(r"\bpresident\b", "", t)  # 'President of the Faculty Senate' is not the president
    for level, pattern in LEVELS:
        if re.search(pattern, t):
            return level
    return 6


def _unit(p: dict) -> str:
    dept = re.sub(r"\s+", " ", (p.get("department") or "").strip().lower())
    if dept:
        return "dept:" + dept
    url = p.get("source_url") or ""
    return "page:" + (urlparse(url).path.rstrip("/") if url else "")


def _words(*texts: str | None) -> set[str]:
    return {w.rstrip("s") for t in texts for w in re.findall(r"[a-z]+", (t or "").lower())
            if len(w) > 2 and w not in _STOP}


def infer_org_chart(people: list[dict]) -> list[dict]:
    """[{name, title, department, level, manager, reason}] for employees, most senior first."""
    staff = [p for p in people if p.get("affiliation", "employee") == "employee" and p.get("name")]
    rows = [{"name": p["name"], "title": p.get("title"), "department": p.get("department"),
             "level": seniority(p.get("title")), "manager": None, "reason": "", "_unit": _unit(p)} for p in staff]
    execs = [r for r in rows if r["level"] <= 2]
    top = min(execs, key=lambda r: (r["level"], r["name"])) if execs else None

    units: dict[str, list[dict]] = {}
    for r in rows:
        units.setdefault(r["_unit"], []).append(r)
    for members in units.values():
        for r in members:
            senior = [c for c in members if c["level"] < r["level"]]
            if senior and r["title"]:
                boss = max(senior, key=lambda c: c["level"])
                r["manager"], r["reason"] = boss["name"], "closest more senior title in the same unit"
                continue
            if r is top:
                continue
            higher = [e for e in execs if e["level"] < r["level"] and e is not r]
            if not higher:
                continue
            mine = _words(r["title"], r["department"])
            best = max(higher, key=lambda e: (len(mine & _words(e["title"], e["department"])), e["level"]))
            if mine & _words(best["title"], best["department"]):
                r["manager"], r["reason"] = best["name"], "heads their unit; executive title covers the same area"
            elif top and top["level"] < r["level"] <= 4 and r["title"]:  # only senior unit heads are assumed
                r["manager"], r["reason"] = top["name"], "heads their unit; no closer executive found (assumed)"
    _break_cycles(rows)
    for r in rows:
        r.pop("_unit")
    return sorted(rows, key=lambda r: (r["level"], r["department"] or "", r["name"]))


def _break_cycles(rows: list[dict]) -> None:
    by_name = {r["name"]: r for r in rows}
    for r in rows:
        seen, cur = set(), r
        while cur and cur["manager"]:
            if cur["name"] in seen:
                cur["manager"], cur["reason"] = None, ""
                break
            seen.add(cur["name"])
            cur = by_name.get(cur["manager"])


def direct_reports(chart: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for r in chart:
        if r["manager"]:
            out.setdefault(r["manager"], []).append(r["name"])
    return out


def to_dot(chart: list[dict], max_nodes: int = 80) -> str:
    """Graphviz DOT for the chart, most senior people first, capped for readability."""
    keep = {r["name"] for r in chart[:max_nodes]}
    esc = lambda s: (s or "").replace('"', "'").replace("\\", "/")[:40]
    lines = ['digraph org {', 'rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#eef3fb", '
             'fontname="Helvetica", fontsize=10];']
    for r in chart:
        if r["name"] in keep:
            lines.append(f'"{esc(r["name"])}" [label="{esc(r["name"])}\\n{esc(r["title"])}"];')
    for r in chart:
        if r["manager"] in keep and r["name"] in keep:
            lines.append(f'"{esc(r["manager"])}" -> "{esc(r["name"])}";')
    lines.append("}")
    return "\n".join(lines)
