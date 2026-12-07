"""Map findings to MITRE ATT&CK techniques (Reconnaissance and the Initial Access they enable).

Each rule is a set of keywords matched against a finding's title, category and evidence. Rules are
deterministic so the same finding always gets the same techniques, including LLM-written findings.
Technique names follow ATT&CK v15 (https://attack.mitre.org/tactics/TA0043/).
"""

from __future__ import annotations

import re

TECHNIQUES = {
    "T1589": "Gather Victim Identity Information",
    "T1589.002": "Gather Victim Identity Information: Email Addresses",
    "T1589.003": "Gather Victim Identity Information: Employee Names",
    "T1590": "Gather Victim Network Information",
    "T1590.002": "Gather Victim Network Information: DNS",
    "T1591": "Gather Victim Org Information",
    "T1591.002": "Gather Victim Org Information: Business Relationships",
    "T1591.004": "Gather Victim Org Information: Identify Roles",
    "T1592.002": "Gather Victim Host Information: Software",
    "T1593": "Search Open Websites/Domains",
    "T1594": "Search Victim-Owned Websites",
    "T1596.003": "Search Open Technical Databases: Digital Certificates",
    "T1566": "Phishing",
    "T1566.001": "Phishing: Spearphishing Attachment",
    "T1566.004": "Phishing: Spearphishing Voice",
    "T1078": "Valid Accounts",
    "T1534": "Internal Spearphishing",
    "T1656": "Impersonation",
    "T1110.003": "Brute Force: Password Spraying",
    "T1133": "External Remote Services",
    "T1204.002": "User Execution: Malicious File",
}

# (keywords - any must appear, techniques)
RULES: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("spoof", "dmarc", "spf"), ("T1566", "T1656")),
    (("third-party services may send", "vendor", "supplier", "business relationship"), ("T1591.002", "T1656")),
    (("email address format", "email format", "predictable email"), ("T1589.002", "T1110.003")),
    (("email address", "staff email", "phone number", "direct phone"), ("T1589.002", "T1589.003", "T1566.004")),
    (("high-value", "executive", "finance", "help desk", "helpdesk", "payroll"), ("T1591.004", "T1566")),
    (("org chart", "organizational structure", "reporting line", "roles"), ("T1591.004",)),
    (("certificate transparency", "ct log"), ("T1596.003", "T1590")),
    (("remote access", "vpn"), ("T1133",)),
    (("internal ip", "dns"), ("T1590.002",)),
    (("software version", "software"), ("T1592.002", "T1204.002")),
    (("metadata", "author"), ("T1589.003",)),
    (("document", "handbook", "policy", "procedure"), ("T1594", "T1591")),
    (("password reset", "password", "mfa"), ("T1110.003",)),
    (("archive", "wayback", "removed page"), ("T1593",)),
    (("look-alike", "lookalike", "typosquat"), ("T1566", "T1656")),
    (("exposed service", "open port", "shodan"), ("T1590", "T1133")),
]


EVIDENCE_KEYWORDS = {"remote access", "vpn", "open port"}


def _has(text: str, kw: str) -> bool:
    """Keyword at a word start: 'spoof' matches 'spoofability', 'vpn' does not match 'provision'."""
    return re.search(r"\b" + re.escape(_flat(kw)), _flat(text)) is not None


def _flat(s: str) -> str:
    """Hyphens of any kind (LLMs often emit U+2011) become spaces: 'Help‑Desk' ~ 'help desk'."""
    return re.sub(r"[‐-―\-]+", " ", s)


def map_finding(finding: dict) -> list[str]:
    """ATT&CK technique IDs a finding supports, most specific first, no duplicates."""
    text = " ".join(str(finding.get(k) or "") for k in ("title", "category")).lower()
    evidence = str(finding.get("evidence") or "").lower()  # free text: only trusted for a few precise rules
    ids: list[str] = []
    for keywords, techniques in RULES:
        if any(_has(text, k) or (k in EVIDENCE_KEYWORDS and _has(evidence, k)) for k in keywords):
            ids += [t for t in techniques if t not in ids]
    if not ids and finding.get("category") == "people exposure":
        ids = ["T1589"]
    return ids


def label(technique_id: str) -> str:
    return f"{technique_id} {TECHNIQUES.get(technique_id, '')}".strip()


def annotate(findings: list[dict]) -> list[dict]:
    """Return findings with an 'attack' list of technique IDs added."""
    return [{**f, "attack": map_finding(f)} for f in findings]


def coverage(findings: list[dict]) -> list[tuple[str, int]]:
    """(technique label, number of findings) for every technique used, most common first."""
    counts: dict[str, int] = {}
    for f in findings:
        for t in f.get("attack") or map_finding(f):
            counts[t] = counts.get(t, 0) + 1
    return sorted(((label(t), n) for t, n in counts.items()), key=lambda x: (-x[1], x[0]))
