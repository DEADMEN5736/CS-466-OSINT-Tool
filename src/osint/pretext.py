"""Defensive pretext analysis: which social-engineering scenarios the collected data makes credible.

For each high-value group that has reachable people, describe the *scenario* an attacker would most
likely use, the evidence from this run that would make it convincing, and the controls and training
that defeat it. This is for the client's defenders (awareness training, process fixes); it never
writes phishing messages or scripts.
"""

from __future__ import annotations

import re

from .analysis import high_value_targets

# group -> (scenario, base defenses, ATT&CK techniques)
PLAYBOOK = {
    "IT / privileged access": (
        "Caller or email posing as a colleague or vendor asks IT/help desk staff for a password or MFA reset, "
        "remote-access approval or an emergency software install.",
        ["Help desk verifies identity out of band (call back on the directory number, manager approval) "
         "before any reset", "Phishing-resistant MFA (FIDO2) for admin accounts",
         "Vishing drills for help-desk staff"],
        ["T1566.004", "T1656", "T1078"]),
    "Finance / payments": (
        "Invoice or bank-detail change request that appears to come from a known vendor or executive "
        "(business email compromise), often marked urgent.",
        ["Confirm every payee or bank-detail change by calling a number already on file",
         "Dual approval for new payees and urgent payments", "DMARC p=reject so the domain cannot be spoofed"],
        ["T1566", "T1656", "T1534"]),
    "HR / personnel data": (
        "Request for W-2s, payroll records or direct-deposit changes posing as an employee or executive; "
        "fake job applications carrying malicious attachments.",
        ["Direct-deposit changes only through the self-service portal with MFA",
         "Never send employee tax or payroll data by email on request",
         "Open applicant attachments in a sandboxed viewer"],
        ["T1566.001", "T1656"]),
    "Executive": (
        "Whaling: a message to or impersonating an executive (board matter, legal request, media enquiry) to "
        "get a wire transfer, sensitive files or credentials.",
        ["Out-of-band verification of any executive request involving money or data",
         "Executive-specific phishing training", "Monitor for look-alike domains and display-name spoofing"],
        ["T1566", "T1656"]),
    "Executive support": (
        "Assistants act on an executive's behalf, so a message 'from' the executive asking them to buy gift "
        "cards, share calendars or forward documents is a common lure.",
        ["Agreed verification phrase or call-back for unusual requests from executives",
         "Limit delegated mailbox and calendar access", "Targeted training for assistants"],
        ["T1566", "T1656"]),
}

DOC_SIGNALS = {
    "password reset": r"password[- ]?reset|reset (your|a|the)? ?password",
    "help desk procedure": r"help ?desk|service desk",
    "remote access / VPN": r"\bvpn\b|remote access",
    "MFA / two-factor": r"\bmfa\b|multi-?factor|two-?factor|duo\b",
    "payment / purchasing process": r"purchase order|invoice|reimburse|vendor (setup|form)|payment",
}


def _doc_signals(documents: list[dict]) -> dict[str, list[str]]:
    """{signal: [document titles]} for procedures the documents describe."""
    out: dict[str, list[str]] = {}
    for d in documents:
        text = " ".join([d.get("title") or "", d.get("summary") or "", *d.get("security_relevant_items", [])]).lower()
        for name, pattern in DOC_SIGNALS.items():
            if re.search(pattern, text):
                out.setdefault(name, []).append(d.get("title") or d.get("url", ""))
    return out


def pretext_risks(state: dict) -> list[dict]:
    """One entry per high-value group with reachable people, most exposed group first."""
    people = state.get("employees", [])
    sec = state.get("email_security") or {}
    fmt = state.get("email_format") or {}
    signals = _doc_signals(state.get("documents", []))
    out = []
    for group, members in high_value_targets(people).items():
        reachable = [p for p in members if p.get("email") or p.get("phone")]
        if not reachable or group not in PLAYBOOK:
            continue
        scenario, defenses, techniques = PLAYBOOK[group]
        evidence = [f"{len(reachable)} of {len(members)} people in this group have a published email or phone "
                    f"(e.g. {', '.join(p['name'] for p in reachable[:3])})"]
        if sec.get("spoofability") in ("high", "medium"):
            evidence.append(f"email spoofability is {sec['spoofability']} (DMARC {sec.get('dmarc', {}).get('policy') or 'missing'})")
        if fmt.get("pattern") and fmt.get("confidence", 0) >= 0.5:
            evidence.append(f"addresses follow a predictable format ({fmt.get('description')})")
        relevant = {"IT / privileged access": ("password reset", "help desk procedure", "remote access / VPN",
                                               "MFA / two-factor"),
                    "Finance / payments": ("payment / purchasing process",)}.get(group, ())
        for sig in relevant:
            if sig in signals:
                evidence.append(f"public documents describe the {sig} ({', '.join(signals[sig][:2])}), "
                                "which lets a caller sound like an insider")
        out.append({"group": group, "people": len(members), "reachable": len(reachable),
                    "likelihood": "high" if len(evidence) >= 3 else "medium" if len(evidence) == 2 else "low",
                    "scenario": scenario, "evidence": evidence, "defenses": defenses, "attack": techniques})
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(out, key=lambda r: (order[r["likelihood"]], -r["reachable"]))
