"""Change alerts for scheduled re-scans.

A one-off scan is a snapshot; exposure changes as staff join, pages are edited and DNS records move.
`rescan.py` re-runs the workflow (e.g. weekly from Windows Task Scheduler or cron), compares the
result with the previous scan of the same domain (osint/history.py) and, when something that matters
changed, writes an alert file and optionally posts it to a chat webhook.

What counts as an alert is deliberately narrow, so a scheduled job is not noisy:
  * new or removed staff (only on pages that were actually re-read), changed emails/phones/titles
  * new or removed documents
  * email-security posture changes (SPF/DMARC/spoofability)
  * new findings, or findings whose severity went up
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import requests

SEVERITY = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
WEBHOOK = os.getenv("OSINT_ALERT_WEBHOOK", "").strip()  # Slack/Teams/Discord-style incoming webhook URL


def finding_changes(old: dict, new: dict) -> list[str]:
    """New findings and severity increases, by title."""
    before = {f["title"]: f.get("severity") for f in (old.get("summary") or {}).get("findings", [])}
    out = []
    for f in (new.get("summary") or {}).get("findings", []):
        prev = before.get(f["title"])
        if prev is None:
            out.append(f"New finding [{f.get('severity')}]: {f['title']}")
        elif SEVERITY.get(f.get("severity"), 9) < SEVERITY.get(prev, 9):
            out.append(f"Severity up ({prev} -> {f.get('severity')}): {f['title']}")
    return out


def alert_lines(changes: dict, old: dict | None, new: dict) -> list[str]:
    """Human-readable alert lines; empty when nothing alert-worthy changed."""
    lines = []
    for key, label in (("people_added", "New staff listed"), ("people_removed", "Staff no longer listed")):
        if changes.get(key):
            lines.append(f"{label} ({len(changes[key])}): " + ", ".join(changes[key][:15]))
    for c in changes.get("people_changed", [])[:20]:
        lines.append(f"Changed {c['field']} for {c['name']}: {c['old']} -> {c['new']}")
    if changes.get("documents_added"):
        lines.append(f"New documents ({len(changes['documents_added'])}): " + ", ".join(changes["documents_added"][:8]))
    if changes.get("documents_removed"):
        lines.append(f"Documents removed ({len(changes['documents_removed'])}): "
                     + ", ".join(changes["documents_removed"][:8]))
    for c in changes.get("email_security_changes", []):
        lines.append(f"Email security {c['field']}: {c['old']} -> {c['new']}")
    if old:
        lines += finding_changes(old, new)
    return lines


def write_alert(output_dir: Path, new: dict, lines: list[str]) -> Path:
    target = (new.get("target") or {}).get("name", "target")
    domain = (new.get("scope_domain") or "target").replace(".", "_")
    path = Path(output_dir) / "alerts" / f"{domain}_{datetime.now():%Y%m%d_%H%M%S}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = [f"# OSINT change alert: {target}", "",
            f"Scan: {datetime.now():%Y-%m-%d %H:%M} · report: {new.get('report_path', '')}", ""]
    body += [f"- {line}" for line in lines]
    path.write_text("\n".join(body) + "\n", encoding="utf-8")
    return path


def post_webhook(text: str, url: str = WEBHOOK) -> bool:
    """POST {"text": ...} (accepted by Slack, Teams workflows and Mattermost; Discord reads 'content')."""
    if not url:
        return False
    try:
        r = requests.post(url, data=json.dumps({"text": text[:3500], "content": text[:1900]}),
                          headers={"Content-Type": "application/json"}, timeout=15)
        return r.status_code < 300
    except requests.RequestException:
        return False
