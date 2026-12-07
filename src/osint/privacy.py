"""Data minimisation: redacted copies of a run for sharing, and automatic deletion of old runs.

A recon report is a list of real people's contact details. The full report goes to whoever needs it
for the engagement; the redacted copy is for everyone else (slides, status updates, a class demo):
names, roles and findings stay, while emails, phones, photos and social links are masked.
"""

from __future__ import annotations

import re
import shutil
import time
from pathlib import Path

EMAIL_ANY = re.compile(r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")
PHONE_ANY = re.compile(r"(?:\+?1[\s.-]?)?\(?\b\d{3}\)?[\s.-]?\d{3}[\s.-](\d{4})\b")

PERSON_FIELDS_MASKED = ("email", "email_inferred", "phone")
PERSON_FIELDS_REMOVED = ("photo_url", "photo_file", "photo_source", "social_links", "profile_url", "location")


def mask_email(text: str) -> str:
    """'jdoe@x.edu' -> 'j***@x.edu' (the domain stays: the address format is itself a finding)."""
    return EMAIL_ANY.sub(lambda m: f"{m.group(1)}***@{m.group(2)}", text)


def mask_phone(text: str) -> str:
    """'(309) 677-1234' -> '***-***-1234'."""
    return PHONE_ANY.sub(lambda m: f"***-***-{m.group(1)}", text)


def redact_text(text):
    return mask_phone(mask_email(text)) if isinstance(text, str) else text


def _redact_any(value):
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [_redact_any(v) for v in value]
    if isinstance(value, dict):
        return {k: _redact_any(v) for k, v in value.items()}
    return value


def redact_person(p: dict) -> dict:
    out = {k: v for k, v in p.items() if k not in PERSON_FIELDS_REMOVED}
    for k in PERSON_FIELDS_MASKED:
        if out.get(k):
            out[k] = redact_text(out[k])
    return out


def redact_state(state: dict) -> dict:
    """Copy of a run safe to share more widely. Free text (findings, summaries, logs) is masked too."""
    out = _redact_any({k: v for k, v in state.items() if k not in ("employees", "corpus", "audit")})
    out["employees"] = [redact_person(p) for p in state.get("employees", [])]
    out["redacted"] = True
    return out


def purge_old_runs(output_dir: Path, days: float) -> list[str]:
    """Delete saved reports, run files and RAG indexes older than `days` (0 or less: keep everything).

    Only files this tool creates are touched: output/osint_*.{xlsx,docx,json}, output/indexes/* and the
    photo copies in output/photos (a photo a recent run still uses is newer: reuse refreshes its time).
    Caches expire on their own and are left alone.
    """
    if days <= 0:
        return []
    cutoff = time.time() - days * 86400
    removed = []
    out = Path(output_dir)
    photos = list((out / "photos").glob("*")) if (out / "photos").is_dir() else []
    for f in list(out.glob("osint_*.xlsx")) + list(out.glob("osint_*.docx")) + list(out.glob("osint_*.json")) + photos:
        try:
            if f.stat().st_mtime < cutoff:
                f.unlink()
                removed.append(f"photos/{f.name}" if f.parent.name == "photos" else f.name)
        except OSError:
            pass
    idx = out / "indexes"
    if idx.is_dir():
        for d in idx.iterdir():
            try:
                if d.is_dir() and d.stat().st_mtime < cutoff:
                    shutil.rmtree(d, ignore_errors=True)
                    removed.append(f"indexes/{d.name}")
            except OSError:
                pass
    return removed
