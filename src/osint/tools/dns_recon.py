"""Tool 5: Passive email-security posture via public DNS (DNS-over-HTTPS, no extra dependency).

Looks up MX, SPF and DMARC records for the target domain, then rates how easily an attacker
could send mail that appears to come from it. Queries go to a public resolver (Cloudflare,
falling back to Google), never to the target's own servers.
"""

from __future__ import annotations

import re

import requests

from .. import cancel
from ..audit import AUDIT
from ..config import SETTINGS

RESOLVERS = ["https://cloudflare-dns.com/dns-query", "https://dns.google/resolve"]

MX_PROVIDERS = {
    "Microsoft 365": ("protection.outlook.com", "mail.protection.outlook.com"),
    "Google Workspace": ("google.com", "googlemail.com"),
    "Proofpoint": ("pphosted.com", "ppe-hosted.com"),
    "Mimecast": ("mimecast.com",),
    "Barracuda": ("barracudanetworks.com",),
    "Cisco Secure Email": ("iphmx.com",),
    "Zoho": ("zoho.com",),
}


# SPF include -> service that is allowed to send mail as the target (useful pretext material)
SPF_VENDORS = {
    "_spf.google.com": "Google Workspace", "spf.protection.outlook.com": "Microsoft 365",
    "technolutions.net": "Slate CRM (Technolutions)", "sendgrid.net": "SendGrid", "mcsv.net": "Mailchimp",
    "servers.mcsv.net": "Mailchimp", "mailgun.org": "Mailgun", "amazonses.com": "Amazon SES",
    "_spf.salesforce.com": "Salesforce", "mail.zendesk.com": "Zendesk", "hubspotemail.net": "HubSpot",
    "spf.mandrillapp.com": "Mandrill (Mailchimp)", "_spf.qualtrics.com": "Qualtrics", "docusign.net": "DocuSign",
    "spf.constantcontact.com": "Constant Contact", "emsd1.com": "Emma", "_spf.blackbaud.com": "Blackbaud",
    "spf.freshdesk.com": "Freshdesk", "servicenow.com": "ServiceNow", "pphosted.com": "Proofpoint",
    "mimecast.com": "Mimecast", "_spf.workday.com": "Workday", "spf.ellucian.com": "Ellucian",
    "instructure.com": "Canvas (Instructure)", "_spf.atlassian.net": "Atlassian",
}


def spf_vendors(includes: list[str]) -> list[str]:
    out = []
    for inc in includes:
        inc = inc.lower().rstrip(".")
        name = next((v for k, v in SPF_VENDORS.items() if inc == k or inc.endswith("." + k) or inc.endswith(k)), None)
        out.append(f"{name} ({inc})" if name else inc)
    return out


class DNSLookupError(RuntimeError):
    pass


def doh_query(name: str, rtype: str) -> list[str]:
    """Return record data strings for name/type. Raises DNSLookupError if every resolver fails."""
    last = None
    for url in RESOLVERS:
        try:
            r = cancel.run(requests.get, url, params={"name": name, "type": rtype},
                           headers={"accept": "application/dns-json", "User-Agent": SETTINGS.user_agent},
                           timeout=10)
            AUDIT.record("third-party", f"{name} {rtype}", f"HTTP {r.status_code}", service=f"DNS ({url})")
            r.raise_for_status()
            data = r.json()
            if data.get("Status") not in (0, 3):  # 0 = NOERROR, 3 = NXDOMAIN (valid "no record")
                raise DNSLookupError(f"DNS status {data.get('Status')}")
            return [a["data"].strip('"').replace('" "', "") for a in data.get("Answer", [])
                    if a.get("type") == {"MX": 15, "TXT": 16}.get(rtype, a.get("type"))]
        except (requests.RequestException, ValueError, DNSLookupError) as e:
            last = e
    raise DNSLookupError(f"DNS lookup failed for {name} {rtype}: {last}")


def _provider(mx_hosts: list[str]) -> str:
    joined = " ".join(mx_hosts).lower()
    for name, needles in MX_PROVIDERS.items():
        if any(n in joined for n in needles):
            return name
    return "Self-hosted / other" if mx_hosts else "None (no MX records)"


def parse_spf(txts: list[str]) -> dict:
    spf = [t for t in txts if t.lower().startswith("v=spf1")]
    if not spf:
        return {"record": None, "all": None, "includes": []}
    rec = spf[0]
    m = re.search(r"([~\-?+])all\b", rec)
    return {"record": rec, "all": m.group(1) + "all" if m else None,
            "includes": re.findall(r"include:(\S+)", rec), "multiple": len(spf) > 1}


def parse_dmarc(txts: list[str]) -> dict:
    rec = next((t for t in txts if t.lower().startswith("v=dmarc1")), None)
    if not rec:
        return {"record": None, "policy": None, "pct": None, "rua": None}
    tags = dict(kv.strip().split("=", 1) for kv in rec.split(";") if "=" in kv)
    tags = {k.strip().lower(): v.strip() for k, v in tags.items()}
    return {"record": rec, "policy": tags.get("p", "").lower() or None, "pct": int(tags.get("pct", "100") or 100),
            "subdomain_policy": tags.get("sp", "").lower() or None, "rua": tags.get("rua")}


def rate_spoofability(spf: dict, dmarc: dict) -> tuple[str, list[str]]:
    """Return (rating, reasons). Rating: high | medium | low (how easy spoofing is)."""
    reasons = []
    if not dmarc["record"]:
        reasons.append("No DMARC record - receivers get no instruction to reject spoofed mail.")
    elif dmarc["policy"] == "none":
        reasons.append("DMARC policy is p=none (monitor only) - spoofed mail is still delivered.")
    elif dmarc["policy"] == "quarantine":
        reasons.append("DMARC p=quarantine - spoofed mail tends to land in spam.")
    elif dmarc["policy"] == "reject":
        reasons.append("DMARC p=reject - spoofed mail should be rejected.")
    if dmarc.get("pct") is not None and dmarc["pct"] < 100 and dmarc["policy"] in ("quarantine", "reject"):
        reasons.append(f"DMARC only applies to {dmarc['pct']}% of mail.")
    if not spf["record"]:
        reasons.append("No SPF record.")
    elif spf["all"] in ("+all", "?all", None):
        reasons.append(f"SPF ends with {spf['all'] or 'no all mechanism'} - effectively permits any sender.")
    elif spf["all"] == "~all":
        reasons.append("SPF soft-fail (~all).")
    if spf.get("multiple"):
        reasons.append("Multiple SPF records (invalid - SPF will permerror).")

    if not dmarc["record"] or dmarc["policy"] == "none" or not spf["record"] or spf["all"] in ("+all", "?all"):
        rating = "high"
    elif dmarc["policy"] == "quarantine" or (dmarc.get("pct") or 100) < 100:
        rating = "medium"
    else:
        rating = "low"
    return rating, reasons


def hardening_steps(spf: dict, dmarc: dict) -> list[str]:
    """The fixes this domain actually needs, in the order to make them (none for a hardened domain)."""
    steps = []
    policy = dmarc.get("policy")
    if not dmarc.get("record"):
        steps.append("Publish a DMARC record (start with p=none and a rua= report address, then move to p=reject).")
    elif policy == "none":
        steps.append("Move DMARC from p=none to p=quarantine, then p=reject, once the aggregate reports are clean.")
    elif policy == "quarantine":
        steps.append("Move DMARC from p=quarantine to p=reject after reviewing the aggregate reports.")
    if dmarc.get("record") and (dmarc.get("pct") or 100) < 100:
        steps.append(f"Raise DMARC pct from {dmarc['pct']} to 100.")
    if dmarc.get("record") and not dmarc.get("rua"):
        steps.append("Add a rua= address to DMARC so spoofing attempts are reported.")
    if not spf.get("record"):
        steps.append("Publish an SPF record listing the real senders and ending with -all.")
    elif spf.get("all") in ("+all", "?all", None):
        steps.append(f"End SPF with -all instead of {spf.get('all') or 'no all mechanism'}.")
    elif spf.get("all") == "~all":
        steps.append("Tighten SPF from ~all to -all once every legitimate sender is listed.")
    if spf.get("multiple"):
        steps.append("Merge the multiple SPF records into one (more than one makes SPF fail).")
    return steps


def email_security(domain: str) -> dict:
    """Full posture for a registered domain. Raises DNSLookupError if DNS is unreachable."""
    mx_raw = doh_query(domain, "MX")
    mx_hosts = sorted({m.split()[-1].rstrip(".").lower() for m in mx_raw if m.split()})
    spf = parse_spf(doh_query(domain, "TXT"))
    dmarc = parse_dmarc(doh_query(f"_dmarc.{domain}", "TXT"))
    rating, reasons = rate_spoofability(spf, dmarc)
    return {"domain": domain, "mx": mx_hosts, "provider": _provider(mx_hosts), "spf": spf, "dmarc": dmarc,
            "senders": spf_vendors(spf.get("includes", [])), "spoofability": rating, "reasons": reasons}
