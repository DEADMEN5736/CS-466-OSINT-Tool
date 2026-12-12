"""Tool 6: Passive subdomain discovery from Certificate Transparency logs (crt.sh, Cert Spotter fallback).

Every publicly trusted TLS certificate is logged, so the names on them reveal hosts such as
vpn., sso., portal. or staging. without sending a single packet to the target.
"""

from __future__ import annotations

import os
import re

import requests

from .. import cancel
from ..audit import AUDIT
from ..config import SETTINGS

CRTSH = "https://crt.sh/"
CERTSPOTTER = "https://api.certspotter.com/v1/issuances"
# Cert Spotter's free API returns 100 certificates per page and allows few unauthenticated requests per
# hour, so only a few pages are read. An optional key (free account) raises the limits.
CERTSPOTTER_PAGES = int(os.getenv("OSINT_CERTSPOTTER_PAGES", "5"))
CERTSPOTTER_KEY = os.getenv("CERTSPOTTER_API_KEY", "").strip()

# Keywords that make a host interesting for an external assessment, with a short reason.
INTERESTING = {
    "vpn": "remote access", "remote": "remote access", "citrix": "remote access", "rdp": "remote access",
    "gateway": "remote access", "sso": "single sign-on", "login": "authentication", "auth": "authentication",
    "idp": "identity provider", "adfs": "identity provider", "okta": "identity provider",
    "mail": "mail", "webmail": "mail", "owa": "mail", "exchange": "mail", "smtp": "mail",
    "portal": "portal", "admin": "administration", "dev": "non-production", "test": "non-production",
    "stage": "non-production", "staging": "non-production", "qa": "non-production", "uat": "non-production",
    "sandbox": "non-production", "beta": "non-production", "jenkins": "CI/CD", "gitlab": "source code",
    "git": "source code", "jira": "ticketing", "confluence": "wiki", "wiki": "wiki", "helpdesk": "help desk",
    "servicedesk": "help desk", "support": "help desk", "ftp": "file transfer", "sftp": "file transfer",
    "backup": "backup", "db": "database", "sql": "database", "api": "API", "intranet": "intranet",
    "hr": "HR system", "payroll": "HR system", "erp": "ERP", "banner": "student information system",
    "canvas": "learning management", "moodle": "learning management", "blackboard": "learning management",
}


class SubdomainError(RuntimeError):
    pass


def _in_domain(names, domain: str) -> set[str]:
    out = set()
    for n in names:
        n = str(n).strip().lower().lstrip("*.")
        if n == domain or n.endswith("." + domain):
            out.add(n)
    return out


def fetch_certspotter_names(domain: str, timeout: float = 30) -> set[str]:
    """DNS names from Cert Spotter (SSLMate), used when crt.sh is down. Raises SubdomainError."""
    headers = {"User-Agent": SETTINGS.user_agent}
    if CERTSPOTTER_KEY:
        headers["Authorization"] = f"Bearer {CERTSPOTTER_KEY}"
    params = {"domain": domain, "include_subdomains": "true", "expand": "dns_names"}
    names: set[str] = set()
    for page in range(max(1, CERTSPOTTER_PAGES)):
        try:
            r = cancel.run(requests.get, CERTSPOTTER, params=params, headers=headers, timeout=timeout)
        except requests.RequestException as e:
            if names:
                break  # keep what the earlier pages gave
            raise SubdomainError(f"Cert Spotter lookup failed: {e}") from e
        AUDIT.record("third-party", f"certificates for *.{domain} (page {page + 1})", f"HTTP {r.status_code}",
                     service="Cert Spotter (Certificate Transparency)")
        if r.status_code != 200:
            if names:
                break  # e.g. 429 after a few pages: partial results are still useful
            raise SubdomainError(f"Cert Spotter lookup failed: HTTP {r.status_code}")
        try:
            rows = r.json()
        except ValueError as e:
            raise SubdomainError(f"Cert Spotter returned invalid JSON: {e}") from e
        for row in rows:
            names |= _in_domain(row.get("dns_names") or [], domain)
        if len(rows) < 100 or not rows[-1].get("id"):
            break
        params["after"] = rows[-1]["id"]
    return names


def fetch_ct_names(domain: str, timeout: float = 45) -> set[str]:
    """All DNS names on certificates for *.domain: crt.sh, or Cert Spotter if crt.sh fails.
    Raises SubdomainError when both fail."""
    try:
        return fetch_crtsh_names(domain, timeout)
    except SubdomainError as first:
        try:
            names = fetch_certspotter_names(domain)
        except SubdomainError as second:
            raise SubdomainError(f"{first}; {second}") from second
        if not names:
            raise SubdomainError(f"{first}; Cert Spotter returned no names")
        return names


def fetch_crtsh_names(domain: str, timeout: float = 45) -> set[str]:
    """All DNS names on certificates for *.domain from crt.sh. Raises SubdomainError on failure."""
    try:
        r = cancel.run(requests.get, CRTSH, params={"q": f"%.{domain}", "output": "json"},  # often slow
                       headers={"User-Agent": SETTINGS.user_agent}, timeout=timeout)
        AUDIT.record("third-party", f"certificates for %.{domain}", f"HTTP {r.status_code}",
                     service="crt.sh (Certificate Transparency)")
        r.raise_for_status()
        rows = r.json()
    except (requests.RequestException, ValueError) as e:
        raise SubdomainError(f"crt.sh lookup failed: {e}") from e
    names: set[str] = set()
    for row in rows:
        names |= _in_domain(str(row.get("name_value", "")).splitlines(), domain)
    return names


def classify(names: set[str], domain: str) -> list[dict]:
    """[{host, tags}] sorted with interesting hosts first."""
    out = []
    for host in sorted(names):
        labels = re.split(r"[.\-]", host[: -len(domain)].rstrip(".")) if host != domain else []
        tags = sorted({INTERESTING[l] for l in labels if l in INTERESTING})
        out.append({"host": host, "tags": tags})
    return sorted(out, key=lambda h: (not h["tags"], h["host"]))


def resolve_public(hosts: list[str], workers: int = 8) -> dict[str, list[str] | None]:
    """{host: [IPv4s]} as the *public* internet sees them (DNS-over-HTTPS, not the local resolver,
    which on the target's own network may answer with internal addresses). None = lookup failed."""
    import ipaddress
    from concurrent.futures import ThreadPoolExecutor

    from .dns_recon import DNSLookupError, doh_query

    def one(host: str) -> list[str] | None:
        try:
            answers = doh_query(host, "A")
        except DNSLookupError:
            return None
        ips = []
        for a in answers:  # answers may include CNAME targets; keep the addresses
            try:
                ips.append(str(ipaddress.ip_address(a)))
            except ValueError:
                pass
        return ips

    with ThreadPoolExecutor(workers) as ex:
        return dict(zip(hosts, ex.map(one, hosts)))


def enumerate_subdomains(domain: str, resolve_limit: int = 60) -> dict:
    names = fetch_ct_names(domain)
    hosts = classify(names, domain)
    interesting = [h for h in hosts if h["tags"]]
    resolved = resolve_public([h["host"] for h in interesting[:resolve_limit]])
    import ipaddress

    for h in interesting[:resolve_limit]:
        ips = resolved.get(h["host"])
        h["ips"] = ips
        h["live"] = None if ips is None else bool(ips)  # None = unknown (lookup failed)
        h["private_ips"] = [ip for ip in ips or [] if not ipaddress.ip_address(ip).is_global]
    return {"count": len(hosts), "hosts": hosts, "interesting": interesting,
            "live": sum(1 for h in interesting if h.get("live")),
            "stale": sum(1 for h in interesting if h.get("live") is False)}
