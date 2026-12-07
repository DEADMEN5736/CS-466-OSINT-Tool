"""Tool 6: Passive subdomain discovery from Certificate Transparency logs (crt.sh).

Every publicly trusted TLS certificate is logged, so the names on them reveal hosts such as
vpn., sso., portal. or staging. without sending a single packet to the target.
"""

from __future__ import annotations

import re

import requests

from ..config import SETTINGS

CRTSH = "https://crt.sh/"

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


def fetch_ct_names(domain: str, timeout: float = 45) -> set[str]:
    """All DNS names on certificates for *.domain. Raises SubdomainError on failure."""
    try:
        r = requests.get(CRTSH, params={"q": f"%.{domain}", "output": "json"},
                         headers={"User-Agent": SETTINGS.user_agent}, timeout=timeout)
        r.raise_for_status()
        rows = r.json()
    except (requests.RequestException, ValueError) as e:
        raise SubdomainError(f"crt.sh lookup failed: {e}") from e
    names = set()
    for row in rows:
        for n in str(row.get("name_value", "")).splitlines():
            n = n.strip().lower().lstrip("*.")
            if n == domain or n.endswith("." + domain):
                names.add(n)
    return names


def classify(names: set[str], domain: str) -> list[dict]:
    """[{host, tags}] sorted with interesting hosts first."""
    out = []
    for host in sorted(names):
        labels = re.split(r"[.\-]", host[: -len(domain)].rstrip(".")) if host != domain else []
        tags = sorted({INTERESTING[l] for l in labels if l in INTERESTING})
        out.append({"host": host, "tags": tags})
    return sorted(out, key=lambda h: (not h["tags"], h["host"]))


def enumerate_subdomains(domain: str) -> dict:
    names = fetch_ct_names(domain)
    hosts = classify(names, domain)
    return {"count": len(hosts), "hosts": hosts, "interesting": [h for h in hosts if h["tags"]]}
