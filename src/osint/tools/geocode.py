"""Tool 1: Geocoding + nearby-organization lookup using OpenStreetMap (Nominatim + Overpass).

Both services are free and keyless, but have usage policies: identify yourself with a
User-Agent and keep to roughly one request per second.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import requests

from ..config import SETTINGS
from ..models import OrgCandidate

NOMINATIM = "https://nominatim.openstreetmap.org/search"
OVERPASS = "https://overpass-api.de/api/interpreter"


class GeocodeError(RuntimeError):
    pass


@dataclass
class GeocodeResult:
    lat: float
    lon: float
    display_name: str
    candidates: list[OrgCandidate] = field(default_factory=list)


def _headers() -> dict:
    return {"User-Agent": SETTINGS.user_agent}


def _haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _nominatim(query: str, limit: int = 5) -> list[dict]:
    resp = requests.get(
        NOMINATIM,
        params={"q": query, "format": "jsonv2", "extratags": 1, "addressdetails": 1, "limit": limit},
        headers=_headers(),
        timeout=SETTINGS.request_timeout,
    )
    resp.raise_for_status()
    return resp.json()


def _website_of(tags: dict | None) -> str | None:
    tags = tags or {}
    return tags.get("website") or tags.get("contact:website") or tags.get("url")


def _overpass_nearby(lat: float, lon: float, radius_m: int = 150) -> list[OrgCandidate]:
    """Named features with a website tag near the point (offices, shops, universities...)."""
    q = f"""
    [out:json][timeout:25];
    (
      nwr(around:{radius_m},{lat},{lon})["name"]["website"];
      nwr(around:{radius_m},{lat},{lon})["name"]["contact:website"];
    );
    out center tags 40;
    """
    resp = requests.post(OVERPASS, data={"data": q}, headers=_headers(), timeout=SETTINGS.request_timeout)
    resp.raise_for_status()
    out = []
    for el in resp.json().get("elements", []):
        tags = el.get("tags", {})
        elat = el.get("lat") or el.get("center", {}).get("lat")
        elon = el.get("lon") or el.get("center", {}).get("lon")
        dist = _haversine_m(lat, lon, elat, elon) if elat and elon else None
        category = next((f"{k}={tags[k]}" for k in ("office", "amenity", "shop", "building", "company") if k in tags), "")
        out.append(OrgCandidate(name=tags["name"], category=category, website=_website_of(tags),
                                distance_m=round(dist, 1) if dist is not None else None))
    return out


def geocode_address(address: str, company_name: str | None = None) -> GeocodeResult:
    """Resolve an address to coordinates and list organizations found there.

    Raises GeocodeError if the address cannot be located at all.
    """
    try:
        results = _nominatim(address)
    except requests.RequestException as e:
        raise GeocodeError(f"Geocoding service unavailable: {e}") from e
    if not results:
        raise GeocodeError(f"Address not found: {address!r}")

    top = results[0]
    lat, lon = float(top["lat"]), float(top["lon"])
    candidates: list[OrgCandidate] = []
    for r in results:
        if r.get("name"):
            candidates.append(OrgCandidate(
                name=r["name"], category=f"{r.get('category')}={r.get('type')}",
                website=_website_of(r.get("extratags")),
                distance_m=round(_haversine_m(lat, lon, float(r["lat"]), float(r["lon"])), 1),
            ))

    # If the user named the company, ask Nominatim for "<company>, <address>" too.
    if company_name:
        time.sleep(1)  # Nominatim usage policy: max 1 req/s
        try:
            for r in _nominatim(f"{company_name}, {address}", limit=3):
                if r.get("name"):
                    candidates.append(OrgCandidate(
                        name=r["name"], category=f"{r.get('category')}={r.get('type')}",
                        website=_website_of(r.get("extratags")),
                        distance_m=round(_haversine_m(lat, lon, float(r["lat"]), float(r["lon"])), 1),
                    ))
        except requests.RequestException:
            pass  # non-fatal: we still have the address result

    try:
        candidates.extend(_overpass_nearby(lat, lon))
    except requests.RequestException:
        pass  # Overpass is often busy; nearby lookup is a bonus, not required

    # De-duplicate by name, keep the entry that has a website / is closest.
    best: dict[str, OrgCandidate] = {}
    for c in candidates:
        key = c.name.lower()
        cur = best.get(key)
        if cur is None or (c.website and not cur.website):
            best[key] = c
    ordered = sorted(best.values(), key=lambda c: (c.website is None, c.distance_m or 0))
    return GeocodeResult(lat=lat, lon=lon, display_name=top.get("display_name", address), candidates=ordered)
