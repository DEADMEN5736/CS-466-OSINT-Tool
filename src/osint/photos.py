"""Keep a local copy of each person's photo so the report never makes the analyst's browser fetch it.

Without this, the photo gallery loads every image straight from the target's web server (or Gravatar)
each time the report is opened: the target sees the analyst's browser, and those requests appear
nowhere in the audit log. Here photos are downloaded once, during the run:
  * on the target's site: through the scoped fetcher (scope, robots.txt, rate limit, audit log, cache),
  * from Gravatar: one audited third-party request, the service already used to find the photo,
  * anywhere else: not downloaded (the gallery shows a link instead).
Files go to output/photos/<sha1 of the URL>.<ext>, so reruns and other runs reuse them.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from urllib.parse import urlparse

import requests

from . import cancel
from .audit import AUDIT
from .config import SETTINGS

PHOTO_DOWNLOADS = int(os.getenv("OSINT_PHOTO_DOWNLOADS", "80"))  # per run, most exposed first; 0 disables
MAX_PHOTO_BYTES = 3 * 1024 * 1024
EXTENSIONS = {"image/jpeg": ".jpg", "image/jpg": ".jpg", "image/png": ".png", "image/webp": ".webp",
              "image/gif": ".gif"}
GRAVATAR_HOSTS = {"gravatar.com", "www.gravatar.com", "secure.gravatar.com", "0.gravatar.com"}


def photo_dir() -> Path:
    return SETTINGS.output_dir / "photos"


def _existing(url: str) -> Path | None:
    stem = hashlib.sha1(url.encode()).hexdigest()
    for ext in set(EXTENSIONS.values()):
        p = photo_dir() / f"{stem}{ext}"
        if p.exists() and p.stat().st_size > 0:
            try:
                os.utime(p)  # still in use: keep it out of the retention purge
            except OSError:
                pass
            return p
    return None


def _save(url: str, content_type: str, body: bytes) -> Path | None:
    ext = EXTENSIONS.get((content_type or "").split(";")[0].strip().lower())
    if not ext or not body or len(body) > MAX_PHOTO_BYTES:
        return None  # not an image (an HTML error page, an SVG icon...) or too big
    path = photo_dir() / f"{hashlib.sha1(url.encode()).hexdigest()}{ext}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


def _download_gravatar(url: str) -> tuple[str, bytes]:
    # No redirects: Gravatar answers a missing avatar with a 302 to the URL in the 'd=' parameter, and a
    # photo URL copied from a target page can name any host there (an internal address, too).
    r = cancel.run(requests.get, url, headers={"User-Agent": SETTINGS.user_agent}, timeout=15,
                   allow_redirects=False)
    AUDIT.record("third-party", url, f"HTTP {r.status_code}", "photo copy", service="Gravatar")
    r.raise_for_status()
    return r.headers.get("Content-Type", ""), r.content[:MAX_PHOTO_BYTES + 1]


def download_photos(people: list[dict], fetcher, in_scope, order_key=None, limit: int | None = None
                    ) -> tuple[list[dict], list[str], list[str]]:
    """Save photos of `people` locally. Returns ([{name, photo_file}], log, errors).

    `fetcher` is the run's scoped fetcher, `in_scope(url)` says whether a URL is on the target's site, and
    `order_key` sorts who goes first when the limit is reached (most exposed first)."""
    limit = PHOTO_DOWNLOADS if limit is None else limit
    todo = [p for p in people if p.get("photo_url") and not p.get("photo_file")]
    if order_key:
        todo.sort(key=order_key)
    updates, errors = [], []
    counts = {"saved": 0, "reused": 0, "off_site": 0, "failed": 0}
    for p in todo:
        cancel.check()
        url = p["photo_url"]
        path = _existing(url)
        if path:
            counts["reused"] += 1
        elif counts["saved"] + counts["failed"] >= limit:
            continue
        else:
            host = (urlparse(url).hostname or "").lower()
            try:
                if in_scope(url):
                    r = fetcher.get(url)
                    content_type, body = r.headers.get("Content-Type", ""), r.content
                elif host in GRAVATAR_HOSTS:
                    content_type, body = _download_gravatar(url)
                else:
                    counts["off_site"] += 1
                    continue
                path = _save(url, content_type, body)
            except Exception as e:  # a missing photo must never cost the rest of the run
                errors.append(f"Photo download failed for {p['name']}: {e}")
            if not path:
                counts["failed"] += 1
                continue
            counts["saved"] += 1
        updates.append({"name": p["name"], "photo_file": str(path)})
    log = [f"Photos: saved {counts['saved']} local copies, reused {counts['reused']}"
           + (f", {counts['failed']} failed" if counts["failed"] else "")
           + (f", {counts['off_site']} hosted elsewhere (not downloaded)" if counts["off_site"] else "")
           + "; the report shows these files instead of loading the images from the site."] if todo else []
    return updates, log, errors
