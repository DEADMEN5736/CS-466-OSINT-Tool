"""Associate profile photos and social-media links on a page with the people the LLM extracted.

Everything here is deterministic DOM analysis of pages already fetched from the in-scope site,
so nothing is guessed and no third-party site is contacted. Signals used to link an image/link
to a person:
  * DOM proximity - the smallest "card" element that contains the person's name and the
    image/link, as long as that card does not also name another person
  * alt text / anchor text mentioning the name
  * filename / URL slug containing the person's name (e.g. bacon_amy.jpg, linkedin.com/in/amy-bacon)
  * single-profile pages - a page about exactly one person
"""

from __future__ import annotations

import re
import unicodedata
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Tag

SOCIAL_PATTERNS = {
    # network: (personal-profile regex, organization-account regex)
    "linkedin": (r"linkedin\.com/in/[^/?#]+", r"linkedin\.com/(company|school|showcase)/[^/?#]+"),
    "x/twitter": (r"(twitter|x)\.com/(?!intent|share|home|hashtag|i/)[A-Za-z0-9_]{2,15}/?$", None),
    "facebook": (r"facebook\.com/(?!sharer|share|dialog|plugins)[^/?#]+", None),
    "instagram": (r"instagram\.com/(?!p/|reel/|explore/)[^/?#]+", None),
    "github": (r"github\.com/[A-Za-z0-9-]+/?$", None),
    "orcid": (r"orcid\.org/\d{4}-\d{4}-\d{4}-\d{3}[\dX]", None),
    "google scholar": (r"scholar\.google\.[a-z.]+/citations\?.*user=", None),
    "researchgate": (r"researchgate\.net/profile/[^/?#]+", None),
    "youtube": (None, r"youtube\.com/(@|c/|channel/|user/)[^/?#]+"),
    "tiktok": (r"tiktok\.com/@[^/?#]+", None),
}
# A link to a CV, photo or upload is not a profile page (e.g. /wp-content/uploads/cv-jane-doe.pdf).
FILE_LINK_RE = re.compile(r"(/wp-content/|/uploads?/|\.(pdf|docx?|xlsx?|pptx?|jpe?g|png|gif|webp|svg|zip|mp4|mp3)$)", re.I)
ICON_RE = re.compile(r"(icon|logo|sprite|badge|arrow|placeholder|spacer|seal|banner|\.svg$|\.gif$)", re.I)


def _norm(s: str) -> str:
    return unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()


def _name_tokens(name: str) -> tuple[str, str] | None:
    toks = [t for t in re.findall(r"[a-z]+", _norm(name))
            if t not in {"dr", "mr", "mrs", "ms", "prof", "jr", "sr", "ii", "iii", "phd", "hon"} and len(t) > 1]
    return (toks[0], toks[-1]) if len(toks) >= 2 else None


def classify_social(url: str) -> tuple[str, str] | None:
    """Return (network, 'personal'|'organization') or None if not a social profile URL."""
    u = url.split("#")[0]
    for network, (personal, org) in SOCIAL_PATTERNS.items():
        if org and re.search(org, u, re.I):
            return network, "organization"
        if personal and re.search(personal, u, re.I):
            return network, "personal"
    return None


def _img_src(img: Tag, base_url: str) -> str | None:
    src = img.get("data-src") or img.get("data-lazy-src") or img.get("src") or ""
    if not src and img.get("srcset"):
        src = img["srcset"].split(",")[0].split()[0]
    if not src or src.startswith("data:"):
        return None
    src = urljoin(base_url, src)
    if ICON_RE.search(urlparse(src).path):
        return None
    try:  # skip tiny images when dimensions are declared
        if int(img.get("width") or 999) < 60 or int(img.get("height") or 999) < 60:
            return None
    except ValueError:
        pass
    return src


def _mentions(text: str, tokens: tuple[str, str]) -> bool:
    t = _norm(text)
    return tokens[1] in t and tokens[0] in t


def _card_for(el: Tag, all_tokens: list[tuple[str, str]], max_levels: int = 6) -> tuple[Tag, tuple[str, str]] | None:
    """Climb from `el` to the smallest ancestor naming exactly one known person."""
    node = el
    for _ in range(max_levels):
        node = node.parent
        if node is None or node.name in ("body", "html", "[document]"):
            return None
        text = node.get_text(" ")
        named = [tk for tk in all_tokens if _mentions(text, tk)]
        if len(named) == 1:
            return node, named[0]
        if len(named) > 1:
            return None  # card is shared between people - ambiguous
    return None


def _main(soup: BeautifulSoup) -> Tag:
    main = soup.find("main") or soup.find(id=re.compile("content|main", re.I)) or soup.body or soup
    for tag in main.find_all(["nav", "header", "footer", "aside", "script", "style"]):
        tag.decompose()
    return main


def associate_media(html: str, base_url: str, names: list[str]) -> tuple[dict[str, dict], list[dict]]:
    """Return ({name: {"photo_url": str|None, "social_links": [url]}}, org_socials[{network, url}])."""
    soup = BeautifulSoup(html, "html.parser")
    main = _main(soup)
    people = {n: _name_tokens(n) for n in names}
    people = {n: t for n, t in people.items() if t}
    token_to_name = {t: n for n, t in people.items()}
    all_tokens = list(people.values())
    result = {n: {"photo_url": None, "social_links": [], "profile_url": None} for n in names}
    single = len(people) == 1

    # ---- photos: score every candidate image for every person
    best: dict[str, tuple[int, str]] = {}
    for img in main.find_all("img"):
        src = _img_src(img, base_url)
        if not src:
            continue
        fname = _norm(urlparse(src).path.rsplit("/", 1)[-1])
        alt = img.get("alt") or img.get("title") or ""
        card = _card_for(img, all_tokens)
        for name, tk in people.items():
            score = 0
            if tk[1] in fname:
                score += 2 + (1 if tk[0] in fname else 0)
            if _mentions(alt, tk):
                score += 3
            if card and card[1] == tk:
                score += 3
            if single and score == 0:
                score = 1  # a profile page's only portrait probably belongs to its subject
            if score >= 1 and (name not in best or score > best[name][0]):
                best[name] = (score, src)
    used = {}
    for name, (score, src) in sorted(best.items(), key=lambda x: -x[1][0]):
        if score < 2 and not single:
            continue
        if src in used:  # one photo belongs to one person
            continue
        used[src] = name
        result[name]["photo_url"] = src

    # ---- social links (and same-site profile links, used later for enrichment)
    org_socials, seen_org = [], set()
    base_host = (urlparse(base_url).hostname or "").lower()
    base_reg = ".".join(base_host.split(".")[-2:])
    for a in main.find_all("a", href=True):
        url = urljoin(base_url, a["href"].strip()).split("#")[0]
        kind = classify_social(url)
        if not kind:
            host = (urlparse(url).hostname or "").lower()
            if not single and url.startswith("http") and (host == base_reg or host.endswith("." + base_reg)) \
                    and url.rstrip("/") != base_url.rstrip("/") and not FILE_LINK_RE.search(urlparse(url).path):
                slug = _norm(urlparse(url).path)
                text = a.get_text(" ")
                for name, tk in people.items():
                    if result[name]["profile_url"]:
                        continue
                    if (tk[1] in slug and tk[0] in slug) or (_mentions(text, tk) and len(_norm(text)) < 60):
                        result[name]["profile_url"] = url
                        break
            continue
        network, scope = kind
        owner = None
        if scope == "personal":
            slug = _norm(urlparse(url).path + "?" + urlparse(url).query)
            for name, tk in people.items():
                if tk[1] in slug and (tk[0] in slug or tk[0][0] in slug):
                    owner = name
                    break
            if not owner and _norm(a.get_text(" ")).strip():
                owner = next((n for n, tk in people.items() if _mentions(a.get_text(" "), tk)), None)
            if not owner:
                card = _card_for(a, all_tokens)
                owner = token_to_name.get(card[1]) if card else None
            if not owner and single:
                owner = next(iter(people))
        if owner:
            if url not in result[owner]["social_links"]:
                result[owner]["social_links"].append(url)
        elif url not in seen_org:
            seen_org.add(url)
            org_socials.append({"network": network, "url": url})
    return result, org_socials
