"""Text and metadata from Office Open XML documents (.docx, .xlsx, .pptx) without extra dependencies.

These files are ZIP archives of XML parts. Text is pulled with regular expressions rather than an XML
parser, so hostile files cannot use entity expansion ("billion laughs"), and every part is read with a
size cap, so a ZIP bomb cannot exhaust memory. Metadata comes from docProps/core.xml and app.xml:
author, last-modified-by, company, application and version - the same leaks FOCA looks for.
"""

from __future__ import annotations

import html
import io
import re
import zipfile

OFFICE_EXTENSIONS = {".docx": "docx", ".xlsx": "xlsx", ".pptx": "pptx"}
OFFICE_MIME = {
    "wordprocessingml": "docx",
    "spreadsheetml": "xlsx",
    "presentationml": "pptx",
}
MAX_PART_BYTES = 8 * 1024 * 1024      # per XML part, uncompressed
MAX_TOTAL_BYTES = 40 * 1024 * 1024    # per file, uncompressed
MAX_PARTS = 400

TEXT_RE = {
    "docx": re.compile(rb"<w:t(?:\s[^>]*)?>([^<]*)</w:t>|<w:(?:p|br|tab)\b[^>]*/?>"),
    "pptx": re.compile(rb"<a:t>([^<]*)</a:t>|<a:p>"),
    "xlsx": re.compile(rb"<t(?:\s[^>]*)?>([^<]*)</t>"),
}


class OfficeError(ValueError):
    pass


def office_kind(url: str, content_type: str = "") -> str | None:
    ctype = content_type.lower()
    for marker, kind in OFFICE_MIME.items():
        if marker in ctype:
            return kind
    path = url.lower().split("?")[0]
    for ext, kind in OFFICE_EXTENSIONS.items():
        if path.endswith(ext):
            return kind
    return None


def _parts(raw: bytes):
    try:
        z = zipfile.ZipFile(io.BytesIO(raw))
    except zipfile.BadZipFile as e:
        raise OfficeError(f"not an Office document: {e}") from e
    infos = z.infolist()
    if len(infos) > MAX_PARTS or sum(i.file_size for i in infos) > MAX_TOTAL_BYTES:
        raise OfficeError("document too large when uncompressed")
    return z, infos


def _read(z: zipfile.ZipFile, name: str) -> bytes:
    with z.open(name) as f:
        data = f.read(MAX_PART_BYTES + 1)
    if len(data) > MAX_PART_BYTES:
        raise OfficeError(f"part {name} too large")
    return data


def _natural(name: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", name)]


def office_to_text(raw: bytes, kind: str) -> tuple[str, int]:
    """(text, number of parts read: pages/slides/sheets). Raises OfficeError."""
    z, infos = _parts(raw)
    names = [i.filename for i in infos]
    if kind == "docx":
        parts = [n for n in names if re.fullmatch(r"word/(document|header\d*|footer\d*|footnotes)\.xml", n)]
    elif kind == "pptx":
        parts = sorted((n for n in names if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)), key=_natural)
    else:
        parts = [n for n in names if n == "xl/sharedStrings.xml"] + sorted(
            (n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)), key=_natural)
    chunks = []
    for name in parts:
        data = _read(z, name)
        out = []
        for m in TEXT_RE[kind].finditer(data):
            if m.group(1) is None:
                out.append("\n")
            else:
                out.append(html.unescape(m.group(1).decode("utf-8", "replace")) + ("" if kind == "docx" else " "))
        chunks.append("".join(out))
    text = re.sub(r"[ \t]+", " ", "\n".join(chunks))
    text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
    count = len([p for p in parts if "slide" in p or "sheet" in p]) or (1 if parts else 0)
    return text, count


def _tag(xml: str, tag: str) -> str | None:
    m = re.search(rf"<{tag}(?:\s[^>]*)?>([^<]*)</{tag}>", xml)
    return html.unescape(m.group(1)).strip() or None if m else None


def office_metadata(raw: bytes) -> dict:
    """{author, last_modified_by, creator, producer, company, title, created, modified}. Never raises."""
    try:
        z, infos = _parts(raw)
        names = {i.filename for i in infos}
        core = _read(z, "docProps/core.xml").decode("utf-8", "replace") if "docProps/core.xml" in names else ""
        app = _read(z, "docProps/app.xml").decode("utf-8", "replace") if "docProps/app.xml" in names else ""
    except (OfficeError, KeyError, OSError):
        return {}
    date = lambda v: v.replace("T", " ")[:16] if v else None  # noqa: E731
    application = _tag(app, "Application")
    version = _tag(app, "AppVersion")
    return {
        "author": _tag(core, "dc:creator"),
        "last_modified_by": _tag(core, "cp:lastModifiedBy"),
        "creator": application,
        "producer": f"{application} {version}" if application and version else version,
        "company": _tag(app, "Company"),
        "title": _tag(core, "dc:title"),
        "created": date(_tag(core, "dcterms:created")),
        "modified": date(_tag(core, "dcterms:modified")),
    }
