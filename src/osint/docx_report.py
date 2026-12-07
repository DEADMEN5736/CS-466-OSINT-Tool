"""Executive report as a Word document (.docx), written without extra dependencies.

The Excel workbook is the analyst's working file; this is the document for the client's management:
summary, key figures, findings with recommendations, pretext risks, method and scope. It contains
counts and roles but no individual contact details, so it can be shared widely. Word (or LibreOffice)
can save it as PDF.

A .docx file is a ZIP of XML parts; this module writes the few parts Word needs.
"""

from __future__ import annotations

import re
import zipfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from .analysis import exposure_score, high_value_targets
from .attack import coverage
from .audit import describe as describe_audit
from .tools.crawler import scope_label

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
SEV_COLOR = {"critical": "7B0000", "high": "C00000", "medium": "ED7D31", "low": "BF9000", "info": "7F7F7F"}

CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
</Types>"""
RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
</Relationships>"""
DOC_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
</Relationships>"""
STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles {W}>
<w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>
<w:sz w:val="21"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="100"/></w:pPr></w:pPrDefault></w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/>
<w:rPr><w:b/><w:color w:val="1F3864"/><w:sz w:val="40"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:before="280" w:after="100"/><w:outlineLvl w:val="0"/></w:pPr>
<w:rPr><w:b/><w:color w:val="1F3864"/><w:sz w:val="28"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:before="180" w:after="60"/><w:outlineLvl w:val="1"/></w:pPr>
<w:rPr><w:b/><w:color w:val="2F5496"/><w:sz w:val="24"/></w:rPr></w:style>
<w:style w:type="table" w:styleId="Grid"><w:name w:val="Table Grid"/><w:tblPr><w:tblBorders>
<w:top w:val="single" w:sz="4" w:color="A6A6A6"/><w:left w:val="single" w:sz="4" w:color="A6A6A6"/>
<w:bottom w:val="single" w:sz="4" w:color="A6A6A6"/><w:right w:val="single" w:sz="4" w:color="A6A6A6"/>
<w:insideH w:val="single" w:sz="4" w:color="A6A6A6"/><w:insideV w:val="single" w:sz="4" w:color="A6A6A6"/>
</w:tblBorders><w:tblCellMar><w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar></w:tblPr></w:style>
</w:styles>"""


def _t(text) -> str:
    return escape(str(text if text is not None else ""))


def _run(text, bold=False, color=None, size=None) -> str:
    props = ("<w:b/>" if bold else "") + (f'<w:color w:val="{color}"/>' if color else "") + \
            (f'<w:sz w:val="{size}"/>' if size else "")
    lines = str(text if text is not None else "").split("\n")
    body = '<w:br/>'.join(f'<w:t xml:space="preserve">{_t(line)}</w:t>' for line in lines)
    return f"<w:r>{f'<w:rPr>{props}</w:rPr>' if props else ''}{body}</w:r>"


def _p(text="", style=None, bold=False, color=None, runs: list[str] | None = None) -> str:
    ppr = f'<w:pPr><w:pStyle w:val="{style}"/></w:pPr>' if style else ""
    return f"<w:p>{ppr}{''.join(runs) if runs else _run(text, bold, color)}</w:p>"


def _bullet(text) -> str:
    return f'<w:p><w:pPr><w:ind w:left="360" w:hanging="220"/></w:pPr>{_run("• " + str(text))}</w:p>'


def _table(header: list[str], rows: list[list], widths: list[int]) -> str:
    def cell(value, w, head=False, color=None):
        shade = '<w:shd w:val="clear" w:color="auto" w:fill="1F3864"/>' if head else ""
        run = _run(value, bold=head or bool(color), color="FFFFFF" if head else color, size=18)
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{shade}</w:tcPr>'
                f'<w:p><w:pPr><w:spacing w:after="0"/></w:pPr>{run}</w:p></w:tc>')
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    out = [f'<w:tbl><w:tblPr><w:tblStyle w:val="Grid"/><w:tblW w:w="{sum(widths)}" w:type="dxa"/></w:tblPr>'
           f"<w:tblGrid>{grid}</w:tblGrid>",
           '<w:tr><w:trPr><w:tblHeader/></w:trPr>' + "".join(cell(h, w, True) for h, w in zip(header, widths)) + "</w:tr>"]
    for r in rows:
        cells = []
        for i, (v, w) in enumerate(zip(r, widths)):
            color = SEV_COLOR.get(str(v).lower()) if i == 0 else None
            cells.append(cell(str(v).upper() if color else v, w, color=color))
        out.append("<w:tr>" + "".join(cells) + "</w:tr>")
    return "".join(out) + "</w:tbl>" + _p()


def build_body(state: dict) -> str:
    t = state.get("target") or {}
    s = state.get("summary") or {}
    people = state.get("employees", [])
    staff = [p for p in people if p.get("affiliation", "employee") == "employee"]
    sec = state.get("email_security") or {}
    subs = state.get("subdomains") or {}
    findings = s.get("findings", [])
    levels = [exposure_score(p, len(p.get("direct_reports") or []))[1] for p in staff]
    hvt = high_value_targets(people)
    parts = [
        _p(f"OSINT Exposure Assessment: {t.get('name', 'Target')}", "Title"),
        _p(runs=[_run("Website: ", bold=True), _run(t.get("website", "")), _run("    Scope: ", bold=True),
                 _run(scope_label(state.get("crawl_scope") or state.get("scope_domain", ""))), _run("    Date: ", bold=True),
                 _run(datetime.now().strftime("%Y-%m-%d"))]),
        _p("Prepared from passive, publicly available information under an authorized engagement. This document "
           "contains counts and roles only; individual contact details are in the restricted Excel workbook.",
           color="595959"),
        _p("Executive summary", "Heading1"),
        _p(s.get("executive_summary") or "No summary was generated."),
        _p("Key figures", "Heading1"),
        _table(["Measure", "Value"], [
            ["Named staff found", len(staff)],
            ["  with a published email / direct phone",
             f"{sum(1 for p in staff if p.get('email'))} / {sum(1 for p in staff if p.get('phone'))}"],
            ["  exposure High / Medium / Low", " / ".join(str(levels.count(x)) for x in ("High", "Medium", "Low"))],
            ["High-value social-engineering targets",
             ", ".join(f"{len(v)} {k}" for k, v in hvt.items()) or "none"],
            ["Email address format", s.get("email_format") or "not determined"],
            ["Email spoofability", (sec.get("spoofability") or "unknown").upper()],
            ["Documents analysed", len(state.get("documents", []))],
            ["Hostnames in certificate logs", f"{subs.get('count', 0)} ({len(subs.get('interesting', []))} sensitive)"
             if subs else "not checked"],
            ["Findings", ", ".join(f"{sum(1 for f in findings if f.get('severity') == sev)} {sev}"
                                   for sev in ("critical", "high", "medium", "low", "info")
                                   if any(f.get("severity") == sev for f in findings)) or "none"],
        ], [3800, 5200]),
        _p("Findings and recommendations", "Heading1"),
    ]
    if findings:
        parts.append(_table(["Severity", "Finding", "Recommendation", "MITRE ATT&CK"],
                            [[f.get("severity", ""), f.get("title", ""), f.get("recommendation", ""),
                              "\n".join(f.get("attack") or [])] for f in findings],
                            [1000, 3000, 3900, 1100]))
    else:
        parts.append(_p("No findings."))
    if state.get("pretexts"):
        parts.append(_p("Likely social-engineering scenarios", "Heading1"))
        parts.append(_p("Scenarios an attacker could credibly run with this information, and the defenses that stop "
                        "them. Use them for awareness training and process reviews.", color="595959"))
        for r in state["pretexts"]:
            parts.append(_p(f"{r['group']} - likelihood {r['likelihood']} "
                            f"({r['reachable']} of {r['people']} people reachable)", "Heading2"))
            parts.append(_p(r["scenario"]))
            parts.append(_p("Why it would be credible:", bold=True))
            parts += [_bullet(re.sub(r" \(e\.g\. [^)]*\)", "", e)) for e in r["evidence"]]  # no names here
            parts.append(_p("Defenses:", bold=True))
            parts += [_bullet(d) for d in r["defenses"]]
    cov = coverage(findings)
    if cov:
        parts.append(_p("MITRE ATT&CK coverage", "Heading1"))
        parts += [_bullet(f"{name} ({n} finding{'s' if n > 1 else ''})") for name, n in cov]
    parts.append(_p("Method and scope", "Heading1"))
    parts += [_bullet(x) for x in [
        "Sources: the organization's own website (crawled within scope, robots.txt honored, rate-limited), "
        "OpenStreetMap, web search, public DNS, Certificate Transparency logs and the Internet Archive; "
        "for staff already found, the ORCID registry (by affiliation) and Gravatar (by hashed work email).",
        "No login pages, password guessing, scanning or contact with staff took place.",
        "Students, alumni and personal (non-work) accounts were excluded by design.",
        describe_audit(state["audit_summary"]) if state.get("audit_summary") else "Request audit not available.",
        "Findings marked 'LLM analysis' were written by a language model from the collected data and should be "
        "confirmed; automated checks are deterministic.",
    ]]
    return "".join(parts)


def write_docx(state: dict, path: Path) -> Path:
    path = Path(path)
    org = (state.get("target") or {}).get("name", "Target")
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W}><w:body>'
                f'{build_body(state)}<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
                f'<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" w:header="708" w:footer="708"'
                f' w:gutter="0"/></w:sectPr></w:body></w:document>')
    now = datetime.now().strftime("%Y-%m-%dT%H:%M:%SZ")
    core = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><cp:coreProperties '
            'xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f'<dc:title>{_t("OSINT Exposure Assessment: " + org)}</dc:title><dc:creator>OSINT recon tool</dc:creator>'
            f'<dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created></cp:coreProperties>')
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", CONTENT_TYPES)
        z.writestr("_rels/.rels", RELS)
        z.writestr("word/_rels/document.xml.rels", DOC_RELS)
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("docProps/core.xml", core)
    return path
