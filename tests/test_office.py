import io
import zipfile

import pytest

from osint.doc_meta import summarize_metadata
from osint.office import OfficeError, office_kind, office_metadata, office_to_text

CORE = ('<cp:coreProperties xmlns:cp="c" xmlns:dc="d" xmlns:dcterms="t"><dc:title>IT Help Desk Procedures</dc:title>'
        '<dc:creator>jsmith</dc:creator><cp:lastModifiedBy>Jane Doe</cp:lastModifiedBy>'
        '<dcterms:created xsi:type="x">2023-04-05T10:11:00Z</dcterms:created></cp:coreProperties>')
APP = ('<Properties><Application>Microsoft Office Word</Application><AppVersion>16.0000</AppVersion>'
       '<Company>X University</Company></Properties>')


def _zip(parts: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in parts.items():
            z.writestr(name, text)
    return buf.getvalue()


def test_docx_text_and_metadata():
    raw = _zip({
        "word/document.xml": '<w:document><w:body><w:p><w:r><w:t>Password resets: call</w:t></w:r>'
                             '<w:r><w:t xml:space="preserve"> x4357 &amp; verify ID.</w:t></w:r></w:p>'
                             '<w:p><w:r><w:t>VPN uses Duo.</w:t></w:r></w:p></w:body></w:document>',
        "docProps/core.xml": CORE, "docProps/app.xml": APP})
    text, parts = office_to_text(raw, "docx")
    assert text == "Password resets: call x4357 & verify ID.\nVPN uses Duo."
    meta = office_metadata(raw)
    assert meta["author"] == "jsmith" and meta["last_modified_by"] == "Jane Doe"
    assert meta["producer"] == "Microsoft Office Word 16.0000" and meta["company"] == "X University"
    assert meta["created"] == "2023-04-05 10:11"
    agg = summarize_metadata([{"metadata": meta}])
    assert agg["usernames"] == ["jsmith"] and agg["authors"] == ["Jane Doe"]


def test_pptx_and_xlsx_text():
    pptx = _zip({"ppt/slides/slide2.xml": "<p:sld><a:p><a:t>Second</a:t></a:p></p:sld>",
                 "ppt/slides/slide10.xml": "<p:sld><a:p><a:t>Tenth</a:t></a:p></p:sld>",
                 "ppt/slides/slide1.xml": "<p:sld><a:p><a:t>First</a:t></a:p></p:sld>"})
    text, slides = office_to_text(pptx, "pptx")
    assert text.split() == ["First", "Second", "Tenth"] and slides == 3
    xlsx = _zip({"xl/sharedStrings.xml": "<sst><si><t>Name</t></si><si><t>Extension</t></si></sst>",
                 "xl/worksheets/sheet1.xml": '<worksheet><c t="inlineStr"><is><t>Help Desk</t></is></c></worksheet>'})
    assert office_to_text(xlsx, "xlsx")[0].split() == ["Name", "Extension", "Help", "Desk"]


def test_hostile_files():
    with pytest.raises(OfficeError):
        office_to_text(b"not a zip", "docx")
    bomb = _zip({"word/document.xml": "<w:t>" + "A" * (9 * 1024 * 1024) + "</w:t>"})
    with pytest.raises(OfficeError):
        office_to_text(bomb, "docx")
    assert office_metadata(b"junk") == {}


def test_office_kind():
    assert office_kind("https://x.edu/a/Handbook.DOCX") == "docx"
    assert office_kind("https://x.edu/download?id=3",
                       "application/vnd.openxmlformats-officedocument.presentationml.presentation") == "pptx"
    assert office_kind("https://x.edu/old.doc") is None
