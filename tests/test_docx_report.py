import zipfile
import xml.etree.ElementTree as ET

from osint.docx_report import write_docx
from osint.office import office_to_text


def test_executive_report_is_valid_and_has_no_contacts(tmp_path):
    state = {
        "target": {"name": "X & Y University", "website": "https://www.x.edu"}, "scope_domain": "x.edu",
        "employees": [{"name": "Ann Lee", "title": "Director of IT", "email": "alee@x.edu", "phone": "309-555-1212"}],
        "summary": {"executive_summary": "Staff <contacts> are public.", "findings": [
            {"title": "Predictable email address format", "severity": "medium", "attack": ["T1589.002"],
             "recommendation": "Enforce MFA."}]},
        "pretexts": [{"group": "IT / privileged access", "likelihood": "high", "reachable": 1, "people": 1,
                      "scenario": "Help-desk reset call.", "evidence": ["1 of 1 people in this group have a published email or phone (e.g. Ann Lee)"], "defenses": ["Call back"]}],
        "audit_summary": {"target_requests": 3, "from_cache": 0, "blocked": 1, "third_party": 2,
                          "out_of_scope_sent": 0},
    }
    path = write_docx(state, tmp_path / "r.docx")
    with zipfile.ZipFile(path) as z:
        assert {"[Content_Types].xml", "word/document.xml", "word/styles.xml"} <= set(z.namelist())
        for name in z.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(z.read(name))                         # every part is well-formed XML
    text, _ = office_to_text(path.read_bytes(), "docx")
    assert "OSINT Exposure Assessment: X & Y University" in text
    assert "Staff <contacts> are public." in text                   # escaped correctly
    assert "Predictable email address format" in text and "Help-desk reset call." in text
    assert "0 out-of-scope requests sent" in text
    assert "1 of 1 people in this group have a published email or phone" in text and "Ann Lee" not in text
    assert "alee@x.edu" not in text and "555-1212" not in text      # no individual contact details
