"""Offline tests for document metadata analysis."""

from osint.doc_meta import _pdf_date, classify_author, normalize_author, summarize_metadata


def test_classify_author():
    assert classify_author("jsmith") == "username"
    assert classify_author("j.smith2") == "username"
    assert classify_author("Aleksander Malinowski") == "person"
    assert classify_author("Zuercher, Tracy") == "person"
    assert classify_author("Microsoft Office User") == "person"  # looks like a name; harmless false positive
    assert classify_author("") is None and classify_author(None) is None


def test_normalize_author_and_dates():
    assert normalize_author("Zuercher, Tracy") == "Tracy Zuercher"
    assert _pdf_date("D:20241112104100-06'00'") == "2024-11-12 10:41"
    assert _pdf_date("D:2019") == "2019-01-01"


def test_summarize_metadata():
    docs = [{"metadata": {"author": "Zuercher, Tracy", "creator": "Microsoft® Word 2016"}},
            {"metadata": {"author": "tzuercher", "producer": "Acrobat Distiller 10.1.16"}},
            {"metadata": {"author": None, "producer": "pdfTeX"}}, {}]
    s = summarize_metadata(docs)
    assert s == {"usernames": ["tzuercher"], "authors": ["Tracy Zuercher"],
                 "software": ["Acrobat Distiller 10.1.16", "Microsoft® Word 2016"]}


def test_metadata_findings():
    from osint.analysis import baseline_findings

    docs = [{"title": "H", "sensitivity": "low", "url": "u",
             "metadata": {"author": "Zuercher, Tracy", "creator": "Microsoft® Word 2016"}}]
    titles = [f["title"] for f in baseline_findings({"documents": docs})]
    assert "Document metadata reveals author names / account names" in titles
    assert "Document metadata reveals internal software versions" in titles
