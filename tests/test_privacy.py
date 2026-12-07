import os
import time

from osint.privacy import mask_email, mask_phone, purge_old_runs, redact_state


def test_masking():
    assert mask_email("write to jdoe@x.edu or a.b@cs.x.edu") == "write to j***@x.edu or a***@cs.x.edu"
    assert mask_phone("call (309) 677-1234 now") == "call ***-***-1234 now"
    assert mask_phone("+1 309.677.1234") == "***-***-1234"


def test_redact_state_masks_people_and_free_text():
    state = {
        "employees": [{"name": "Jane Doe", "title": "CIO", "email": "jdoe@x.edu", "phone": "309-677-1234",
                       "email_inferred": None, "photo_url": "https://x.edu/j.jpg", "social_links": ["https://x.com/j"]}],
        "summary": {"findings": [{"title": "t", "evidence": "jdoe@x.edu listed with 309-677-1234"}]},
        "corpus": [{"text": "raw page"}], "audit": [{"url": "u"}],
    }
    r = redact_state(state)
    p = r["employees"][0]
    assert p["name"] == "Jane Doe" and p["email"] == "j***@x.edu" and p["phone"] == "***-***-1234"
    assert "photo_url" not in p and "social_links" not in p
    assert r["summary"]["findings"][0]["evidence"] == "j***@x.edu listed with ***-***-1234"
    assert "corpus" not in r and r["redacted"] is True
    assert state["employees"][0]["email"] == "jdoe@x.edu"            # original untouched


def test_purge_old_runs(tmp_path):
    old, new = tmp_path / "osint_x_1.json", tmp_path / "osint_x_2.json"
    other = tmp_path / "notes.txt"
    for f in (old, new, other):
        f.write_text("{}")
    (tmp_path / "indexes" / "x_1").mkdir(parents=True)
    ten_days = time.time() - 10 * 86400
    for p in (old, other, tmp_path / "indexes" / "x_1"):
        os.utime(p, (ten_days, ten_days))
    assert purge_old_runs(tmp_path, 0) == []                          # 0 = keep everything
    removed = purge_old_runs(tmp_path, 7)
    assert sorted(removed) == ["indexes/x_1", "osint_x_1.json"]
    assert new.exists() and other.exists() and not old.exists()       # only the tool's own files


def test_purge_covers_word_reports_and_photo_copies(tmp_path):
    (tmp_path / "photos").mkdir()
    old_doc, old_photo, new_photo = (tmp_path / "osint_x_1.docx", tmp_path / "photos" / "a.jpg",
                                     tmp_path / "photos" / "b.jpg")
    for f in (old_doc, old_photo, new_photo):
        f.write_bytes(b"x")
    ten_days = time.time() - 10 * 86400
    for p in (old_doc, old_photo):
        os.utime(p, (ten_days, ten_days))
    assert sorted(purge_old_runs(tmp_path, 7)) == ["osint_x_1.docx", "photos/a.jpg"]
    assert new_photo.exists()


def test_redacted_copy_drops_photo_files():
    from osint.privacy import redact_state

    out = redact_state({"employees": [{"name": "Ann Lee", "photo_url": "u", "photo_file": "f.jpg",
                                       "photo_source": "gravatar", "source_url": "s"}]})
    e = out["employees"][0]
    assert not any(e.get(k) for k in ("photo_url", "photo_file", "photo_source"))
