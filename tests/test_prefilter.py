from osint.prefilter import focus_document_text, focus_people_text

TOC = "Contents 1 Introduction 3 2 Mission 5 3 Governance 9 4 Faculty Rights 12 5 Appointments 20 " * 3
INTRO = "The university was founded on a tradition of excellence in teaching and service to the community. " * 60
PROC = ("To reset your password, call the Help Desk at (309) 677-2961; staff verify your employee ID before "
        "any reset. VPN access requires Duo multi-factor authentication. ")


def test_short_text_is_unchanged():
    assert focus_document_text("short policy text", 6000) == "short policy text"


def test_document_focus_skips_front_matter_and_finds_procedures():
    text = TOC + INTRO + PROC + INTRO
    out = focus_document_text(text, 1500)
    assert len(out) <= 1600
    assert "reset your password" in out and "Duo multi-factor" in out
    assert "Contents 1 Introduction" not in out
    assert text[:1500].find("reset your password") == -1             # the old first-N cut missed it


def test_people_focus_keeps_directory_and_link_hints():
    staff = "".join(f"Person{i} Lastname{i}, Network Engineer, p{i}@x.edu, (309) 677-{1000 + i}. " for i in range(10))
    text = INTRO + staff + "\n[links on page: mailto:p1@x.edu]"
    out = focus_people_text(text, 1200)
    assert "p9@x.edu" in out and out.endswith("[links on page: mailto:p1@x.edu]")
    assert out.count("founded on a tradition") <= 3                    # one 250-char context piece at most


def test_no_signal_falls_back_to_start():
    assert focus_document_text(INTRO, 500) == INTRO[:500]
