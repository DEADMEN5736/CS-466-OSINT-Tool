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


def _directory(n: int) -> str:
    first = ["Ann", "Bo", "Cy", "Di", "Ed", "Fay", "Gus", "Hal", "Ida", "Jo"]
    last = ["Lee", "Ng", "Park", "Wu", "Fox", "Orr", "Diaz", "Kim", "Roe", "Shaw"]
    return " ".join(f"{first[i % 10]} {last[(i // 10) % 10]}{'x' * (i // 100)} Program Coordinator, "
                    f"Office of Things, p{i}@x.edu (309) 555-{1000 + i}." for i in range(n))


def test_people_windows_short_page_is_one_window():
    from osint.prefilter import focus_people_text, people_windows

    text = _directory(20)
    assert people_windows(text, 6000) == [focus_people_text(text, 6000)]


def test_people_windows_split_a_big_directory_without_losing_people():
    from osint.prefilter import people_windows

    text = _directory(200) + "\n[links on page: /a /b]"        # ~16k characters
    windows = people_windows(text, 6000, max_windows=4)
    assert 2 <= len(windows) <= 4 and all(len(w) <= 6000 + 1500 for w in windows)
    joined = " ".join(windows)
    assert all(f"p{i}@x.edu" in joined for i in range(200))       # every person in some window
    assert "[links on page:" in windows[0] and "[links on page:" not in windows[1]
    assert windows[0].partition("[links on page:")[0].strip()[-40:] in windows[1]  # windows overlap
    assert len(people_windows(text, 6000, max_windows=1)) == 1
