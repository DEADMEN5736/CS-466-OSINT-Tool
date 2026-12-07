"""Offline tests for photo / social-link association."""

from osint.media import associate_media, classify_social

LISTING = """
<html><body><header><img src="/logo.png"></header><main>
  <div class="card"><img src="/wp-content/uploads/prescott_robert_2026.jpg" alt="">
     <h3>Rob Prescott</h3><p>Interim Dean</p><a href="https://www.linkedin.com/in/rprescott/">LinkedIn</a></div>
  <div class="card"><img src="/wp-content/uploads/IMG_0042.jpg" alt="">
     <h3>Mindi Mathus</h3><p>Director</p></div>
  <div class="card"><img src="/images/icon-email.svg"><h3>Jane Roe</h3></div>
  <p>Follow us: <a href="https://twitter.com/BradleyCybersec">X</a>
     <a href="https://www.linkedin.com/company/bradleyu/">LinkedIn</a></p>
</main><footer><a href="https://facebook.com/bradleyu">fb</a></footer></body></html>"""

PROFILE = """
<html><body><main><img src="/uploads/headshot.jpg"><h1>Amy Bacon</h1><p>Associate Professor</p>
<a href="https://orcid.org/0000-0002-1825-0097">ORCID</a>
<a href="https://scholar.google.com/citations?user=abc123">Scholar</a></main></body></html>"""


def test_listing_photos_by_card_and_filename():
    media, org = associate_media(LISTING, "https://x.edu/staff/", ["Rob Prescott", "Mindi Mathus", "Jane Roe"])
    assert media["Rob Prescott"]["photo_url"] == "https://x.edu/wp-content/uploads/prescott_robert_2026.jpg"
    assert media["Mindi Mathus"]["photo_url"] == "https://x.edu/wp-content/uploads/IMG_0042.jpg"  # via DOM card
    assert media["Jane Roe"]["photo_url"] is None  # icons are ignored
    assert media["Rob Prescott"]["social_links"] == ["https://www.linkedin.com/in/rprescott/"]
    assert {o["url"] for o in org} == {"https://twitter.com/BradleyCybersec", "https://www.linkedin.com/company/bradleyu/"}


def test_profile_page_single_person():
    media, org = associate_media(PROFILE, "https://x.edu/faculty/amy-bacon/", ["Amy Bacon"])
    assert media["Amy Bacon"]["photo_url"] == "https://x.edu/uploads/headshot.jpg"
    assert len(media["Amy Bacon"]["social_links"]) == 2 and org == []


def test_classify_social():
    assert classify_social("https://www.linkedin.com/in/jane-doe") == ("linkedin", "personal")
    assert classify_social("https://www.linkedin.com/school/bradley-university/") == ("linkedin", "organization")
    assert classify_social("https://twitter.com/intent/tweet?text=hi") is None
    assert classify_social("https://example.com/about") is None


def test_no_people_no_crash():
    media, org = associate_media("<html><body><main><img src='/a.jpg'></main></body></html>", "https://x.edu/", [])
    assert media == {} and org == []
