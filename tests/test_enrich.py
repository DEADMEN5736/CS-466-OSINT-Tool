"""Offline tests for profile enrichment and the people merge reducer."""

from osint.enrich import extract_profile_contacts, merge_people
from osint.media import associate_media

AMY = ("Psychology Department Bradley Hall 80 (309) 677-2584 lasdean@bradley.edu Amy Bacon Associate Professor "
       "Bradley Hall 73 (309) 677-2587 akbacon@bradley.edu Education B.A.: University of Texas")


def test_profile_contacts_prefers_personal_email_and_nearest_phone():
    email, phone = extract_profile_contacts(AMY, "Amy Bacon", "bradley.edu")
    assert email == "akbacon@bradley.edu"
    assert phone == "(309) 677-2587"


def test_profile_contacts_rejects_unrelated_or_offsite_email():
    assert extract_profile_contacts("Contact lasdean@bradley.edu (309) 677-2584", "Amy Bacon", "bradley.edu") == (None, None)
    assert extract_profile_contacts("amy.bacon@gmail.com", "Amy Bacon", "bradley.edu")[0] is None


def test_merge_people_fills_gaps_without_overwriting():
    base = [{"name": "Amy Bacon", "email": None, "phone": "111", "social_links": ["a"]}]
    merged = merge_people(base, [{"name": "amy bacon", "email": "akbacon@x.edu", "phone": "999", "social_links": ["a", "b"]},
                                 {"name": "Rob Prescott", "email": "p@x.edu"}])
    assert merged[0]["email"] == "akbacon@x.edu" and merged[0]["phone"] == "111"
    assert merged[0]["social_links"] == ["a", "b"]
    assert [p["name"] for p in merged] == ["Amy Bacon", "Rob Prescott"]
    assert base[0]["email"] is None  # reducer must not mutate its inputs


def test_profile_links_found_on_listing_pages():
    html = """<main><div><a href="/faculty-staff/amy-bacon/">Amy Bacon</a><p>Professor</p></div>
              <div><h3>Rob Prescott</h3><a href="https://other.com/rob-prescott">x</a></div></main>"""
    media, _ = associate_media(html, "https://www.x.edu/staff/", ["Amy Bacon", "Rob Prescott"])
    assert media["Amy Bacon"]["profile_url"] == "https://www.x.edu/faculty-staff/amy-bacon/"
    assert media["Rob Prescott"]["profile_url"] is None  # off-site links are never followed
