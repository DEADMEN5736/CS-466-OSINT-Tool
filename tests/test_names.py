"""One name-to-email matcher (analysis.email_name_score) for enrichment, attribution and role mailboxes."""

import pytest

from osint import analysis, heuristic
from osint.enrich import extract_profile_contacts


@pytest.mark.parametrize("email,name,score", [
    ("akbacon@bradley.edu", "Amy Bacon", 3),            # first + middle initial + last
    ("jdoe2@x.edu", "Jane Doe", 3),
    ("doe.jane@x.edu", "Jane Doe", 3),
    ("john.q.doe@x.edu", "John Doe", 3),
    ("jdoe.hr@x.edu", "Jane Doe", 3),
    ("bob.smith@x.edu", "Robert Smith", 3),             # nickname: the surname is a whole part
    ("wli@x.edu", "Wei Li", 3),
    ("liw@x.edu", "Wei Li", 3),
    ("mgarcia@x.edu", "Maria Garcia-Lopez", 3),         # one half of a hyphenated surname
    ("jmunoz@x.edu", "José Muñoz", 3),
    ("cwashing@x.edu", "Christopher Washington", 2),     # truncated to 8 characters
    ("jriosvega@x.edu", "Juan Ríos Vega", 2),
    ("mgarcialopez@x.edu", "María García López", 2),     # two-word surname
    ("khillenburglake@x.edu", "Kirstin Hillenburg Lake", 2),
    ("lvanbeethoven@x.edu", "Ludwig van Beethoven", 2),
    ("jane@x.edu", "Jane Doe", 1),
    ("janed@x.edu", "Jane Doe", 1),
    # short names inside ordinary words are not the person's address
    ("library@x.edu", "Wei Li", 0),
    ("twilliams@x.edu", "Wei Li", 0),
    ("benefits@x.edu", "Ben Carter", 0),
    ("financialaid@x.edu", "Ian Moore", 0),
    ("events@x.edu", "Eve Adams", 0),
    ("awards@x.edu", "Ann Ward", 0),
    ("parking@x.edu", "Jane Park", 0),
    ("transcripts@x.edu", "Mai Tran", 0),
    ("wellness@x.edu", "Kim Wells", 0),
    ("aileen@x.edu", "Sam Lee", 0),
    ("anything@x.edu", "Cher", 0),                       # one-word names cannot be judged
])
def test_email_name_score(email, name, score):
    assert analysis.email_name_score(email, name) == score


ROLE_PAGE = """<html><body><h2>Human Resources</h2>
<p>Questions about benefits: <a href="mailto:benefits@x.edu">Benefits Office</a></p>
<p>Financial aid: <a href="mailto:financialaid@x.edu">Financial Aid</a></p>
<p>Campus events: <a href="mailto:events@x.edu">Events</a></p>
<p>Library: <a href="mailto:library@x.edu">Library</a></p>
<p>Write to <a href="mailto:jriosvega@x.edu">Juan Ríos Vega</a></p></body></html>"""


def test_role_mailboxes_survive_staff_with_short_names():
    people = [{"name": n} for n in ("Ben Carter", "Ian Moore", "Eve Adams", "Wei Li")]
    found = [r["email"] for r in heuristic.role_contacts(ROLE_PAGE, people)]
    assert found == ["benefits@x.edu", "financialaid@x.edu", "events@x.edu", "library@x.edu"]  # not jriosvega@


def test_staff_address_is_still_not_a_role_mailbox():
    page = '<p>IT help: <a href="mailto:helpdesk@x.edu">Help Desk</a>, manager <a href="mailto:wli@x.edu">email</a></p>'
    found = [r["email"] for r in heuristic.role_contacts(page, [{"name": "Wei Li"}])]
    assert found == ["helpdesk@x.edu"]


def test_attribution_drops_a_neighbours_address_for_short_surnames():
    page = "Wei Li, Professor of Physics. Tom Williams, Dean, twilliams@x.edu (309) 677-1000"
    names = ["Wei Li", "Tom Williams"]
    assert analysis.attribute_contacts("Wei Li", "twilliams@x.edu", None, page, names) == (None, None)
    assert analysis.attribute_contacts("Tom Williams", "twilliams@x.edu", None, page, names)[0] == "twilliams@x.edu"


def test_profile_enrichment_ignores_office_mailboxes_for_short_surnames():
    page = "Wei Li, Professor. Library: library@x.edu (309) 677-1000"
    assert extract_profile_contacts(page, "Wei Li", "x.edu")[0] is None
    assert extract_profile_contacts(page + " wli@x.edu", "Wei Li", "x.edu")[0] == "wli@x.edu"


@pytest.mark.parametrize("page,number,kept", [
    ("Jane Doe. Fax: (309) 677-2222", "(309) 677-2222", False),
    ("Phone/Fax: (309) 677-1111", "(309) 677-1111", True),           # one line for both is a phone too
    ("309-677-1111 (office), 309-677-2222 (fax)", "309-677-2222", False),
    ("309-677-1111 (office), 309-677-2222 (fax)", "309-677-1111", True),
    ("P: 309.677.1111 F: 309.677.2222", "309.677.2222", False),
    ("P: 309.677.1111 F: 309.677.2222", "309.677.1111", True),
    ("Fax | 309.677.2222", "309.677.2222", False),                   # <dt>Fax</dt><dd>...</dd>
    ("309-677-1111 Fax: 309-677-2222", "309-677-1111", True),        # the label belongs to the next number
    ("Phone: 309-677-1111 | Fax: 309-677-2222", "309-677-1111", True),
    ("Prof. 309-677-1111", "309-677-1111", True),
    ("Fax: 309-677-1111. Call 309-677-1111", "309-677-1111", True),  # also listed as a phone
])
def test_fax_numbers_are_not_phones(page, number, kept):
    assert (analysis.verify_contact(None, number, page)[1] is not None) == kept


def test_cards_skip_a_fax_listed_before_the_phone():
    card = "<h3>Jane Doe</h3><p>Professor</p><p>Fax: (309) 677-2222</p><p>Phone: (309) 677-1111</p>"
    assert heuristic.people_from_cards(card)[0]["phone"] == "(309) 677-1111"
