"""No-LLM fallback extraction from a page's name cards."""

from osint import heuristic

PAGE = """<html><body><nav><b>Jane Navlink</b></nav><main>
<h2>Information Technology Staff</h2>
<div class="card"><h3>Ann Lee</h3><p>Director of IT</p><p>Morgan Hall 400</p>
  <a href="mailto:alee@x.edu">alee@x.edu</a><p>(309) 555-1000</p></div>
<div class="card"><h3>Bo Diaz</h3><p>Help Desk Lead</p><a href="mailto:helpme@x.edu">helpme@x.edu</a></div>
<div class="card"><h3>Cy Park</h3><p>Systems Administrator</p></div>
<h2>Council of Advisors</h2>
<div><strong>Di Wong</strong><p>Peoria, IL</p><p>CISO, Example Corp</p></div>
<h2>Contact us</h2><p>Questions? itdesk@x.edu</p>
</main><footer><b>Ed Footer</b> footer@x.edu</footer></body></html>"""


def test_people_from_cards_reads_each_card():
    people = {p["name"]: p for p in heuristic.people_from_cards(PAGE)}
    assert set(people) == {"Ann Lee", "Bo Diaz", "Cy Park", "Di Wong"}         # nav/footer ignored
    ann = people["Ann Lee"]
    assert (ann["title"], ann["email"], ann["phone"], ann["location"]) == (
        "Director of IT", "alee@x.edu", "(309) 555-1000", "Morgan Hall 400")
    assert ann["department"] == "Information Technology Staff" and ann["affiliation"] == "employee"
    assert people["Bo Diaz"]["email"] == "helpme@x.edu"       # the card's only address, card bounded by Cy Park
    assert people["Cy Park"]["email"] is None                 # no address in the card
    di = people["Di Wong"]
    assert di["affiliation"] == "affiliate" and di["title"] == "CISO, Example Corp" and di["email"] is None
    # the shared 'Contact us' address after the last card is never attached to the last person


def test_page_extraction_shape_and_empty_pages():
    out = heuristic.page_extraction(PAGE)
    assert [e.name for e in out.employees][:2] == ["Ann Lee", "Bo Diaz"]
    assert heuristic.page_extraction("<p>No people here.</p>") is None
    assert heuristic.page_extraction("") is None


def test_extract_page_falls_back_when_every_model_fails(monkeypatch):
    from osint import graph
    from osint.tools.crawler import FetchedPage

    def down(schema, prompt):
        raise RuntimeError("All models failed: quota")

    monkeypatch.setattr(graph, "invoke_structured", down)
    page = FetchedPage(url="https://x.edu/it", content_type="html", text="", links=[], html=PAGE)
    result, note, errors = graph._extract_page("X", page, ["text"])
    assert [e.name for e in result.employees] == ["Ann Lee", "Bo Diaz", "Cy Park", "Di Wong"]
    assert note.endswith("(no LLM)") and errors
