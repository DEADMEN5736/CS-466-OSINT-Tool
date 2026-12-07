"""ORCID and Gravatar identity lookups, driven with fake HTTP sessions."""

from osint.tools import identities as ids


def test_name_key_drops_honorifics_and_joins_hyphens():
    assert ids.name_key("Dr. Jane Q. Doe-Smith") == ("jane", "doesmith")
    assert ids.name_key("Lori Russell-Chapin, PhD") == ("lori", "russellchapin")
    assert ids.name_key("Prince") is None


RECORDS = [
    {"orcid": "0000-0001-0000-0001", "given": "Jane", "family": "Doe", "institutions": ["Bradley University"]},
    {"orcid": "0000-0001-0000-0002", "given": "John", "family": "Smith", "institutions": ["Bradley University"]},
    {"orcid": "0000-0001-0000-0003", "given": "John", "family": "Smith", "institutions": ["Bradley University", "X"]},
    {"orcid": "0000-0001-0000-0004", "given": "Amy", "family": "Bacon", "institutions": ["Other College"]},
]


def test_match_orcid_exact_unique_and_affiliated_only():
    people = [{"name": "Dr. Jane Doe"}, {"name": "John Smith"}, {"name": "Amy Bacon"}, {"name": "Jane Doer"}]
    assert ids.match_orcid(people, RECORDS, "Bradley University") == {
        "Dr. Jane Doe": "https://orcid.org/0000-0001-0000-0001"}  # John ambiguous, Amy not affiliated


class _R:
    def __init__(self, status, data=None):
        self.status_code, self._data = status, data

    def json(self):
        return self._data

    def close(self):
        pass


class FakeSession:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, **kw):
        self.calls.append((url, kw.get("params")))
        for key, resp in self.routes.items():
            if key in url:
                return resp
        return _R(404)


def test_orcid_affiliated_pages_and_parses():
    s = FakeSession({"orcid.org": _R(200, {"num-found": 1, "expanded-result": [
        {"orcid-id": "0000-0001-0000-0001", "given-names": "Jane", "family-names": "Doe",
         "institution-name": ["Bradley University"]}]})})
    recs = ids.orcid_affiliated('Bradley "University"', s)
    assert recs[0]["orcid"] == "0000-0001-0000-0001" and len(s.calls) == 1
    assert s.calls[0][1]["q"] == 'affiliation-org-name:"Bradley University"'  # quotes stripped


def test_gravatar_keeps_only_professional_verified_accounts():
    h = ids.email_hash("JDoe@x.edu ")
    assert h == ids.email_hash("jdoe@x.edu")
    s = FakeSession({"/avatar/": _R(200), "/profiles/": _R(200, {"verified_accounts": [
        {"service_label": "LinkedIn", "url": "https://www.linkedin.com/in/jdoe"},
        {"service_label": "Instagram", "url": "https://instagram.com/jdoe"},
        {"service_label": "GitHub", "url": "https://github.com/jdoe", "is_hidden": True},
        {"service_label": "GitHub", "url": "http://github.com/insecure"},
    ]})})
    g = ids.gravatar("jdoe@x.edu", s)
    assert g["photo_url"].startswith("https://gravatar.com/avatar/" + h) and "d=404" not in g["photo_url"]
    assert g["accounts"] == ["https://www.linkedin.com/in/jdoe"]


def test_gravatar_without_avatar_skips_profile_call():
    s = FakeSession({})
    assert ids.gravatar("nobody@x.edu", s) == {"photo_url": None, "accounts": []}
    assert len(s.calls) == 1


def test_lookup_only_staff_and_in_scope_emails(monkeypatch):
    monkeypatch.setattr(ids, "ORCID_ON", True)
    monkeypatch.setattr(ids, "GRAVATAR_ON", True)
    monkeypatch.setattr(ids, "orcid_affiliated", lambda org: RECORDS)
    checked = []

    def fake_gravatar(email, session=None):
        checked.append(email)
        return {"photo_url": "https://gravatar.com/avatar/abc?s=200", "accounts": ["https://github.com/jdoe"]}

    monkeypatch.setattr(ids, "gravatar", fake_gravatar)
    people = [
        {"name": "Jane Doe", "email": "jdoe@bradley.edu", "affiliation": "employee"},
        {"name": "Amy Bacon", "email": "amy@gmail.com", "affiliation": "employee"},
        {"name": "Kenneth Adams", "email": "ken@bradley.edu", "affiliation": "affiliate"},
        {"name": "Has Photo", "email": "hp@bradley.edu", "affiliation": "employee", "photo_url": "https://x/p.jpg"},
    ]
    updates, log, errors = ids.lookup(people, "Bradley University", "bradley.edu")
    assert checked == ["jdoe@bradley.edu", "hp@bradley.edu"]  # no gmail, no affiliates
    by = {u["name"]: u for u in updates}
    assert by["Jane Doe"]["social_links"] == ["https://orcid.org/0000-0001-0000-0001", "https://github.com/jdoe"]
    assert by["Jane Doe"]["photo_source"] == "gravatar"
    assert "photo_url" not in by["Has Photo"]  # the site's own photo is never replaced
    assert not errors and any("ORCID" in line for line in log)


def test_node_merges_into_employees(monkeypatch):
    from osint import graph
    from osint.enrich import merge_people

    monkeypatch.setattr(ids, "ORCID_ON", True)
    monkeypatch.setattr(ids, "orcid_affiliated", lambda org: RECORDS)
    state = {"target": {"name": "Bradley University"}, "scope_domain": "bradley.edu",
             "employees": [{"name": "Jane Doe", "social_links": ["https://twitter.com/jd"], "affiliation": "employee"}]}
    out = graph.identity_lookup(state)
    merged = merge_people(state["employees"], out["employees"])
    assert merged[0]["social_links"] == ["https://twitter.com/jd", "https://orcid.org/0000-0001-0000-0001"]
