from eval_extraction import apply_checks, score, summarize

GOLD = [{"name": "Ann Lee", "email": "alee@x.edu"}, {"name": "Bo Ng", "email": "bng@x.edu"},
        {"name": "Cy Do", "email": None}]
PAGE = "Ann Lee, Director, alee@x.edu. Bo Ng, Engineer, bng@x.edu. Cy Do, Analyst. Lily Park, Student Worker."


def test_score_counts_names_and_emails():
    pred = [{"name": "Dr. Ann Lee", "email": "ALEE@x.edu"},          # same person, same email
            {"name": "Bo Ng", "email": "alee@x.edu"},                # neighbour's email: wrong
            {"name": "Ghost Person", "email": "ghost@x.edu"}]        # not on the page
    s = score(pred, GOLD)
    assert (s["tp"], s["predicted"], s["gold"]) == (2, 3, 3)
    assert (s["emails_right"], s["emails_wrong"], s["gold_emails"]) == (1, 2, 2)
    t = summarize([s])
    assert round(t["precision"], 2) == 0.67 and round(t["recall"], 2) == 0.67 and t["email_accuracy"] == 0.5


def test_checks_fix_what_they_should():
    pred = [{"name": "Ann Lee", "email": "alee@x.edu"},
            {"name": "Bo Ng", "email": "alee@x.edu"},                # attribution check removes
            {"name": "Cy Do", "email": "cdo@x.edu"},                 # not on the page: hallucination guard
            {"name": "Lily Park", "title": "Student Worker"}]        # student filter
    checked = apply_checks(pred, PAGE)
    assert [p["name"] for p in checked] == ["Ann Lee", "Bo Ng", "Cy Do"]
    assert [p["email"] for p in checked] == ["alee@x.edu", None, None]
    assert score(checked, GOLD)["emails_wrong"] == 0


def test_recall_retry_stage_mirrors_the_pipeline(monkeypatch):
    import eval_extraction as ev
    from osint import heuristic as _h
    monkeypatch.setattr(_h, "fill_from_cards", lambda people, html, missing: ([], 0))  # exercise the LLM retry
    from osint.models import Employee, PageExtraction

    html = "".join(f"<h3>{n}</h3>" for n in ["Ann Lee", "Bo Ng", "Cy Do", "Di Wu", "Ed Fox", "Fay Orr"])
    asked = []

    def fake(schema, prompt, model):
        asked.append(prompt)
        return PageExtraction(employees=[Employee(name=n) for n in ["Ann Lee", "Bo Ng", "Cy Do", "Di Wu", "Ed Fox"]])

    monkeypatch.setattr(ev, "invoke_on_model", fake)
    people, retried = ev.with_recall_retry([{"name": "Fay Orr"}], "PROMPT", html, "m")
    assert retried and len(people) == 6 and "Ann Lee" in asked[0]
    same, retried = ev.with_recall_retry([{"name": n} for n in ["Ann Lee", "Bo Ng", "Cy Do", "Di Wu"]], "P", html, "m")
    assert not retried and len(same) == 4
