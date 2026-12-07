"""Extraction accuracy: how well each model pulls people and their emails out of staff pages.

    python src/eval_extraction.py                                   # fallback + reserve models
    python src/eval_extraction.py --models openai/gpt-oss-120b openai/gpt-oss-20b
    python src/eval_extraction.py --models heuristic                # the no-LLM fallback, free

Uses the hand-checked gold set in eval/bradley_extraction.json and only pages already in the HTTP
cache, so nothing is sent to the target. Each model gets the exact production prompt (focused page
text, fenced as untrusted). Scores are reported twice: for the raw LLM output and after the tool's
deterministic checks (hallucination guard, attribution check, student filter), which shows what
those checks are worth. Answers are cached for 24 h like every structured call.

Metrics (people matched by canonical name, e.g. 'Dr. Dan Moon' == 'Dan Moon'):
  name precision / recall / F1
  email accuracy   - gold people with an email whose extracted email is exactly right
  wrong emails     - extracted emails that belong to someone else or do not exist
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from osint import analysis  # noqa: E402
from osint.config import SETTINGS  # noqa: E402
from osint.graph import EXTRACT_PROMPT, RECALL_HINT  # noqa: E402
from osint.guard import UNTRUSTED_NOTE, fence  # noqa: E402
from osint.llm import RESERVE_MODELS, invoke_on_model  # noqa: E402
from osint.models import PageExtraction  # noqa: E402
from osint.prefilter import focus_people_text  # noqa: E402
from osint.tools.crawler import ScopedFetcher, html_to_text  # noqa: E402

GOLD = Path(__file__).resolve().parents[1] / "eval" / "bradley_extraction.json"


def apply_checks(people: list[dict], page_text: str) -> list[dict]:
    """The pipeline's deterministic post-processing, without network or merging."""
    names = [p["name"] for p in people]
    out = []
    for p in people:
        if p.get("affiliation") == "student" or analysis.is_student(p.get("title")):
            continue
        email, phone = analysis.verify_contact(p.get("email"), p.get("phone"), page_text)
        email, phone = analysis.attribute_contacts(p["name"], email, phone, page_text, names)
        out.append({**p, "email": email, "phone": phone})
    return out


def score(predicted: list[dict], gold: list[dict]) -> dict:
    g = {analysis.person_key(p["name"]): p for p in gold}
    pr = {}
    for p in predicted:
        pr.setdefault(analysis.person_key(p["name"]), p)
    tp = len(g.keys() & pr.keys())
    with_email = [k for k, p in g.items() if p.get("email")]
    right = sum(1 for k in with_email if k in pr and (pr[k].get("email") or "").lower() == g[k]["email"])
    wrong = sum(1 for k, p in pr.items() if p.get("email") and (k not in g or (g[k].get("email") or "") !=
                                                                  p["email"].lower()))
    return {"gold": len(g), "predicted": len(pr), "tp": tp, "gold_emails": len(with_email),
            "emails_right": right, "emails_wrong": wrong}


def summarize(rows: list[dict]) -> dict:
    t = {k: sum(r[k] for r in rows) for k in ("gold", "predicted", "tp", "gold_emails", "emails_right", "emails_wrong")}
    p = t["tp"] / t["predicted"] if t["predicted"] else 0.0
    r = t["tp"] / t["gold"] if t["gold"] else 0.0
    return {**t, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "email_accuracy": t["emails_right"] / t["gold_emails"] if t["gold_emails"] else 0.0}


def load_pages(gold_path: Path = GOLD) -> list[dict]:
    data = json.loads(gold_path.read_text(encoding="utf-8"))
    fetcher = ScopedFetcher("bradley.edu")
    pages = []
    for pg in data["pages"]:
        cached = fetcher.cache.get(pg["url"])
        if not cached or cached[0].get("error"):
            print(f"  (not cached, skipped: {pg['url']})")
            continue
        html = cached[1].decode(cached[0].get("encoding") or "utf-8", "replace")
        text, _ = html_to_text(html, pg["url"])
        pages.append({**pg, "text": text, "html": html})
    return pages


def with_recall_retry(people: list[dict], prompt: str, html: str, model: str) -> tuple[list[dict], bool]:
    """The pipeline's recall check (graph._extract_page), pinned to one model: (people, retried)."""
    expected = analysis.name_headings(html)
    missing = analysis.missed_names(expected, [p["name"] for p in people])
    if not (len(missing) >= 5 and len(missing) > len(expected) / 2):
        return people, False
    from osint.heuristic import fill_from_cards

    added, covered = fill_from_cards(people, html, missing)
    people = people + added
    if covered >= 0.8 * len(missing):
        return people, False  # the cards filled the gap: no second LLM call
    missing = analysis.missed_names(expected, [p["name"] for p in people])
    hint = RECALL_HINT.format(n=len(expected), names=fence("\n".join(missing[:60]), "name_list"))
    retry: PageExtraction = invoke_on_model(PageExtraction, prompt + hint, model)
    known = {analysis.person_key(p["name"]) for p in people}
    return people + [e.model_dump() for e in retry.employees if analysis.person_key(e.name) not in known], True


STAGES = ("raw", "checked", "pipeline")


def evaluate_heuristic(pages: list[dict]) -> dict:
    """The no-LLM fallback (osint/heuristic.py): raw cards and after the deterministic checks."""
    from osint.heuristic import people_from_cards

    rows: dict[str, list[dict]] = {k: [] for k in STAGES}
    for pg in pages:
        people = people_from_cards(pg.get("html", ""))
        rows["raw"].append(score(people, pg["people"]))
        checked = score(apply_checks(people, pg["text"]), pg["people"])
        rows["checked"].append(checked)
        rows["pipeline"].append(checked)
    return {"model": "heuristic (no LLM)", "recall_retries": 0, **{k: summarize(v) for k, v in rows.items()}}


def evaluate(model: str, pages: list[dict], org: str = "Bradley University") -> dict:
    """Scores per stage: raw LLM output, + deterministic checks, + recall retry (= production).
    `model` = "heuristic" scores the no-LLM fallback instead."""
    if model == "heuristic":
        return evaluate_heuristic(pages)
    rows: dict[str, list[dict]] = {k: [] for k in STAGES}
    retries = 0
    for pg in pages:
        prompt = EXTRACT_PROMPT.format(org=org, url=pg["url"], note=UNTRUSTED_NOTE,
                                       text=fence(focus_people_text(pg["text"], SETTINGS.max_page_chars)))
        try:
            out: PageExtraction = invoke_on_model(PageExtraction, prompt, model)
            people = [e.model_dump() for e in out.employees]
        except Exception as e:
            print(f"  {model}: failed on {pg['url']}: {str(e)[:120]}")
            people = []
        full = people
        if people and pg.get("html"):
            try:
                full, retried = with_recall_retry(people, prompt, pg["html"], model)
                retries += retried
            except Exception as e:
                print(f"  {model}: recall retry failed on {pg['url']}: {str(e)[:120]}")
        rows["raw"].append(score(people, pg["people"]))
        rows["checked"].append(score(apply_checks(people, pg["text"]), pg["people"]))
        rows["pipeline"].append(score(apply_checks(full, pg["text"]), pg["people"]))
    return {"model": model, "recall_retries": retries, **{k: summarize(v) for k, v in rows.items()}}


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=[SETTINGS.fallback_model, *RESERVE_MODELS])
    ap.add_argument("--out", help="Write the results as JSON here")
    args = ap.parse_args()
    pages = load_pages()
    print(f"{len(pages)} cached pages, {sum(len(p['people']) for p in pages)} gold people\n")
    results = [evaluate(m, pages) for m in args.models]
    print(f"{'model':<34}{'stage':<10}{'precision':>10}{'recall':>8}{'F1':>7}{'email acc':>11}{'wrong emails':>14}")
    for r in results:
        for stage in STAGES:
            s = r[stage]
            print(f"{r['model']:<34}{stage:<10}{s['precision']:>10.2f}{s['recall']:>8.2f}{s['f1']:>7.2f}"
                  f"{s['email_accuracy']:>11.2f}{s['emails_wrong']:>14}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
