"""Streamlit UI.  Run with:  streamlit run src/app.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import streamlit as st
from urllib.parse import urlparse

from osint.analysis import target_category
from osint.config import SETTINGS, run_config, tracing_enabled
from osint import llm as llm_mod
from osint.llm import RESERVE_MODELS, local_status
from osint.tools.render import render_status
from osint.tools.crawler import scope_label
from osint.export import list_runs, load_run, person_exposure, write_report
from osint.audit import describe as describe_audit
from osint.attack import label as attack_label, map_finding
from osint.privacy import redact_state
from osint.docx_report import write_docx
from osint.orgchart import to_dot
from osint.media import classify_social
from osint.graph import initial_state, run_streaming
from osint import jobs
from osint.rag import RagError, ReconQA, list_indexes
from osint.safe_text import safe_md

NODE_LABELS = {
    "validate_input": "Validating input & guardrails",
    "geocode": "Geocoding address (OpenStreetMap)",
    "resolve_target": "Identifying organization (Tavily + LLM)",
    "infra_recon": "Checking email security (DNS) and subdomains (Certificate Transparency)",
    "archive_recon": "Checking the web archive for removed pages (Wayback Machine)",
    "discover": "Discovering pages (sitemaps, links, scoped search)",
    "extract_people": "Extracting people (LLM structured output)",
    "enrich_profiles": "Enriching from profile pages (no LLM)",
    "identity_lookup": "Looking up professional identities (ORCID, Gravatar)",
    "save_photos": "Saving local copies of photos",
    "analyze_documents": "Analyzing handbooks & policies (LLM)",
    "summarize": "Writing executive summary",
    "build_index": "Building RAG index (embeddings → Chroma)",
    "export": "Building Excel report",
    "fail": "Stopped",
}

st.set_page_config(page_title="OSINT Recon", page_icon="🔎", layout="wide")
st.title("🔎 OSINT Recon")
st.caption("Passive reconnaissance: physical address → organization → website → people, documents, "
           "an Excel report, and a Q&A agent over everything collected.")

LOCAL_ADDRESSES = {"localhost", "127.0.0.1", "::1"}


def network_exposure_warning() -> str | None:
    """Warning when other machines can open this app (Streamlit listens on every interface unless
    server.address is set, as the repository's .streamlit/config.toml does)."""
    address = (st.get_option("server.address") or "").strip().strip("[]").lower()
    if address in LOCAL_ADDRESSES:
        return None
    where = f"server.address = {address}" if address else "every network interface (Streamlit's default)"
    return (f"This app accepts connections from other machines ({where}). Anyone on the network can start "
            "scans and open the reports, which contain people's contact details. Start it from the "
            "repository folder (its .streamlit/config.toml keeps it local) unless the network is trusted.")


if exposure := network_exposure_warning():
    st.warning("⚠️ " + exposure)

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Target")
    st.caption("Fill in **any one** field. Each extra field narrows the match.")
    address = st.text_input("Street address", "1501 W Bradley Ave, Peoria, IL 61625")
    company = st.text_input("Company name", "Bradley University",
                            help="Alone, the organization is found by name. With an address, it picks the "
                                 "right tenant when a building houses several organizations.")
    website = st.text_input("In-scope website", key="website_input",
                            placeholder="https://www.example.com",
                            help="From the engagement letter. When set, the tool crawls exactly this site "
                                 "instead of guessing the target from map data and search.")
    extra_domains = st.text_input("Other domains the client owns (optional)", key="extra_domains_input",
                                  placeholder="example-athletics.com, example.org",
                                  help="Comma-separated. Only list domains covered by the engagement: they are "
                                       "crawled under the same rules as the main site. Up to 5.")
    max_pages = st.slider("Page budget", 4, 40, SETTINGS.max_pages,
                          help="Max pages fetched for extraction. Requests are rate-limited and honor robots.txt.")
    busy = jobs.running()
    no_llm = st.toggle("No-LLM mode", value=llm_mod.NO_LLM, key="no_llm", disabled=bool(busy),
                       help="Make no LLM calls (e.g. when the Groq quota is spent): people are read from the "
                            "pages' name cards, documents by keywords, and the summary is written from the data. "
                            "Needs the in-scope website. Earlier LLM answers in the cache are still reused.")
    if not busy:  # never switch modes under a run that is in progress
        llm_mod.NO_LLM = no_llm
    authorized = st.checkbox("I am authorized to assess this target")
    run = st.button("Run reconnaissance", type="primary", width="stretch", disabled=bool(busy))
    if busy:
        st.caption("⏳ A run is in progress. You can keep using the app; the results appear when it finishes.")
    st.divider()
    reserve = ", ".join(f"`{m}`" for m in RESERVE_MODELS)
    st.markdown(f"**Models:** `{SETTINGS.primary_model}` → fallback `{SETTINGS.fallback_model}`"
                + (f" → reserve {reserve}" if reserve else "") + " (Groq)")
    usable, why = local_status()
    st.markdown("**Local fallback:** " + (f"🟢 {why}" if usable else f"⚪ {why}"))
    js_ok, js_why = render_status()
    st.markdown("**JS rendering:** " + (f"🟢 {js_why}" if js_ok else f"⚪ {js_why}"))
    st.markdown("**LangSmith tracing:** " + ("🟢 on" if tracing_enabled() else "⚪ off"))
    runs = list_runs(SETTINGS.output_dir)
    if runs:
        with st.expander("📂 Load a previous run (no API calls)"):
            pick = st.selectbox("Saved runs", [r["path"] for r in runs],
                                format_func=lambda p: next(f"{r['target']} — {r['saved_at']} ({r['people']} people)"
                                                           for r in runs if r["path"] == p))
            if st.button("Load run", width="stretch"):
                st.session_state["result"] = load_run(pick)
                st.session_state["replayed"] = pick

def target_options(result: dict) -> list[tuple[str, str]]:
    """Websites the operator could confirm after an uncertain target: the LLM's guess, then map data."""
    seen, out = set(), []
    t = result.get("target") or {}
    pairs = [(f"best guess: {t.get('name', '')}", t.get("guess"))]
    pairs += [(f"{c['name']} ({c.get('category') or 'map'}, {c.get('distance_m', '?')} m away)", c.get("website"))
              for c in result.get("candidates", [])]
    for label, url in pairs:
        if url and url.rstrip("/") not in seen:
            seen.add(url.rstrip("/"))
            out.append((label, url))
    return out[:6]


NETWORK_LABELS = {"orcid": "ORCID", "github": "GitHub", "linkedin": "LinkedIn", "researchgate": "ResearchGate",
                  "youtube": "YouTube", "tiktok": "TikTok", "x/twitter": "X", "google scholar": "Google Scholar"}


def account_links(urls: list[str]) -> str:
    """'[LinkedIn](...) · [ORCID](...)': each account labelled by its network."""
    out = []
    for url in urls:
        kind = classify_social(url)
        label = NETWORK_LABELS.get(kind[0], kind[0].title()) if kind else (urlparse(url).hostname or "link")
        out.append(f"[{label}]({url})")
    return " · ".join(out)


def local_photo(p: dict) -> str | None:
    """The run's local copy of the person's photo (osint/photos.py), if it is still on disk."""
    f = p.get("photo_file")
    return f if f and Path(f).is_file() else None


def render_gallery(people: list[dict], per_row: int = 6) -> None:
    """Grid of people with a photo, most exposed first (shows what an attacker would recognise).

    Photos come from the local copies saved during the run, so opening the report sends nothing to the
    target. Loading the rest straight from the web is opt-in, because the browser then contacts the site."""
    with_photo = sorted((p for p in people if p.get("photo_url")), key=lambda p: -person_exposure(p)[0])
    if not with_photo:
        st.info("No photos were found for these people.")
        return
    grav = sum(1 for p in with_photo if p.get("photo_source") == "gravatar")
    st.caption(f"{len(with_photo)} of {len(people)} people have a photo"
               + (f" ({len(with_photo) - grav} on the target's site, {grav} from their Gravatar)." if grav
                  else " on the target's site."))
    remote = [p for p in with_photo if not local_photo(p)]
    load_remote = False
    if remote:
        load_remote = st.toggle(f"Load the {len(remote)} photos without a local copy from the web",
                                value=False, key="gallery_remote",
                                help="Off: those photos are shown as links. On: your browser fetches them from "
                                     "the target's site (or Gravatar), which the target can see and the "
                                     "audit log does not record.")
    for start in range(0, len(with_photo), per_row):
        cols = st.columns(per_row)
        for col, p in zip(cols, with_photo[start:start + per_row]):
            score, level, _ = person_exposure(p)
            if local_photo(p):
                col.image(local_photo(p), width="stretch")
            elif load_remote:
                col.image(p["photo_url"], width="stretch")
            else:
                col.markdown(f"[photo]({p['photo_url']}) (not loaded)")
            links = account_links(p.get("social_links") or [])
            col.markdown(f"**{safe_md(p['name'])}**  \n{safe_md((p.get('title') or '')[:60])}  \nExposure: {level} ({score})"
                         + (f"  \n{links}" if links else ""))


def _use_website(url: str) -> None:
    st.session_state["website_input"] = url


def error_lines(errors: list[str]) -> list[str]:
    """Errors for display, each listed once with a count ('Sitemap skipped ... (x3)')."""
    counts: dict[str, int] = {}
    for e in errors or []:
        counts[e] = counts.get(e, 0) + 1
    return [e + (f" (×{n})" if n > 1 else "") for e, n in counts.items()]


def show_run_log(result: dict) -> None:
    """The run's log lines (what the progress box showed while it ran), collapsed."""
    lines = result.get("log") or []
    if lines:
        with st.expander(f"Run log ({len(lines)} lines)"):
            st.markdown("\n".join(f"- {safe_md(line)}" for line in lines))


# ----------------------------------------------------------------------------- run
def finish(job: jobs.Job) -> None:
    """Move a finished background run into this session's results."""
    final = dict(job.result or {})
    final.pop("corpus", None)  # raw page text is large; it lives in the RAG index now
    st.session_state["result"] = final
    st.session_state.pop("replayed", None)
    st.session_state.pop("job", None)
    if final.get("index_path"):
        st.session_state["index_choice"] = final["index_path"]


@st.fragment(run_every=1.0)
def run_progress() -> None:
    """Live progress of the background run; refreshes itself every second without re-running the page."""
    job: jobs.Job | None = st.session_state.get("job")
    if not job:
        return
    if job.done:
        label = "Finishing…"
    elif job.stopping:
        label = f"Stopping… {job.elapsed():.0f}s (letting the current request finish)"
    else:
        label = f"Running workflow… {job.elapsed():.0f}s"
    with st.status(label, expanded=True):
        for node, lines in list(job.events):
            st.write(f"**{NODE_LABELS.get(node, node)}**")
            for line in lines:
                st.write("  " + safe_md(line))
    if not job.done:
        # e.g. the wrong organization was matched: stop before more of its site is crawled
        st.button("■ Stop run", key="stop_run", on_click=jobs.stop, disabled=job.stopping,
                  help="Stops at the next request to the target or LLM call. Nothing is saved.")
    if job.done:
        finish(job)
        st.rerun()


if run:
    state = initial_state(address or None, company or None, authorized, max_pages, website or None,
                          extra_domains or None)
    try:
        # the graph runs in a worker thread, so clicks while it works no longer abort it
        st.session_state["job"] = jobs.start(state, run_streaming, run_config(address, company))
    except jobs.Busy as e:
        st.sidebar.warning(str(e))
    else:
        st.rerun()  # redraw the sidebar with the run controls locked
if not st.session_state.get("job") and (other := jobs.running()):
    st.session_state["job"] = other  # e.g. the page was reloaded during a run: follow it again
if st.session_state.get("job"):
    run_progress()

result = st.session_state.get("result")
report_tab, ask_tab = st.tabs(["📊 Report", "💬 Ask the documents (RAG)"])

# ----------------------------------------------------------------------------- report
with report_tab:
    if not result:
        st.info("Run reconnaissance from the sidebar to see results here. "
                "You can still use **Ask the documents** with an index from an earlier run.")
    elif result.get("status") == "cancelled":
        emps = result.get("employees") or []
        st.warning("Run stopped. Nothing more was requested from the target or the LLM, and no report was "
                   f"written ({len(emps)} people and {len(result.get('pages_visited') or [])} pages had been "
                   "collected). Check the target and run again.")
        show_run_log(result)
    elif result.get("status") == "failed" or not result.get("report_path"):
        st.error("The run did not complete.")
        for e in error_lines(result.get("errors", [])):
            st.write("• " + safe_md(e))
        show_run_log(result)
        options = target_options(result)
        if options:
            st.markdown("**Is the target one of these?** Pick the site named in your engagement letter, "
                        "then run again. The tool will crawl exactly that site.")
            for i, (label, url) in enumerate(options):
                st.button(f"Use {url}  ·  {label}", key=f"pick_{i}", on_click=_use_website, args=(url,))
    else:
        t, s = result.get("target", {}), result.get("summary", {})
        emps = result.get("employees", [])
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Organization", t.get("name", "")[:28])
        c2.metric("People found", len(emps))
        c3.metric("Employees", sum(1 for e in emps if e.get("affiliation", "employee") == "employee"))
        c4.metric("With email", sum(1 for e in emps if e.get("email")))
        c5.metric("Documents", len(result.get("documents", [])))
        st.markdown(f"**Website:** {t.get('website')} · **Scope:** `{scope_label(result.get('crawl_scope') or result.get('scope_domain') or '')}` · "
                    f"**Email format:** {s.get('email_format') or 'not determined'}")

        if st.session_state.get("replayed"):
            st.info(f"Replaying saved run from {result.get('saved_at', '')} — no API calls were made.")
        show_run_log(result)
        report = Path(result["report_path"])
        if not report.exists():  # e.g. output folder cleaned: rebuild the workbook from the saved state
            write_report(result, report)
        xlsx = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ Download Excel report", report.read_bytes(), file_name=report.name,
                           mime=xlsx, type="primary", width="stretch")
        redacted = report.with_name(report.stem + "_redacted.xlsx")
        if not redacted.exists():
            write_report(redact_state(result), redacted)
        d2.download_button("⬇️ Redacted copy (for sharing)", redacted.read_bytes(), file_name=redacted.name,
                           mime=xlsx, width="stretch",
                           help="Names, roles and findings stay; emails and phones are masked, photos and "
                                "social links removed. Use it for slides, demos and status updates.")
        docx = report.with_suffix(".docx")
        if not docx.exists():
            write_docx(result, docx)
        d3.download_button("⬇️ Executive report (Word)", docx.read_bytes(), file_name=docx.name,
                           mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                           width="stretch",
                           help="Summary, key figures, findings with recommendations and pretext risks for "
                                "management. No individual contact details. Save as PDF from Word if needed.")

        sec = result.get("email_security") or {}
        if sec:
            color = {"high": "🔴", "medium": "🟠", "low": "🟢"}.get(sec.get("spoofability"), "⚪")
            st.markdown(f"**Email:** {sec['provider']} · **Spoofability:** {color} {sec['spoofability'].upper()} "
                        f"(SPF `{sec['spf']['all']}`, DMARC `{sec['dmarc']['policy']}`)")
        ch = result.get("changes") or {}
        if ch:
            st.markdown(f"**Since last scan ({ch.get('previous_saved_at')}):** "
                        f"+{len(ch.get('people_added', []))} / −{len(ch.get('people_removed', []))} people · "
                        f"{len(ch.get('people_changed', []))} changed fields · "
                        f"+{len(ch.get('documents_added', []))} documents"
                        + (f" · {len(ch.get('people_not_rechecked', []))} not re-checked"
                           if ch.get("people_not_rechecked") else ""))

        tabs = st.tabs(["Summary", "Employees", "Role contacts", "Documents", "Infrastructure", "Crawl log", "Errors",
                        "Org chart"])
        with tabs[0]:
            loc = result.get("location") or {}
            if loc.get("lat") is not None and loc.get("lon") is not None:
                text_col, map_col = st.columns([3, 2])
                text_col.write(safe_md(s.get("executive_summary", "")))
                map_col.map(pd.DataFrame([{"lat": loc["lat"], "lon": loc["lon"]}]), zoom=14, size=40)
                map_col.caption(f"📍 {loc.get('display_name', '')}")
            else:
                st.write(safe_md(s.get("executive_summary", "")))
            if result.get("timings"):
                st.caption("⏱ Time per step: " + ", ".join(
                    f"{t['node']} {t['seconds']:.1f}s" for t in sorted(result["timings"], key=lambda t: -t["seconds"])))
            if result.get("llm_usage"):
                st.caption("🤖 " + result["llm_usage"])
            icons = {"critical": "🟥", "high": "🔴", "medium": "🟠", "low": "🟡", "info": "⚪"}
            if result.get("pretexts"):
                st.subheader("Pretext risks (for awareness training)")
                for p in result["pretexts"]:
                    with st.expander(f"{icons.get(p['likelihood'], '')} {p['group']} — likelihood "
                                     f"{p['likelihood']}, {p['reachable']} of {p['people']} reachable"):
                        st.markdown(f"**Likely scenario:** {p['scenario']}")
                        st.markdown("**Why it would be credible:**\n" + "\n".join(f"- {safe_md(e)}" for e in p["evidence"]))
                        st.markdown("**Defenses:**\n" + "\n".join(f"- {d}" for d in p["defenses"]))
                        st.caption("ATT&CK: " + ", ".join(attack_label(t) for t in p["attack"]))
            if s.get("findings"):
                st.subheader(f"Findings ({len(s['findings'])})")
            for f in s.get("findings", []):
                with st.expander(f"{icons.get(f['severity'], '')} {f['severity'].upper()} — {safe_md(f['title'])}"):
                    st.markdown(f"**Category:** {safe_md(f.get('category'))} · **Source:** {safe_md(f.get('source'))}")
                    st.markdown(f"**Evidence:** {safe_md(f.get('evidence'))}")
                    st.markdown(f"**Recommendation:** {safe_md(f.get('recommendation'))}")
                    if techniques := (f.get("attack") or map_finding(f)):  # older saved runs lack the field
                        st.markdown("**MITRE ATT&CK:** " + ", ".join(
                            f"[{attack_label(t)}](https://attack.mitre.org/techniques/{t.replace('.', '/')}/)"
                            for t in techniques))
        with tabs[1]:
            if st.toggle("Photo gallery", help="Faces and roles of people with a photo, most exposed first"):
                render_gallery(emps)
            df = pd.DataFrame(emps)
            if not df.empty:
                df["target"] = [None if e.get("affiliation", "employee") != "employee"
                                else target_category(e.get("title"), e.get("department")) for e in emps]
                exp = [person_exposure(e) for e in emps]
                df["exposure"], df["exposure_score"] = [x[1] for x in exp], [x[0] for x in exp]
                df["exposure_why"] = [", ".join(x[2]) for x in exp]
                if st.checkbox(f"Only high-value targets ({int(df['target'].notna().sum())})",
                               help="IT/help desk, finance and payroll, HR, executives and their assistants"):
                    df = df[df["target"].notna()]
                cols = [c for c in ["photo_url", "name", "exposure", "exposure_score", "target", "affiliation", "title", "department", "email",
                                    "email_inferred", "phone",
                                    "location", "social_links", "exposure_why", "source_url"] if c in df.columns]
                df = df[cols].assign(_outside=df.get("affiliation", "employee") != "employee")
                df = df.sort_values(["_outside", "exposure_score", "name"],
                                    ascending=[True, False, True]).drop(columns="_outside")
            st.dataframe(df, width="stretch", hide_index=True, column_config={
                "photo_url": st.column_config.ImageColumn("Photo", width="small"),
                "target": st.column_config.TextColumn("High-value target"),
                "exposure": st.column_config.TextColumn("Exposure", help="High >= 60, Medium >= 35"),
                "exposure_score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
                "exposure_why": st.column_config.TextColumn("Why exposed"),
                "social_links": st.column_config.ListColumn("Social links"),
                "source_url": st.column_config.LinkColumn("Source"),
                "email_inferred": st.column_config.TextColumn(
                    "Inferred email", help="Guessed from the detected address pattern - not verified"),
            })
        with tabs[2]:
            st.dataframe(pd.DataFrame(result.get("role_contacts", [])), width="stretch", hide_index=True)
            if result.get("org_socials"):
                st.subheader("Organization social accounts")
                st.dataframe(pd.DataFrame(result["org_socials"]), width="stretch", hide_index=True,
                             column_config={"url": st.column_config.LinkColumn("URL")})
        with tabs[3]:
            for d in result.get("documents", []):  # .get: runs saved by older versions lack some fields
                title = d.get("title") or d.get("url") or "Untitled document"
                with st.expander(f"{safe_md(title)} — {d.get('doc_type') or 'other'} "
                                 f"(sensitivity: {d.get('sensitivity') or 'unknown'})"):
                    st.write(safe_md(d.get("summary") or ""))
                    st.markdown("\n".join(f"- {safe_md(i)}" for i in d.get("security_relevant_items", [])))
                    md = d.get("metadata") or {}
                    if any(md.values()):
                        st.caption("Metadata — author: {} · software: {} · created: {}".format(
                            md.get("author") or "–", md.get("creator") or md.get("producer") or "–",
                            md.get("created") or "–"))
                    st.caption(d.get("url") or "")
        with tabs[4]:
            if not sec:
                st.write("Not available.")
            else:
                st.markdown("\n".join(f"- {r}" for r in sec.get("reasons", [])))
                st.markdown("**MX:** " + ", ".join(f"`{m}`" for m in sec.get("mx", [])))
                st.markdown("**SPF:** `" + (sec["spf"].get("record") or "missing") + "`")
                st.markdown("**DMARC:** `" + (sec["dmarc"].get("record") or "missing") + "`")
                if sec.get("senders"):
                    st.markdown("**Services allowed to send as this domain:**\n" +
                                "\n".join(f"- {s}" for s in sec["senders"]))
            subs = result.get("subdomains") or {}
            st.subheader(f"Subdomains from Certificate Transparency ({subs.get('count', 0)})")
            if subs.get("hosts"):
                st.dataframe(pd.DataFrame([{"host": h["host"], "why interesting": ", ".join(h["tags"]),
                                            "public IPs": ", ".join(h.get("ips") or []),
                                            "live": h.get("live")} for h in subs["hosts"]]),
                             width="stretch", hide_index=True)
            else:
                st.write("Not available: crt.sh was unreachable, or this saved run predates the lookup."
                         if "subdomains" not in result or result.get("subdomains") == {} else "No certificates found.")
        with tabs[5]:
            wbk = (result.get("wayback") or {}).get("checked") or []
            if wbk:
                st.subheader("Web archive (Wayback Machine)")
                st.caption(f"{result['wayback'].get('archived', 0)} archived people/document URLs; "
                           f"{sum(1 for c in wbk if c['status'] == 'removed')} of {len(wbk)} re-checked are gone "
                           "from the live site but still readable in the archive.")
                st.dataframe(pd.DataFrame(wbk)[["status", "kind", "url", "archive_url"]], width="stretch",
                             hide_index=True, column_config={"archive_url": st.column_config.LinkColumn("Archive copy")})
            st.dataframe(pd.DataFrame(result.get("pages_visited", [])), width="stretch", hide_index=True)
            if result.get("audit"):
                st.subheader("Request audit")
                st.caption(describe_audit(result.get("audit_summary") or {}) if result.get("audit_summary") else "")
                kinds = st.multiselect("Show", ["target", "blocked", "third-party"],
                                       ["target", "blocked", "third-party"])
                st.dataframe(pd.DataFrame([a for a in result["audit"] if a["kind"] in kinds]),
                             width="stretch", hide_index=True)
        with tabs[7]:
            chart = result.get("org_chart") or []
            linked = [r for r in chart if r["manager"]]
            if not linked:
                st.info("No reporting lines could be inferred from the titles found.")
            else:
                st.caption(f"Inferred from titles, departments and listing pages for {len(linked)} of {len(chart)} "
                           "employees - a hypothesis an attacker could form, not an official chart.")
                names = {r["name"] for r in linked} | {r["manager"] for r in linked}
                st.graphviz_chart(to_dot([r for r in chart if r["name"] in names]), width="stretch")
                st.dataframe(pd.DataFrame(linked)[["name", "title", "manager", "reason"]],
                             width="stretch", hide_index=True)
        with tabs[6]:
            for e in error_lines(result.get("errors", [])) or ["None"]:
                st.write("• " + safe_md(e))

# ----------------------------------------------------------------------------- RAG Q&A
with ask_tab:
    indexes = list_indexes()
    if not indexes:
        st.info("No RAG index yet. Run reconnaissance first; the index is built automatically.")
    else:
        paths = [i["path"] for i in indexes]
        default = st.session_state.get("index_choice")
        choice = st.selectbox(
            "Index", paths, index=paths.index(default) if default in paths else 0,
            format_func=lambda p: next(f"{i['target']} — {i['created']} ({i['chunks']} chunks)"
                                       for i in indexes if i["path"] == p))
        st.session_state["index_choice"] = choice

        if st.session_state.get("qa_path") != choice:
            try:
                with st.spinner("Loading index and embedding model…"):
                    st.session_state["qa"] = ReconQA(choice)
                st.session_state["qa_path"] = choice
                st.session_state["chat"] = []
            except RagError as e:
                st.error(str(e))
                st.stop()
        qa: ReconQA = st.session_state["qa"]

        col_a, col_b = st.columns([4, 1])
        col_a.caption("The agent decides when to search the documents (semantic retrieval) or the people table, "
                      "and remembers earlier questions in this chat. Try: *Who maintains the faculty handbook and "
                      "how do I reach them?*, then *What building is their office in?*")
        if col_b.button("Clear chat", width="stretch"):
            qa.reset()
            st.session_state["chat"] = []

        suggestions = next((i["questions"] for i in indexes if i["path"] == choice), [])
        if suggestions and not st.session_state.get("chat"):
            st.markdown("**Suggested questions**")
            for n, q in enumerate(suggestions):
                st.button(q, key=f"suggest_{n}", on_click=lambda q=q: st.session_state.update(pending_q=q))
        chat_box = st.container()  # messages render here, above the input box
        question = st.chat_input("Ask about the target's documents and people…") or st.session_state.pop(
            "pending_q", None)
        with chat_box:
            for msg in st.session_state.get("chat", []):
                with st.chat_message(msg["role"]):
                    st.markdown(safe_md(msg["content"]))
                    if msg.get("tools"):
                        st.caption("Tools used: " + ", ".join(f"`{c['tool']}({c['query']})`" for c in msg["tools"]))
            if question:
                st.session_state["chat"].append({"role": "user", "content": question})
                with st.chat_message("user"):
                    st.markdown(safe_md(question))
                with st.chat_message("assistant"):
                    with st.spinner("Thinking…"):
                        try:
                            r = qa.ask(question)
                            answer, tools = r["answer"], r["tool_calls"]
                        except RagError as e:
                            answer, tools = f"⚠️ {e}", []
                    st.markdown(safe_md(answer))
                    if tools:
                        st.caption("Tools used: " + ", ".join(f"`{c['tool']}({c['query']})`" for c in tools))
                st.session_state["chat"].append({"role": "assistant", "content": answer, "tools": tools})
