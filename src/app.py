"""Streamlit UI.  Run with:  streamlit run src/app.py"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import streamlit as st

from osint.config import SETTINGS
from osint.graph import get_graph, initial_state

NODE_LABELS = {
    "validate_input": "Validating input & guardrails",
    "geocode": "Geocoding address (OpenStreetMap)",
    "resolve_target": "Identifying organization (Tavily + LLM)",
    "discover": "Discovering pages (sitemaps, links, scoped search)",
    "extract_people": "Extracting people (LLM structured output)",
    "analyze_documents": "Analyzing handbooks & policies (LLM)",
    "summarize": "Writing executive summary",
    "export": "Building Excel report",
    "fail": "Stopped",
}

st.set_page_config(page_title="OSINT Recon", page_icon="🔎", layout="wide")
st.title("🔎 OSINT Recon")
st.caption("Passive reconnaissance: physical address → organization → website → people, documents and an Excel report.")

with st.sidebar:
    st.header("Target")
    address = st.text_input("Street address", "1501 W Bradley Ave, Peoria, IL 61625")
    company = st.text_input("Company name (optional)", "Bradley University",
                            help="Helps pick the right tenant when a building houses several organizations.")
    max_pages = st.slider("Page budget", 4, 40, SETTINGS.max_pages,
                          help="Max pages fetched for extraction. Requests are rate-limited and honor robots.txt.")
    authorized = st.checkbox("I am authorized to assess this target")
    run = st.button("Run reconnaissance", type="primary", use_container_width=True)
    st.divider()
    st.markdown("**Models:** " + f"`{SETTINGS.primary_model}` → fallback `{SETTINGS.fallback_model}` (Groq)")

if run:
    state = initial_state(address, company or None, authorized, max_pages)
    final: dict = dict(state)
    with st.status("Running workflow…", expanded=True) as status:
        try:
            for update in get_graph().stream(state, stream_mode="updates"):
                for node, delta in update.items():
                    delta = delta or {}
                    st.write(f"**{NODE_LABELS.get(node, node)}**")
                    for line in delta.get("log", []):
                        st.write("  " + line)
                    for k, v in delta.items():
                        if isinstance(v, list) and isinstance(final.get(k), list):
                            final[k] = final[k] + v
                        else:
                            final[k] = v
        except Exception as e:  # last-resort safety net so the UI never shows a raw traceback
            final.setdefault("errors", []).append(f"Unexpected error: {e}")
            final["status"] = "failed"
        ok = final.get("status") != "failed" and final.get("report_path")
        status.update(label="Done" if ok else "Stopped", state="complete" if ok else "error")
    st.session_state["result"] = final

result = st.session_state.get("result")
if result:
    if result.get("status") == "failed" or not result.get("report_path"):
        st.error("The run did not complete.")
        for e in result.get("errors", []):
            st.write("• " + e)
    else:
        t, s = result.get("target", {}), result.get("summary", {})
        emps = result.get("employees", [])
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Organization", t.get("name", "")[:28])
        c2.metric("People found", len(emps))
        c3.metric("With email", sum(1 for e in emps if e.get("email")))
        c4.metric("Documents", len(result.get("documents", [])))
        st.markdown(f"**Website:** {t.get('website')} · **Scope:** `*.{result.get('scope_domain')}` · "
                    f"**Email format:** {s.get('email_format') or 'not determined'}")

        report = Path(result["report_path"])
        st.download_button("⬇️ Download Excel report", report.read_bytes(), file_name=report.name,
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           type="primary")

        tabs = st.tabs(["Summary", "Employees", "Role contacts", "Documents", "Crawl log", "Errors"])
        with tabs[0]:
            st.write(s.get("executive_summary", ""))
            if s.get("key_risks"):
                st.subheader("Key risks")
                st.markdown("\n".join(f"- {r}" for r in s["key_risks"]))
            if s.get("recommendations"):
                st.subheader("Recommendations")
                st.markdown("\n".join(f"- {r}" for r in s["recommendations"]))
        with tabs[1]:
            st.dataframe(pd.DataFrame(emps), use_container_width=True, hide_index=True)
        with tabs[2]:
            st.dataframe(pd.DataFrame(result.get("role_contacts", [])), use_container_width=True, hide_index=True)
        with tabs[3]:
            for d in result.get("documents", []):
                with st.expander(f"{d['title']} — {d['doc_type']} (sensitivity: {d['sensitivity']})"):
                    st.write(d["summary"])
                    st.markdown("\n".join(f"- {i}" for i in d.get("security_relevant_items", [])))
                    st.caption(d["url"])
        with tabs[4]:
            st.dataframe(pd.DataFrame(result.get("pages_visited", [])), use_container_width=True, hide_index=True)
        with tabs[5]:
            for e in result.get("errors", []) or ["None"]:
                st.write("• " + e)
