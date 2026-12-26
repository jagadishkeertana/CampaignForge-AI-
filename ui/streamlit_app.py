"""CampaignForge AI: Streamlit front end (Pillar 7). A thin client of the FastAPI service.

    .venv\\Scripts\\python -m streamlit run ui\\streamlit_app.py

The API address comes from CAMPAIGNFORGE_API_URL (default http://localhost:8000).
Nothing here calls an LLM or reads keys: it only talks to the API.
"""
from __future__ import annotations

import os
import time

import requests
import streamlit as st

API = os.environ.get("CAMPAIGNFORGE_API_URL", "http://localhost:8000").rstrip("/")
POLL_S = 2
AGENTS = {
    "director": "Director (campaign planner)",
    "researcher": "Researcher (web research)",
    "copywriter": "Copywriter (cited copy)",
    "designer": "Designer (banners)",
    "strategist_qa": "Strategist & QA (budget, schedule, critic)",
    "assemble": "Assembling the kit",
}
MARK = {"done": "✅", "failed": "❌", "skipped": "⏭️", "started": "⏳"}

st.set_page_config(page_title="CampaignForge AI", layout="wide")
st.title("CampaignForge AI")
st.caption("One prompt → cited copy, banners, budget schedule and posts queued for your approval.")


def api_get(path: str) -> requests.Response:
    return requests.get(f"{API}{path}", timeout=30)


# The page reruns every POLL_S seconds while a run is going. Banner names carry a hash of their
# inputs (a revised banner gets a new name), so each (campaign, file) is downloaded once.
# A failed download raises, and Streamlit does not cache exceptions, so it is tried again.
@st.cache_data(show_spinner=False, max_entries=128)
def banner_bytes(job_id: str, name: str) -> bytes:
    r = api_get(f"/campaigns/{job_id}/banners/{name}")
    r.raise_for_status()
    return r.content


@st.cache_data(show_spinner=False, max_entries=16)
def kit_bytes(job_id: str, finished_at: str) -> bytes:  # finished_at: a new run, a new kit
    r = api_get(f"/campaigns/{job_id}/kit")
    r.raise_for_status()
    return r.content


def list_companies() -> list[dict]:
    """The companies of the API, asked again after 30 s: the page itself reruns every 2 s. When the
    API does not answer, the last list stays, so a chosen company is never swapped for the default."""
    asked, found = st.session_state.get("companies", (0.0, []))
    if time.time() - asked < 30:
        return found
    try:
        r = api_get("/companies")
        r.raise_for_status()
        found = r.json()["companies"]
    except (requests.RequestException, ValueError, KeyError):
        return found
    st.session_state["companies"] = (time.time(), found)
    return found


# ---------- company ----------------------------------------------------------------------
companies = {c["id"]: c for c in list_companies()}
company = None              # the default documents
if companies:               # until the first company exists the page looks as it always did
    company = st.selectbox("Company", [None, *companies], format_func=lambda i: companies[i]["name"] if i else "Default documents")
    st.caption("Add companies, documents, logos and allowed words, and build an index, in Proof Desk.")
    if company and companies[company]["index"] != "ready":
        st.warning(f"{companies[company]['name']} cannot start a campaign: " + {
            "no_documents": "it has no documents.", "not_indexed": "its documents are not indexed yet.",
            "out_of_date": "its index is out of date.",
        }.get(companies[company]["index"], "its index is not ready.") + " Open its Documents page in Proof Desk.")
# One form and one running campaign per company, so nothing typed or shown for one appears for another.
job_key = f"job_id:{company}" if company else "job_id"

# ---------- form -------------------------------------------------------------------------
with st.form(f"campaign:{company}" if company else "campaign"):
    product = companies[company]["name"] if company else "Zentrova Flow"
    request = st.text_area(
        "Campaign request",
        f"Launch a 2-week lead-gen campaign for {product} across LinkedIn, Instagram and YouTube",
        height=100)
    c1, c2, c3 = st.columns(3)
    budget = c1.text_input("Budget (USD, optional)", placeholder="Blank = amount in your request, else $5,000",
                           help="Blank = amount in your request, else \\$5,000")   # the box may cut the placeholder
    days = c2.number_input("Days (0 = length in your request, else 14)", min_value=0, max_value=90, value=0)
    max_rounds = c3.slider("Max revision rounds", 0, 3, 2)
    platforms = st.multiselect("Platforms (optional; empty = from the request)",
                               ["LinkedIn", "Instagram", "YouTube"])
    research = st.checkbox("Web research (competitors, pain points, platform trends; slower)", value=True)
    submitted = st.form_submit_button("Generate campaign", type="primary")

if submitted:
    payload = {"request": request, "max_rounds": max_rounds, "research": research}
    if company:
        payload["company"] = company
    if budget.strip():
        payload["budget"] = budget.strip()
    if days:
        payload["days"] = int(days)
    if platforms:
        payload["platforms"] = platforms
    try:
        r = requests.post(f"{API}/campaigns", json=payload, timeout=30)
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API at {API}: {exc}")
    else:
        if r.status_code == 202:
            st.session_state[job_key] = r.json()["id"]
        else:
            st.error(f"{r.status_code}: {r.json().get('detail', r.text)}")

job_id = st.session_state.get(job_key)
if not job_id:
    st.stop()

# ---------- status -----------------------------------------------------------------------
try:
    resp = api_get(f"/campaigns/{job_id}")
except requests.RequestException as exc:
    st.error(f"Cannot reach the API at {API}: {exc}")
    st.stop()
if resp.status_code != 200:
    st.error(f"{resp.status_code}: {resp.json().get('detail', resp.text)}")
    st.stop()
job = resp.json()
running = job["status"] in ("queued", "running")

st.divider()
st.subheader(f"Campaign {job_id} · {job['status']}")

# Notices and warnings first: what the reviewer must know before reading the copy.
for note in job["notices"]:
    st.warning(note, icon="📌")
if job["error"]:
    st.error(job["error"])
for err in job["errors"]:
    st.error(err)
if job["incomplete"]:
    st.error("Campaign kit incomplete: " + ", ".join(job["incomplete"]))
if job["warnings"]:
    with st.expander(f"Warnings ({len(job['warnings'])})"):
        for w in job["warnings"]:
            st.write(f"- {w}")

if running:
    agent = job["current_agent"] or "director"
    st.info(f"Working: **{AGENTS.get(agent, agent)}**  ·  revision round {job['revision_round']}", icon="⏳")

with st.expander("Agent progress", expanded=running):
    if not job["events"]:
        st.write("Starting…")
    for e in job["events"]:
        st.write(f"{MARK.get(e['status'], '•')} **{AGENTS.get(e['agent'], e['agent'])}**: {e['message']}")

# ---------- results ----------------------------------------------------------------------
if job["platforms"]:
    st.subheader("Assets")
    cols = st.columns(len(job["platforms"]))
    for col, p in zip(cols, job["platforms"]):
        with col:
            st.markdown(f"### {p['name']}")
            if p["score"] is not None:
                verdict = "pass" if p["passed"] else ("needs human review" if p["needs_review"] else "fail")
                st.metric("Critic score", f"{p['score']:g}/10", verdict,
                          delta_color="normal" if p["passed"] else "inverse")
            if p["banner"]:
                try:
                    st.image(banner_bytes(job_id, p["banner"]), width="stretch")
                except requests.RequestException as exc:
                    st.caption(f"Banner not loaded: {exc}")
            st.markdown(f"**{p['headline']}**")
            if p["slides"]:
                st.caption("Carousel slides")
                for s in p["slides"]:
                    st.text(f"{s['number']}. {s['text']}")
                st.caption("Caption")
            if p["script"]:
                st.caption("30-second ad script")
                for b in p["script"]:
                    st.text(f"{b['start_s']}-{b['end_s']}s  {b['voiceover']}")
                st.caption("Video description")
            st.text(p["post_text"])
            if p["citations"]:
                with st.expander(f"Citations ({len(p['citations'])})"):
                    for c in p["citations"]:
                        st.markdown(f"- {c['text']}")
                        for src in c["sources"]:
                            if src != c["text"]:
                                st.caption(f"source: {src}")
            if p["hard_failures"] or p["fixes"]:
                with st.expander("Critic notes"):
                    if p["hard_failures"]:
                        st.write("Hard checks failed: " + ", ".join(p["hard_failures"]))
                    for fix in p["fixes"]:
                        st.write(f"- {fix}")
                    if p["rubric"]:
                        st.json(p["rubric"])

if job["research_notes"] or job.get("research_gaps"):
    with st.expander("Market research (web results, unverified; never used as product claims)"):
        st.markdown(job["research_notes"].replace("$", "\\$"))
        for gap in job.get("research_gaps", []):   # why a section is empty
            st.warning(f"{gap['topic']} is empty: {gap['reason']}.")

if job["schedule"]:
    rows = job["schedule"]
    last_day = max(r["day"] for r in rows)
    st.subheader(f"{last_day}-day schedule")
    names = {p["platform"]: p["name"] for p in job["platforms"]}
    totals = {}
    for r in rows:
        totals[r["platform"]] = totals.get(r["platform"], 0) + r["spend_usd"]
    for col, (name, total) in zip(st.columns(len(totals) + 1), [*totals.items(), ("total", sum(totals.values()))]):
        col.metric(names.get(name, "Total budget"), f"${total:,.2f}")
    for note in job.get("assumptions", []):   # under the budget: what was not in the request
        st.caption("Assumption: " + note.replace("$", "\\$"))
    with st.expander("Day-by-day plan"):
        st.dataframe(rows, hide_index=True, width="stretch")
    if not running:
        st.caption(f"{job['queued_posts']} post(s) queued, waiting for approval. In the queue_status column, "
                   "queued = in the queue; held = needs review, cannot be approved yet; planned = a post day with "
                   "nothing in the queue; empty = no post that day.")

if job["kit_ready"]:
    try:
        st.download_button("Download campaign kit (.zip)", kit_bytes(job_id, job["finished_at"] or ""),
                           file_name=f"campaignforge_{job_id}_kit.zip", mime="application/zip",
                           type="primary")
    except requests.RequestException as exc:
        st.error(f"Kit not loaded: {exc}")
    st.caption(f"Output folder on the API host: {job['output_dir']}. Passing posts wait in its publish "
               "queue for approval (python -m campaignforge.review).")

if running:  # poll the API every 2 s while the run is in progress
    time.sleep(POLL_S)
    st.rerun()
