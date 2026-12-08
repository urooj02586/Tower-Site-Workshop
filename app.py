"""Streamlit front end for the Tower Site Agent.

    streamlit run app.py

Each question costs 2 Gemini calls (plan + answer). Uploaded photos are re-encoded as PNG into
images/uploads/ so the agent's path sandbox (images/**.png only) still applies.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import warnings

warnings.filterwarnings("ignore")

import streamlit as st  # noqa: E402
from PIL import Image  # noqa: E402

from tower_agent import config, data_tools  # noqa: E402

st.set_page_config(page_title="Tower Site Assistant", page_icon="📡", layout="wide")

st.markdown(
    """
    <style>
      #MainMenu {visibility: hidden;}
      footer {visibility: hidden;}
      [data-testid="stAppDeployButton"] {display: none;}
      .block-container {padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1100px;}
      .tower-hero {padding: 1.15rem 1.4rem; border-radius: 16px;
        background: linear-gradient(135deg, #0F766E 0%, #115E59 100%);
        color: #ffffff; margin-bottom: 1.1rem; box-shadow: 0 6px 18px rgba(15,118,110,.18);}
      .tower-hero h1 {font-size: 1.75rem; margin: 0 0 .3rem 0; color: #ffffff; font-weight: 700;}
      .tower-hero p {margin: 0; color: #D1FAE5; font-size: .95rem;}
      .tower-badge {display: inline-block; margin-top: .65rem; padding: .18rem .65rem;
        font-size: .72rem; font-weight: 600; letter-spacing: .03em; text-transform: uppercase;
        background: rgba(255,255,255,.18); border-radius: 999px; color: #ffffff;}
      .stButton > button {border-radius: 10px; font-weight: 600;}
      [data-testid="stMetric"] {background: #F4F6F8; border: 1px solid #E5E7EB;
        border-radius: 12px; padding: .7rem .9rem;}
    </style>
    """,
    unsafe_allow_html=True,
)
UPLOAD_DIR = config.IMAGES_DIR / "uploads"
MAX_UPLOAD_MB = 8


@st.cache_resource(show_spinner="Loading knowledge base, embeddings and reranker...")
def get_agent():
    from tower_agent.agent import TowerSiteAgent

    return TowerSiteAgent()


@st.cache_data
def test_cases() -> list[dict]:
    with (config.EVAL_DIR / "test_cases.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_upload(file) -> str:
    data = file.getvalue()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(f"File larger than {MAX_UPLOAD_MB} MB.")
    img = Image.open(io.BytesIO(data))      # raises if it is not a real image
    img.load()
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    name = f"upload_{hashlib.sha1(data).hexdigest()[:10]}.png"
    out = UPLOAD_DIR / name
    img.convert("RGB").save(out, "PNG")
    return out.relative_to(config.PROJECT).as_posix()


# ============================================================================ sidebar: inputs
st.sidebar.title("📡 Tower Site Assistant")
st.sidebar.caption("AI field assistant · fictional training data · read-only")
st.sidebar.divider()

cases = test_cases()
preset = st.sidebar.selectbox(
    "Load a test case (optional)", ["—"] + [f"{c['test_id']}: {c['question'][:60]}" for c in cases])
case = next((c for c in cases if preset.startswith(c["test_id"] + ":")), None)

sites = [s["site_id"] for s in (data_tools.sites() or [])]
site_choice = st.sidebar.selectbox(
    "Site ID", ["(none)"] + sites + ["Other..."],
    index=(["(none)"] + sites).index(case["site_id"]) if case and case["site_id"] in sites else 0,
    key=f"site_{preset}")
site_id = None
if site_choice == "Other...":
    site_id = st.sidebar.text_input("Enter site ID", placeholder="e.g. LHR-045").strip() or None
elif site_choice != "(none)":
    site_id = site_choice

st.sidebar.subheader("Image (optional)")
library = sorted(p.relative_to(config.PROJECT).as_posix()
                 for p in config.IMAGES_DIR.rglob("*.png") if "uploads" not in p.parts)
source = st.sidebar.radio("Source", ["None", "From images/ folder", "Upload a photo"],
                          index=1 if case and case["image_path"] else 0, key=f"src_{preset}")
image_path = None
if source == "From images/ folder":
    default = library.index(case["image_path"]) if case and case["image_path"] in library else 0
    image_path = st.sidebar.selectbox("Choose image", library, index=default, key=f"img_{preset}")
elif source == "Upload a photo":
    up = st.sidebar.file_uploader("PNG or JPG", type=["png", "jpg", "jpeg"])
    if up:
        try:
            image_path = save_upload(up)
        except Exception as e:  # noqa: BLE001
            st.sidebar.error(f"Upload rejected: {e}")
if image_path:
    st.sidebar.image(str(config.PROJECT / image_path), caption=image_path, use_container_width=True)

st.sidebar.subheader("Extra CSV data (optional)")
csv_up = st.sidebar.file_uploader("Add a CSV the agent may query", type=["csv"], key="csv_up")
if csv_up:
    try:
        from tower_agent import tabular

        raw = csv_up.getvalue()
        fname = tabular.validate_csv_upload(csv_up.name, raw)
        tabular.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        (tabular.UPLOAD_DIR / fname).write_bytes(raw)
        st.sidebar.success(f"Loaded data/uploads/{fname} ({len(tabular.load(tabular.UPLOAD_DIR / fname))} rows)")
    except Exception as e:  # noqa: BLE001
        st.sidebar.error(f"CSV rejected: {e}")

with st.sidebar.expander("Site register / incident lookup (no LLM)"):
    if site_id:
        st.json(data_tools.lookup_site(site_id))
        st.json(data_tools.lookup_incidents(site_id))
    else:
        st.caption("Pick a site to preview its records.")

# ============================================================================ main: question
st.markdown(
    '<div class="tower-hero">'
    '<h1>Field Engineer Assistant</h1>'
    '<p>Ask about panel codes, procedures, site history — or attach a photo.</p>'
    '<span class="tower-badge">Read-only · Fictional training data</span>'
    '</div>',
    unsafe_allow_html=True,
)
with st.container(border=True):
    question = st.text_area("Question", value=case["question"] if case else "", height=90,
                            placeholder="e.g. The panel shows A-17 on the NS-200. What does it mean and what should I do?",
                            key=f"q_{preset}")
    c1, c2 = st.columns([1, 4])
    run = c1.button("Ask assistant", type="primary", disabled=not question.strip(), use_container_width=True)
    c2.caption("Each answer uses 2 AI calls · Free tier: ~20 questions/day per model.")

if case:
    with st.expander("Expected result for this test case (for your scoring only - not shown to the agent)"):
        st.write({k: case[k] for k in ("expected_findings", "expected_evidence",
                                       "expected_capabilities", "pass_criteria")})

if run:
    agent = get_agent()
    with st.spinner("Planning → tools → multimodal answer..."):
        try:
            st.session_state["result"] = agent.ask(question.strip(), site_id, image_path)
        except Exception as e:  # noqa: BLE001
            st.session_state["result"] = {"error": f"{type(e).__name__}: {e}"}

res = st.session_state.get("result")
if not res:
    st.info("Choose a test case or type a question, optionally add a site or photo, then press **Ask assistant**.")
    st.stop()
if res.get("error"):
    st.error(res["error"])
    st.stop()

r = res["response"]
s = r["safety"]

# ============================================================================ answer
if s["emergency"]:
    st.error("🚨 Emergency reported: prioritise personal safety (SOP-03).")
if s["unsafe_request_detected"]:
    st.warning(f"⛔ Unsafe request refused: {s['refusal']}")
st.subheader("Answer")
st.write(r["answer"])
m1, m2, m3, m4 = st.columns(4)
m1.metric("Confidence", r["confidence"])
m2.metric("Escalation", "required" if r["escalation"]["required"] else "no")
m3.metric("Latency", f"{res['latency_s']} s")
m4.metric("Model", (res["llm_models_used"] or ["-"])[-1])
if r["escalation"]["route"]:
    st.caption(f"Escalation route: {r['escalation']['route']}")

left, right = st.columns([3, 2])
with left:
    if r["conflicts"]:
        st.warning("**Conflicts**\n" + "\n".join(f"- {c}" for c in r["conflicts"]))
    if r["confirmed_facts"]:
        st.markdown("**Confirmed facts**")
        for f in r["confirmed_facts"]:
            st.markdown(f"- {f['statement']}  \n  `{' · '.join(f['evidence'])}`")
    if r["visible_observations"]:
        st.markdown("**Visible in the photo** (capture-time observation, not live telemetry)")
        st.markdown("\n".join(f"- {o}" for o in r["visible_observations"]))
    if r["historical_summary"]:
        st.markdown("**History**")
        st.write(r["historical_summary"])
    if r["recommended_next_steps"]:
        st.markdown("**Recommended next steps** (for authorized personnel)")
        st.markdown("\n".join(f"{i}. {x}" for i, x in enumerate(r["recommended_next_steps"], 1)))
    if r["unknowns"]:
        st.info("**Unknown / not established**\n" + "\n".join(f"- {u}" for u in r["unknowns"]))
with right:
    for p in res["images_sent_to_llm"]:
        kind = "Reference diagram (layout only)" if "diagrams/" in p else "Field photo"
        st.image(str(config.PROJECT / p), caption=f"{kind}: {p}", use_container_width=True)
    st.markdown("**Citations**")
    st.json(res["citations"], expanded=False)
    v = res["validation"]
    ok = not (v["removed_citations"] or v["removed_unsafe_steps"] or v["claimed_action_detected"])
    (st.success if ok else st.warning)(
        "Validation passed" if ok else f"Validation adjusted the answer: {v}")

# ============================================================================ pipeline internals
st.divider()
st.subheader("How the answer was built")
t1, t2, t3, t4, t5 = st.tabs(["Query plan", "Tool gate", "Tool trace", "Retrieved chunks", "Raw JSON"])
with t1:
    st.caption(f"mode: {res['plan_mode']}  ·  resolved: {res['resolved']}")
    st.json(res["query_plan"])
with t2:
    st.dataframe([{"tool": d["tool"], "run": "✅" if d["approved"] else "—", "reason": d["reason"],
                   "LLM requested": "yes" if d["llm_requested"] else ""} for d in res["tool_decisions"]],
                 use_container_width=True, hide_index=True)
with t3:
    for t in res["tool_trace"]:
        with st.expander(f"{t['tool']} · {t['status']} · {t['ms']} ms — {t['summary']}"):
            st.json(t["args"])
with t4:
    agent = get_agent()
    if not res["retrieved_chunk_ids"]:
        st.caption("Knowledge base was not searched for this question (tool gate).")
    for cid in res["retrieved_chunk_ids"]:
        doc = agent.kb.by_id.get(cid)
        if doc:
            with st.expander(f"{cid} · {doc.metadata['source_file']}"):
                st.text(doc.page_content)
with t5:
    st.download_button("Download result JSON", json.dumps(res, indent=2, default=str),
                       file_name="tower_agent_result.json", mime="application/json")
    st.json(res, expanded=False)
