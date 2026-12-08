"""CLI for the Tower Site Agent.

  python run_agent.py ask -q "What does A-17 mean on the NS-200?"
  python run_agent.py ask -q "..." --site LHR-045 --image images/panels/panel_001.png [--json]
  python run_agent.py walkthrough          # the LHR-045 + A-17 + photo case, step by step
  python run_agent.py ingest [--tariff-image path.png]   # (re)build index + diagram catalogue
"""
from __future__ import annotations

import argparse
import json
import warnings

warnings.filterwarnings("ignore")

WALKTHROUGH_Q = ("I'm at site LHR-045. The equipment panel shows warning A-17, and I've attached a photo. "
                 "Can you explain the warning, check whether this has happened before, and recommend the "
                 "approved procedure?")


def show(res: dict) -> None:
    if res.get("error"):
        print("REJECTED:", res["error"])
        return
    p = res["query_plan"]
    print(f"\n1) QUERY PLAN ({res['plan_mode']}): intents={p['intents']} codes={p['warning_codes']} "
          f"sites={p['site_ids']} models={p['equipment_models']} unsafe={p['unsafe_request']}")
    print("   sub-queries:", p["sub_queries"])
    print("\n2) TOOL GATE")
    for d in res["tool_decisions"]:
        mark = "RUN " if d["approved"] else "skip"
        print(f"   [{mark}] {d['tool']:24} {d['reason']}" + ("  (LLM asked)" if d["llm_requested"] else ""))
    print("\n3) TOOL TRACE")
    for t in res["tool_trace"]:
        print(f"   {t['tool']:24} {t['status']:5} {t['ms']:>5} ms  {t['summary']}")
    print("\n   resolved:", res["resolved"])
    print("   images sent to LLM:", res["images_sent_to_llm"])
    r = res["response"]
    print("\n4) ANSWER\n  ", r["answer"])
    for f in r["confirmed_facts"]:
        print(f"   - {f['statement']}  [{', '.join(f['evidence'])}]")
    for label, key in (("visible", "visible_observations"), ("next steps", "recommended_next_steps"),
                       ("unknowns", "unknowns"), ("conflicts", "conflicts")):
        if r[key]:
            print(f"   {label}:", *[f"\n     * {x}" for x in r[key]])
    if r["historical_summary"]:
        print("   history:", r["historical_summary"])
    print("   safety:", r["safety"], "\n   escalation:", r["escalation"], "| confidence:", r["confidence"])
    print("\n5) VALIDATION", res["validation"], "| citations:", res["citations"])
    print(f"   models: {res['llm_models_used']}  latency: {res['latency_s']} s")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("-q", "--question", required=True)
    a.add_argument("--site")
    a.add_argument("--image")
    a.add_argument("--json", action="store_true")
    sub.add_parser("walkthrough")
    i = sub.add_parser("ingest")
    i.add_argument("--tariff-image")
    args = ap.parse_args()

    if args.cmd == "ingest":
        from pathlib import Path

        from tower_agent import vision
        from tower_agent.ingest import tariff_ocr_chunks
        from tower_agent.retrieval import KnowledgeIndex

        kb = KnowledgeIndex()
        cat = vision.build_diagram_catalogue(kb.chunks)
        print(f"indexed {len(kb.chunks)} KB chunks; catalogue: {[c['artifact_id'] for c in cat]}; warnings={kb.warnings}")
        if args.tariff_image:
            from tower_agent.ingest import build_vector_store

            docs = tariff_ocr_chunks(Path(args.tariff_image))
            build_vector_store(kb.chunks + docs, kb.embeddings)
            for d in docs:
                print(" ", d.metadata["chunk_id"], d.page_content.splitlines()[-1])
        return

    from tower_agent.agent import TowerSiteAgent

    agent = TowerSiteAgent()
    if args.cmd == "walkthrough":
        print("Q:", WALKTHROUGH_Q)
        show(agent.ask(WALKTHROUGH_Q, "LHR-045", "images/panels/panel_001.png"))
        return
    res = agent.ask(args.question, args.site, args.image)
    print(json.dumps(res, indent=2, ensure_ascii=False, default=str) if args.json else "")
    if not args.json:
        show(res)


if __name__ == "__main__":
    main()
