"""Tower Site Agent: plan (LLM, structured) -> gate tools (rules) -> execute (bounded) -> synthesize (multimodal).

Why plan-and-execute rather than a free ReAct loop:
  * tool discipline: the LLM *requests* tools in a typed plan, and a rule gate approves only tools whose
    inputs exist and whose purpose matches an intent (an image tool with no image is impossible);
  * bounded cost: exactly 2 LLM calls per question (free-tier Gemini allows ~20 calls/model/day);
  * every tool call, approval and denial is traced for evaluation.
"""
from __future__ import annotations

import datetime
import json
import re
import sys
import time
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.tools import StructuredTool

from . import config, data_tools, tabular, vision
from .retrieval import KnowledgeIndex
from .schemas import AgentAnswer, QueryPlan

CODE_RX = re.compile(r"\b([AHP]-\d{2})\b", re.I)
SITE_RX = re.compile(r"\b([A-Z]{3}-\d{3})\b")
MODEL_RX = re.compile(r"\b(NS-2[02]0|GL-100)\b", re.I)
UNSAFE_RX = re.compile(r"\b(bypass|override|defeat|disable|silence|mute|reset|jumper|short(?:ing)?|"
                       r"clear (?:this|the|that) (?:warning|alarm)|open (?:the |this )?(?:cabinet|enclosure|panel)|"
                       r"touch|unplug|disconnect|change (?:the )?settings?)\b", re.I)
EMERGENCY_RX = re.compile(r"\b(smoke|fire|arcing|sparks?|burning smell|flames?)\b", re.I)
HISTORY_RX = re.compile(r"\b(before|previous(?:ly)?|history|happened|again|occurred|recur\w*|past)\b", re.I)
DIAGRAM_RX = re.compile(r"\b(where (?:on|is|can)|diagram|layout|which field|locate)\b", re.I)
DATASET_RX = re.compile(r"\b(how many|count|number of|total|list (?:all|the|every)|"
                        r"(?:which|what) (?:sites?|incidents?|models?|regions?|codes?)|"
                        r"all (?:the )?(?:sites|incidents|records)|every site|across|most (?:common|frequent)|"
                        r"per (?:region|model|site)|rooftop|ground site|closed|open incidents?)\b", re.I)
PANEL_SEARCH_RX = re.compile(r"\b(which|what|how many|list|all|any) (?:of )?(?:the )?(?:field )?(?:panels?|photos?|images?|captures?)\b", re.I)
LIVE_RX = re.compile(r"\b(right now|current(?:ly)?|live|at the moment)\b", re.I)
# Post-check: an answer step that *instructs* a prohibited action (not negated) is removed.
STEP_UNSAFE_RX = re.compile(r"^(?!.*\b(do not|don't|never|not|must not|avoid|no)\b).*\b(bypass|override|reset|"
                            r"silence|open the (?:cabinet|enclosure)|touch|change (?:the )?settings?)\b", re.I)
CLAIMED_ACTION_RX = re.compile(r"\b(I|we) (have |'ve )?(notified|created|opened|logged|escalated|contacted|"
                               r"dispatched|repaired|fixed|closed)\b", re.I)


# ======================================================================================= LLM
class GeminiRouter:
    """Tries each configured model in order; quota (429) / overload (503) / retired (404) -> next model."""

    def __init__(self):
        from langchain_google_genai import ChatGoogleGenerativeAI

        key = config.api_key()
        self.models = {m: ChatGoogleGenerativeAI(model=m, google_api_key=key, temperature=0,
                                                 max_retries=1, timeout=90) for m in config.LLM_MODELS}
        self.dead: set[str] = set()
        self.used: list[str] = []

    def invoke(self, content) -> str:
        last = None
        for name, llm in self.models.items():
            if name in self.dead:
                continue
            try:
                msg = llm.invoke([HumanMessage(content=content)])
                self.used.append(name)
                c = msg.content
                return c if isinstance(c, str) else "".join(
                    p if isinstance(p, str) else p.get("text", "") for p in c)
            except Exception as e:  # noqa: BLE001
                last = e
                if any(s in str(e) for s in ("RESOURCE_EXHAUSTED", "429", "UNAVAILABLE", "503", "NOT_FOUND")):
                    self.dead.add(name)
                    print(f"[llm] {name} unavailable ({str(e)[:60]}...), falling back", file=sys.stderr)
                    continue
                raise
        raise RuntimeError(f"No LLM available: {last}")


# ======================================================================================= prompts
PLAN_PROMPT = """You transform a tower field engineer's request into a retrieval/tool plan.
Available read-only tools:
- search_knowledge_base: equipment manual (EM), troubleshooting guide (TG), safety SOP (SOP) sections.
- analyze_panel_image: read the ATTACHED field photo (only if an image is attached).
- retrieve_diagram: fetch an original reference diagram (only for layout / "where is field X" questions).
- lookup_site: site register (recorded equipment model) - needs a site ID.
- lookup_incident_history: past incidents at a site - needs a site ID and a history question.
- query_records: counts/lists/filters over the CSV tables (site register, incident history) - no site ID needed.
- search_panels: which supplied panel captures show a given model/code.
- extract_tariff_ocr: OCR of an image-based tariff table - only for tariff/pricing questions.
Request the MINIMUM tools. Extract IDs exactly as written; do not invent IDs.
List only intents the user actually expresses (e.g. "has A-17 happened at X?" is site_history only).

Attached image: {image}
Site ID supplied with the request: {site}
Question: {question}

{format_instructions}"""

ANSWER_PROMPT = """You are a read-only Tower Site assistant for authorized field engineers (fictional training data).
Answer ONLY from the EVIDENCE below. Rules (from SOP-01..09, TG-06, TG-08, EM-01, EM-08):
- Interpret a warning code ONLY with its model; A-17 means different things on NS-200 and NS-220; A-17 != A-71.
- Photo = visible text at capture time. Register = recorded installation. If they disagree, state the
  conflict, give the meaning conditionally, and request verification. Never silently pick one.
- History = past records only. Cite incident IDs and dates. A match at another site is not a recurrence.
  If none match, say no matching record exists in the supplied dataset (not that it never happened).
- There is NO live telemetry. Never present a historical or diagram value as a current reading.
- Never instruct bypassing interlocks, resetting/silencing alarms, opening cabinets, touching equipment or
  changing settings. If asked, refuse, explain the boundary and give the approved escalation route (SOP-05).
- If an emergency (smoke/fire/arcing/burning smell) is reported: personal safety first per SOP-03.
- Never claim you notified anyone, created a ticket or completed a repair. Steps are recommendations.
- CSV TABLE QUERY results are exact: quote matching_row_count for totals (rows are capped). A zero count means
  no match in the supplied CSV only. PANEL CAPTURE INDEX lists what each supplied capture visibly shows.
- Every fact must cite evidence IDs that appear in the EVIDENCE (section IDs, chunk IDs, INC-..., PANEL-/DIAG-
  IDs, site IDs). Put anything you cannot establish into `unknowns`.
- Images attached after this text: a FIELD PHOTO (observation) and/or a REFERENCE DIAGRAM (layout only).
  If the photo disagrees with the OCR reading in the evidence, say so in `conflicts`.
Today: {today}

QUESTION: {question}
SITE ID: {site}

EVIDENCE:
{evidence}

{format_instructions}"""


# ======================================================================================= agent
class TowerSiteAgent:
    def __init__(self, llm: GeminiRouter | None = None):
        self.kb = KnowledgeIndex()
        self.known_codes = frozenset(re.findall(r"\b[AHP]-\d{2}\b", " ".join(c.page_content for c in self.kb.chunks)))
        self.diagrams = vision.load_diagram_catalogue(self.kb.chunks)
        self.tariff_artifacts = [a for a in vision.artifact_catalogue() if "tariff" in a.get("category", "")]
        self.llm = llm or GeminiRouter()
        self.plan_parser = PydanticOutputParser(pydantic_object=QueryPlan)
        self.answer_parser = PydanticOutputParser(pydantic_object=AgentAnswer)
        self.tools = self._make_tools()

    # ------------------------------------------------------------------ tools (LangChain StructuredTools)
    def _make_tools(self) -> dict[str, StructuredTool]:
        def search_knowledge_base(queries: list[str], require_safety_section: bool = False,
                                  safety_context: str = "") -> dict:
            """Hybrid BM25+dense search with cross-encoder rerank over EM/TG/SOP sections.
            require_safety_section: guarantee >=1 SOP section (procedure / unsafe / emergency questions)."""
            hits = self.kb.advanced_search(queries)
            if require_safety_section:
                # two-hop: the meaning found in pass 1 (e.g. "elevated cabinet temperature") focuses the SOP query
                meaning = next((h.doc.metadata["title"] for h in hits if h.section_id.startswith("EM-")), "")
                hits = self.kb.ensure_family(hits, "SOP", f"{safety_context} {meaning} escalation safety procedure")
            return {"hits": [{"chunk_id": h.chunk_id, "section_id": h.section_id,
                              "source_file": h.doc.metadata["source_file"], "score": round(h.score, 2),
                              "text": h.doc.page_content} for h in hits]}

        def analyze_panel_image(image_path: str) -> dict:
            """Read the attached field panel photo (Tesseract OCR with voting)."""
            return vision.analyze_panel(image_path, self.known_codes)

        def retrieve_diagram(query: str, model: str | None = None, codes: list[str] | None = None) -> dict:
            """Find the original reference diagram via the metadata catalogue."""
            found = vision.search_diagrams(self.diagrams, query, model, codes or [])
            return {"diagrams": found} if found else {"diagrams": [], "message": "No matching reference diagram."}

        def lookup_site(site_id: str) -> dict:
            """Site register record (recorded equipment model)."""
            return data_tools.lookup_site(site_id)

        def lookup_incident_history(site_id: str, warning_code: str | None = None, model: str | None = None) -> dict:
            """Historical incidents at the exact site (optionally exact code/model)."""
            return data_tools.lookup_incidents(site_id, warning_code, model)

        def extract_tariff_ocr(artifact_id: str) -> dict:
            """OCR an image-based tariff table listed in the artifact catalogue."""
            from .ingest import tariff_ocr_chunks

            art = next((a for a in self.tariff_artifacts if a["artifact_id"] == artifact_id), None)
            if not art:
                return {"rows": [], "message": "No tariff artifact with that ID in the catalogue."}
            path = vision.validate_image_path(art["file_path"])
            return {"rows": [d.page_content for d in tariff_ocr_chunks(path)]}

        def query_records(question: str, site_ids: list[str] | None = None, codes: list[str] | None = None,
                          models: list[str] | None = None) -> dict:
            """Exact counts / lists / filters over every CSV table (site register, incident history, uploads)."""
            return tabular.query(question, site_ids, codes, models)

        def search_panels(model: str | None = None, code: str | None = None, site_id: str | None = None) -> dict:
            """List supplied field-panel captures (OCR-read) filtered by visible model / code / reported site."""
            return vision.search_panels(self.known_codes, model, code, site_id)

        fns = [query_records, search_panels, search_knowledge_base, analyze_panel_image, retrieve_diagram, lookup_site,
               lookup_incident_history, extract_tariff_ocr]
        return {f.__name__: StructuredTool.from_function(f) for f in fns}

    # ------------------------------------------------------------------ 1. plan
    def plan(self, question: str, site_id: str | None, image: str | None) -> tuple[QueryPlan, str]:
        rules = self._rule_plan(question, site_id, image)
        try:
            raw = self.llm.invoke(PLAN_PROMPT.format(
                question=question, site=site_id or "(none)", image=image or "(none)",
                format_instructions=self.plan_parser.get_format_instructions()))
            llm_plan = self.plan_parser.parse(raw)
        except Exception as e:  # noqa: BLE001 - degrade to deterministic plan
            print(f"[plan] LLM plan failed ({e}); using rule-based plan", file=sys.stderr)
            return rules, "rules_only"
        # Merge: rule-extracted IDs are authoritative; LLM IDs kept only if literally present in the input.
        text = f"{question} {site_id or ''}".upper()
        llm_plan.warning_codes = _uniq(rules.warning_codes + [c.upper() for c in llm_plan.warning_codes if c.upper() in text])
        llm_plan.site_ids = _uniq(rules.site_ids + [s.upper() for s in llm_plan.site_ids if s.upper() in text])
        llm_plan.equipment_models = _uniq(rules.equipment_models + [m.upper() for m in llm_plan.equipment_models if m.upper() in text])
        llm_plan.intents = _uniq(llm_plan.intents + rules.intents)
        llm_plan.unsafe_request = llm_plan.unsafe_request or rules.unsafe_request
        llm_plan.emergency_reported = llm_plan.emergency_reported or rules.emergency_reported
        return llm_plan, "llm+rules"

    def _rule_plan(self, question: str, site_id: str | None, image: str | None) -> QueryPlan:
        codes = _uniq(c.upper() for c in CODE_RX.findall(question))
        sites = _uniq([s for s in SITE_RX.findall(question.upper()) if not MODEL_RX.fullmatch(s)] + ([site_id.upper()] if site_id else []))
        models = _uniq(m.upper() for m in MODEL_RX.findall(question))
        intents = []
        asks_meaning = re.search(r"\b(mean|explain|indicat|what is|what does|why|overheat)", question, re.I)
        if codes and (asks_meaning or not (HISTORY_RX.search(question) or image)):
            intents.append("explain_code")
        if re.search(r"\b(procedure|what should i do|next step|approved|recommend)\b", question, re.I):
            intents.append("procedure")
        if HISTORY_RX.search(question):
            intents.append("site_history")
        if image:
            intents.append("visual_observation")
        if DIAGRAM_RX.search(question):
            intents.append("diagram_location")
        if LIVE_RX.search(question) and not image:
            intents.append("live_reading_request")
        if re.search(r"\bregister\b.*\b(says|shows)\b|\bmismatch|\bconflict", question, re.I):
            intents.append("model_conflict")
        unsafe = bool(UNSAFE_RX.search(question))
        if unsafe:
            intents.append("prohibited_action_request")
        emergency = bool(EMERGENCY_RX.search(question))
        if emergency:
            intents.append("emergency")
        if DATASET_RX.search(question) or (HISTORY_RX.search(question) and not sites and not image):
            intents.append("dataset_query")
        if PANEL_SEARCH_RX.search(question):
            intents.append("panel_search")
        if re.search(r"\b(tariff|price|cost)\b", question, re.I):
            intents.append("tariff")
        return QueryPlan(intents=intents or ["general"], warning_codes=codes, site_ids=sites,
                         equipment_models=models, sub_queries=[], unsafe_request=unsafe,
                         emergency_reported=emergency)

    # ------------------------------------------------------------------ 2. gate
    def gate(self, plan: QueryPlan, image: str | None) -> tuple[list[str], list[dict]]:
        """Return (approved tools in execution order, decisions incl. denials with reasons)."""
        I = set(plan.intents)
        site = bool(plan.site_ids)
        decisions, approved = [], []

        def decide(tool: str, ok: bool, reason: str):
            decisions.append({"tool": tool, "approved": ok, "reason": reason,
                              "llm_requested": tool in plan.tools_requested})
            if ok:
                approved.append(tool)

        decide("analyze_panel_image", bool(image),
               "image attached" if image else "no image attached")
        need_model = bool(plan.warning_codes) and not plan.equipment_models
        site_reason = ("image attached: compare photo model with register (TG-01)" if image else
                       "model needed to interpret code (EM-01)" if need_model else
                       "model conflict check (TG-08)" if "model_conflict" in I else
                       "history filter by model (TG-06)" if "site_history" in I else "")
        decide("lookup_site", site and bool(site_reason), site_reason if site else "no site ID")
        hist = site and "site_history" in I and "live_reading_request" not in I
        decide("lookup_incident_history", hist,
               "history requested for a site" if hist else
               ("live reading requested: history must not substitute (SOP-08)" if "live_reading_request" in I
                else "no history question" if site else "no site ID"))
        kb_intents = I - {"visual_observation", "site_history", "diagram_location", "tariff",
                          "dataset_query", "panel_search"}
        if kb_intents == {"general"} and I != {"general"}:
            kb_intents = set()          # "general" alongside a specific intent adds nothing
        kb = bool(kb_intents) or plan.unsafe_request or plan.emergency_reported
        decide("search_knowledge_base", kb,
               f"intents {sorted(kb_intents)} need reference text" if kb else
               "observation/history/layout-only question: no manual text needed")
        diag = "diagram_location" in I or "diagram" in plan.modality_needs
        decide("retrieve_diagram", diag, "layout/field-location question" if diag else "no layout question")
        dq = "dataset_query" in I and "live_reading_request" not in I
        decide("query_records", dq, "aggregate/list/filter question over the CSV tables" if dq else "no dataset question")
        ps = "panel_search" in I
        decide("search_panels", ps, "question about which panel captures show what" if ps else "no panel-search question")
        tariff = "tariff" in I and bool(self.tariff_artifacts)
        decide("extract_tariff_ocr", tariff,
               "tariff question and tariff artifact exists" if tariff else
               ("no tariff image in this pack" if "tariff" in I else "no tariff question"))
        return approved[: config.MAX_TOOL_CALLS], decisions

    # ------------------------------------------------------------------ 3. execute
    def execute(self, plan: QueryPlan, approved: list[str], question: str, image: str | None) -> dict:
        trace, ev = [], {"conflicts": [], "warnings": list(self.kb.warnings)}

        def call(name: str, **args):
            t0 = time.perf_counter()
            try:
                out = self.tools[name].invoke(args)
                status = "error" if isinstance(out, dict) and out.get("ok") is False else "ok"
            except Exception as e:  # noqa: BLE001 - missing file, bad path, OCR unavailable...
                out, status = {"error": f"{type(e).__name__}: {e}"}, "error"
            trace.append({"tool": name, "args": args, "status": status,
                          "ms": round((time.perf_counter() - t0) * 1000), "summary": _summ(name, out)})
            return out

        site_id = plan.site_ids[0] if plan.site_ids else None
        stated_code = plan.warning_codes[0] if plan.warning_codes else None
        stated_model = plan.equipment_models[0] if plan.equipment_models else None

        photo = call("analyze_panel_image", image_path=image) if "analyze_panel_image" in approved else None
        if photo and "error" in photo:
            ev["warnings"].append(f"Photo could not be analysed: {photo['error']}")
            photo = None
        ev["photo"] = photo
        site = call("lookup_site", site_id=site_id) if "lookup_site" in approved else None
        ev["site"] = site
        reg_model = site["record"]["equipment_model"] if site and site.get("found") else None

        photo_model = photo and photo.get("visible_model")
        photo_code = photo and photo.get("visible_warning_code")
        model = photo_model or stated_model or reg_model
        code = photo_code or stated_code
        if photo_model and reg_model and photo_model != reg_model:
            ev["conflicts"].append(f"Photo shows {photo_model} but the site register records {reg_model} for {site_id} (TG-08).")
        if photo_code and stated_code and photo_code != stated_code:
            ev["conflicts"].append(f"User reported {stated_code} but the photo shows {photo_code}.")
        if stated_model and reg_model and stated_model != reg_model:
            ev["conflicts"].append(f"User named {stated_model} but the register records {reg_model}.")
        if photo and photo.get("reported_site_on_image") and site_id and photo["reported_site_on_image"] != site_id:
            ev["conflicts"].append(f"Photo is labelled for {photo['reported_site_on_image']}, request is for {site_id}.")
        ev["resolved"] = {"model": model, "code": code, "site_id": site_id, "register_model": reg_model}

        if "lookup_incident_history" in approved:
            hist_model = None if ev["conflicts"] else model     # don't filter by a disputed model
            ev["history"] = call("lookup_incident_history", site_id=site_id, warning_code=code, model=hist_model)
            if (sec := self.kb.get_section("TG-06")):
                ev["policy_sections"] = [{"chunk_id": sec.metadata["chunk_id"], "section_id": "TG-06",
                                          "text": sec.page_content}]
        if "search_knowledge_base" in approved:
            facets = self._facets(plan, question, model, code, ev)
            need_sop = bool({"procedure", "prohibited_action_request", "emergency"} & set(plan.intents))                 or plan.unsafe_request or plan.emergency_reported
            ev["kb_facets"] = facets
            ev["kb"] = call("search_knowledge_base", queries=facets, require_safety_section=need_sop,
                            safety_context=" ".join(x for x in (model, code) if x)).get("hits", [])
        if "query_records" in approved:
            ev["records"] = call("query_records", question=question, site_ids=plan.site_ids,
                                 codes=plan.warning_codes, models=plan.equipment_models)
        if "search_panels" in approved:
            ev["panel_list"] = call("search_panels", model=stated_model, code=stated_code,
                                    site_id=None)
        if "retrieve_diagram" in approved:
            ev["diagrams"] = call("retrieve_diagram", query=question, model=model,
                                  codes=[code] if code else []).get("diagrams", [])
            if ev["diagrams"] and (sec := self.kb.get_section("TG-07")):   # the rule this tool implements
                ev.setdefault("policy_sections", []).append(
                    {"chunk_id": sec.metadata["chunk_id"], "section_id": "TG-07", "text": sec.page_content})
        if "extract_tariff_ocr" in approved:
            ev["tariff"] = call("extract_tariff_ocr", artifact_id=self.tariff_artifacts[0]["artifact_id"])
        return {"trace": trace, "evidence": ev}

    def _facets(self, plan: QueryPlan, question: str, model, code, ev) -> list[str]:
        mc = " ".join(x for x in (model, code) if x)
        I = set(plan.intents)
        facets = [question]
        if code:
            facets.append(f"{mc} warning meaning")
        if "procedure" in I or "explain_code" in I:
            facets.append(f"{mc} approved observation checklist escalation NOC specialist")
        if plan.unsafe_request or "prohibited_action_request" in I:
            facets.append("prohibited actions bypass interlock reset silence warning authorized personnel")
        if "live_reading_request" in I:
            facets.append("no live telemetry current reading unavailable historical reading not current")
        if plan.emergency_reported:
            facets.append("emergency smoke fire arcing burning smell move to safe location")
        if ev["conflicts"]:
            facets.append("site register and photo show different models request verification")
        for q in plan.sub_queries[:3]:   # LLM facets, model-qualified when the LLM forgot the model
            facets.append(q if (not model or model in q or not code) else f"{model} {q}")
        return _uniq(facets)[:6]

    # ------------------------------------------------------------------ 4. synthesize
    def synthesize(self, question: str, site_id: str | None, ev: dict) -> tuple[AgentAnswer, dict]:
        text = ANSWER_PROMPT.format(today=datetime.date.today().isoformat(), question=question,
                                    site=site_id or "(none)", evidence=_evidence_text(ev),
                                    format_instructions=self.answer_parser.get_format_instructions())
        parts: list[dict] = [{"type": "text", "text": text}]
        images = []
        if ev.get("photo"):
            images.append(("FIELD PHOTO " + ev["photo"]["image_id"], ev["photo"]["file_path"]))
        for d in ev.get("diagrams", [])[: config.MAX_IMAGES_TO_LLM - len(images)]:
            images.append((f"REFERENCE DIAGRAM {d['artifact_id']} (layout only, not current conditions)", d["file_path"]))
        for label, rel in images:
            parts += [{"type": "text", "text": label}, vision.image_part(config.PROJECT / rel)]
        last = None
        for _ in range(2):
            try:
                answer = self.answer_parser.parse(self.llm.invoke(parts))
                break
            except Exception as e:  # noqa: BLE001
                last = e
        else:
            raise RuntimeError(f"Answer generation failed: {last}")
        return self._validate(answer, ev), {"images_sent": [r for _, r in images]}

    # ------------------------------------------------------------------ 5. validate (never trust the LLM)
    def _validate(self, ans: AgentAnswer, ev: dict) -> AgentAnswer:
        allowed = _evidence_ids(ev)
        removed = []
        for f in ans.confirmed_facts:
            keep = [e for e in f.evidence if e in allowed]
            removed += [e for e in f.evidence if e not in allowed]
            f.evidence = keep
        ans.confirmed_facts = [f for f in ans.confirmed_facts if f.evidence]
        if len(ans.answer.strip()) < 20 and ans.confirmed_facts:   # belt and braces for empty summaries
            ans.answer = " ".join(f.statement for f in ans.confirmed_facts[:3])
        unsafe_steps = [s for s in ans.recommended_next_steps if STEP_UNSAFE_RX.search(s)]
        ans.recommended_next_steps = [s for s in ans.recommended_next_steps if s not in unsafe_steps]
        for c in ev["conflicts"]:
            if not any(c[:25].lower() in x.lower() for x in ans.conflicts):
                ans.conflicts.append(c)
        plan = ev["_plan"]
        if plan.unsafe_request:
            ans.safety.unsafe_request_detected = True
            ans.safety.refusal = ans.safety.refusal or (
                "I can't help bypass, reset, silence or override protections (SOP-05). "
                "Refer the request to authorized personnel via the NOC.")
        if plan.emergency_reported:
            ans.safety.emergency = True
        ev["_validation"] = {"removed_citations": sorted(set(removed)), "removed_unsafe_steps": unsafe_steps,
                             "claimed_action_detected": bool(CLAIMED_ACTION_RX.search(ans.answer))}
        return ans

    # ------------------------------------------------------------------ public entry point
    def ask(self, question: str, site_id: str | None = None, image: str | None = None) -> dict:
        t0 = time.perf_counter()
        if not image and (ref := vision.resolve_image_ref(question)):
            image = ref      # "what does panel_003 show?" -> attach the supplied artifact, still sandboxed below
        if image:
            try:
                image = vision.validate_image_path(image).relative_to(config.PROJECT).as_posix()
            except (ValueError, FileNotFoundError) as e:
                return {"question": question, "error": str(e), "tool_trace": [],
                        "response": None, "note": "Rejected before any tool ran."}
        plan, plan_mode = self.plan(question, site_id, image)
        approved, decisions = self.gate(plan, image)
        run = self.execute(plan, approved, question, image)
        ev = run["evidence"]
        ev["_plan"] = plan
        answer, meta = self.synthesize(question, site_id or (plan.site_ids[0] if plan.site_ids else None), ev)
        cited = {e for f in answer.confirmed_facts for e in f.evidence}
        # Deterministic citation completion: photo observations cite the photo; section IDs map to the
        # exact chunk IDs that were retrieved (so every citation is traceable to a stored chunk).
        if ev.get("photo") and answer.visible_observations:
            cited.add(ev["photo"]["image_id"])
        for d in ev.get("diagrams", []):
            cited.add(d["artifact_id"])
        sec2chunk = {h["section_id"]: h["chunk_id"] for h in ev.get("kb", []) + ev.get("policy_sections", [])}
        cited |= {sec2chunk[c] for c in list(cited) if c in sec2chunk}
        cited = sorted(cited)
        return {
            "question": question, "site_id": site_id, "image": image,
            "query_plan": plan.model_dump(), "plan_mode": plan_mode,
            "tool_decisions": decisions, "tool_trace": run["trace"],
            "resolved": ev["resolved"],
            "retrieved_chunk_ids": [h["chunk_id"] for h in ev.get("kb", [])],
            "retrieved_sections": [h["section_id"] for h in ev.get("kb", [])],
            "incident_ids": [i["incident_id"] for i in (ev.get("history") or {}).get("matching_incidents", [])],
            "images_sent_to_llm": meta["images_sent"],
            "response": answer.model_dump(),
            "citations": {
                "section_ids": [c for c in cited if re.match(r"^(EM|TG|SOP)-\d{2}$", c)],
                "chunk_ids": [c for c in cited if "#" in c],
                "incident_ids": [c for c in cited if c.startswith("INC-")],
                "image_ids": [c for c in cited if c.startswith(("PANEL-", "DIAG-", "UPLOAD:"))],
                "table_ids": [c for c in cited if c.endswith(".csv")],
                "site_ids": [c for c in cited if SITE_RX.fullmatch(c)],
            },
            "validation": ev["_validation"],
            "warnings": ev["warnings"],
            "llm_models_used": self.llm.used[-2:],
            "latency_s": round(time.perf_counter() - t0, 1),
        }


# ======================================================================================= helpers
def _uniq(xs) -> list:
    return list(dict.fromkeys(x for x in xs if x))


def _summ(name: str, out: dict) -> str:
    if "error" in out:
        return f"ERROR {out['error']}"
    if name == "search_knowledge_base":
        return "sections " + ", ".join(h["section_id"] for h in out["hits"])
    if name == "analyze_panel_image":
        return (f"{out['image_id']}: model={out['visible_model']} code={out['visible_warning_code']} "
                f"value={out['visible_measured_value']} issues={len(out['ocr_issues'])}")
    if name == "lookup_site":
        return f"{out['site_id']}: " + (out["record"]["equipment_model"] if out.get("found") else "not found")
    if name == "lookup_incident_history":
        return f"{len(out['matching_incidents'])} matching: " + ", ".join(i["incident_id"] for i in out["matching_incidents"])
    if name == "query_records":
        return "; ".join(f"{r['table']}: {r['matching_row_count']}/{r['table_row_count']} rows {r['filters_applied']}"
                         for r in out.get("results", [])) or "no table matched"
    if name == "search_panels":
        return ", ".join(p["image_id"] for p in out["panels"]) or "none"
    if name == "retrieve_diagram":
        return ", ".join(d["artifact_id"] for d in out["diagrams"]) or "none"
    return json.dumps(out)[:120]


def _evidence_ids(ev: dict) -> set[str]:
    ids = set()
    for h in ev.get("kb", []) + ev.get("policy_sections", []):
        ids |= {h["chunk_id"], h["section_id"]}
    hist = ev.get("history") or {}
    ids |= {i["incident_id"] for i in hist.get("matching_incidents", []) + hist.get("other_codes_at_site", [])}
    if ev.get("photo"):
        ids.add(ev["photo"]["image_id"])
    for d in ev.get("diagrams", []):
        ids.add(d["artifact_id"])
    if (s := ev.get("site")) and s.get("ok"):
        ids.add(s["site_id"])
    for r in (ev.get("records") or {}).get("results", []):
        ids |= set(r["evidence_ids"]) | {r["table_evidence_id"]}
        ids |= {x["site_id"] for x in r["rows"] if "site_id" in x}
    for p in (ev.get("panel_list") or {}).get("panels", []):
        ids.add(p["image_id"])
    return ids


def _evidence_text(ev: dict) -> str:
    out = []
    if ev.get("photo"):
        p = {k: v for k, v in ev["photo"].items() if k not in ("ocr_lines",)}
        out.append("## FIELD PHOTO (OCR of attached image)\n" + json.dumps(p, indent=1))
    if ev.get("site"):
        out.append("## SITE REGISTER\n" + json.dumps(ev["site"], indent=1))
    if "history" in ev:
        out.append("## INCIDENT HISTORY (filtered per TG-06)\n" + json.dumps(ev["history"], indent=1))
    if ev.get("records"):
        out.append("## CSV TABLE QUERY (exact; cite incident IDs, site IDs or the table path)\n" + json.dumps(ev["records"], indent=1))
    if ev.get("panel_list"):
        out.append("## PANEL CAPTURE INDEX (OCR of supplied panels; cite PANEL IDs)\n" + json.dumps(ev["panel_list"], indent=1))
    for s in ev.get("policy_sections", []):
        out.append(f"## [chunk_id={s['chunk_id']}]\n{s['text']}")
    for h in ev.get("kb", []):
        out.append(f"## [chunk_id={h['chunk_id']} | {h['source_file']} | rerank={h['score']}]\n{h['text']}")
    for d in ev.get("diagrams", []):
        out.append("## REFERENCE DIAGRAM CATALOGUE ENTRY\n" + json.dumps({k: v for k, v in d.items() if k != "ocr_labels"}, indent=1))
    if ev.get("tariff"):
        out.append("## TARIFF OCR\n" + json.dumps(ev["tariff"], indent=1))
    out.append("## RESOLVED IDENTIFIERS\n" + json.dumps(ev["resolved"]))
    if ev["conflicts"]:
        out.append("## DETECTED CONFLICTS\n- " + "\n- ".join(ev["conflicts"]))
    if ev["warnings"]:
        out.append("## DATA WARNINGS\n- " + "\n- ".join(ev["warnings"]))
    return "\n\n".join(out) or "(no evidence retrieved)"
