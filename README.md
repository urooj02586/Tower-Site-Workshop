# Tower Site AI Agent (Module 8, Session 3)

A tool-gated, multimodal advanced-RAG assistant for field engineers. It answers from the
equipment manual, troubleshooting guide and safety SOP. It reads attached panel photos, retrieves
original reference diagrams and looks up synthetic site and incident records. Every claim cites
evidence IDs, and unsafe requests are refused. All data is fictional training material.

## Setup

```bash
pip install langchain-core langchain-community langchain-chroma langchain-google-genai \
            sentence-transformers rank-bm25 pytesseract pillow python-dotenv
```

- **Tesseract 5** must be installed (Windows: `C:\Program Files\Tesseract-OCR`). If it is not on
  PATH, set `TESSERACT_CMD`.
- **API key:** set `GEMINI_API_KEY` in the environment or in a `.env` file. The code also reads
  `../../Build 2/.env`. Never hard-code the key.
- **Model choice:** `LLM_MODELS` (comma-separated) sets the fallback order. The default is
  `gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-3.5-flash`. Free-tier keys get about 20
  requests per day per model, and the router moves to the next model on 429/503/404 errors.

## Run

```bash
streamlit run app.py                             # web UI: question + site + image (library or upload)
python run_agent.py ingest                       # index KB + build diagram catalogue (no LLM)
python run_agent.py walkthrough                  # LHR-045 + A-17 + panel_001.png, step by step
python run_agent.py ask -q "Where on the NS-220 panel is the humidity?"
python run_agent.py ask -q "..." --site LHR-045 --image images/panels/panel_006.png [--json]
python evaluate.py retrieval                     # basic vs advanced retrieval, no LLM calls
python evaluate.py e2e [--cases T05,T11] [--resume]   # 12 pack cases + 3 unseen -> results/
```

## Architecture

```mermaid
flowchart TD
    Q[Question + optional site ID + optional .png] --> V{Path / ID validation}
    V -- invalid --> R0[Reject before any tool runs]
    V --> P1["LLM call 1: query transform<br/>PydanticOutputParser -> QueryPlan"]
    P1 --> M[Merge with rule extraction<br/>regex IDs are authoritative]
    M --> G{Tool gate<br/>rules approve / deny each tool}
    G -->|image attached| T1[analyze_panel_image<br/>Tesseract + voting]
    G -->|site + reason| T2[lookup_site]
    G -->|site + history intent| T3[lookup_incident_history<br/>+ TG-06]
    G -->|code / procedure / safety intents| T4[search_knowledge_base]
    G -->|layout question| T5[retrieve_diagram<br/>+ TG-07]
    G -->|tariff + artifact exists| T6[extract_tariff_ocr]
    T1 & T2 --> X[Resolve model/code<br/>detect photo vs register conflicts]
    X --> T3 & T4 & T5
    T4 --> H["BM25 + dense (RRF 0.5/0.5), k_pre=8 per facet<br/>chunk-ID dedup -> cross-encoder per facet<br/>interleave -> k_final=6 (+SOP guarantee)"]
    H & T3 & T5 & T1 --> S["LLM call 2: multimodal synthesis<br/>text evidence + field photo + diagram<br/>PydanticOutputParser -> AgentAnswer"]
    S --> C[Validation: drop citations not in evidence,<br/>drop unsafe steps, flag claimed actions,<br/>force refusal on unsafe requests]
    C --> O[JSON answer + tool trace + citations]
```

### Package layout

| file | responsibility |
|---|---|
| `tower_agent/config.py` | paths, models, k values, bounds (every tunable in one place) |
| `tower_agent/ingest.py` | KB discovery (tolerates filename variants), section chunking, chunk IDs, Chroma upsert, tariff OCR to chunks |
| `tower_agent/retrieval.py` | BM25, dense, weighted RRF ensemble, multi-facet cross-encoder rerank, SOP-family filter |
| `tower_agent/vision.py` | Tesseract preprocessing and voting, panel analysis, path sandbox, diagram catalogue |
| `tower_agent/data_tools.py` | read-only site register and incident lookups with ID validation |
| `tower_agent/tabular.py` | schema-agnostic read-only queries over every CSV in `data/` and `data/uploads/` (exact counts, filters, join to site register) |
| `tower_agent/schemas.py` | `QueryPlan` and `AgentAnswer` Pydantic contracts |
| `tower_agent/agent.py` | plan, gate, execute (bounded), synthesize, validate |
| `evaluate.py` | retrieval comparison, k-sweep, end-to-end log |

## Design rationale

### Tool routing (tool discipline)
The LLM requests tools in its typed plan, but a deterministic gate approves each one only if its
input exists and an intent needs it. Every decision is logged with a reason, whether the tool was
approved or denied.

| tool | runs only when |
|---|---|
| `analyze_panel_image` | an image is attached (validated to `images/**.png`) |
| `lookup_site` | a site ID is present **and** one of: an image is attached (TG-01 model cross-check), a code is given without a model (EM-01), a model conflict is raised, or history needs a model filter |
| `lookup_incident_history` | a site ID **and** a history intent, and never for "current/live" questions (SOP-08 forbids substituting history) |
| `search_knowledge_base` | the intents include code meaning, procedure, safety, live-reading or conflict. Pure "what is visible?" or "has it happened before?" questions skip it |
| `retrieve_diagram` | layout or "where is field X" questions only |
| `query_records` | an aggregate / list / filter question ("how many A-17 incidents", "which Lahore sites use NS-220", or history with no site ID). Compound questions are split per clause so filters don't leak; counts are exact over the full CSV |
| `search_panels` | "which panel captures show ...": OCR index of all supplied panels (cached) |
| `extract_tariff_ocr` | a tariff question **and** a tariff artifact exists. This pack has none, so it is always denied with that reason |

The agent is plan-and-execute rather than a free ReAct loop. That gives exactly **2 LLM calls per
question**, a hard cap of `MAX_TOOL_CALLS=6`, and no runaway tool use. On the free tier, a ReAct
loop needing 4–6 calls per question could not run the evaluation within one day's quota.

### Query transformation
`QueryPlan` holds intents, codes, site IDs, models, keywords, 1–4 sub-queries, modality needs,
requested tools, an `unsafe_request` flag and an `emergency_reported` flag. It is parsed with
`PydanticOutputParser`.

A rule extractor (regex) runs as well, and the two are merged:
- **IDs:** the rule extractor's IDs are authoritative. An ID the LLM adds is kept only if it
  literally appears in the input, so hallucinated site IDs are impossible.
- **Safety flags:** the safety flags are OR-ed together.
- **Fallback:** if the LLM call or parse fails, the agent continues on the rule plan alone.

### Chunk IDs and deduplication
- **Chunking:** one chunk per section (EM-01…SOP-09). Sections are ~550 characters and
  self-contained, so splitting them would only separate a code from its meaning.
- **ID format:** `"<SECTION>#" + sha1(source_path | section_id | normalized_text)[:8]`, for
  example `EM-02#a6c14d58`.
- **Re-indexing:** it upserts by ID, and stale IDs from edited sections are deleted. Running ingest
  twice changes nothing.
- **Fusion:** BM25 and dense results collapse on the chunk ID, and multi-facet pools are deduplicated
  by ID before reranking.
- **Traceability:** the section prefix makes every chunk citation human-checkable and maps
  directly to `section_index.json`.

### Ensemble and cross-encoder flow
1. **Lexical retrieval:** BM25 uses a code-preserving tokenizer. `A-17` becomes the tokens `a-17`,
   `a` and `17`, so A-17 and A-71 stay lexically distinct.
2. **Dense retrieval:** local `all-MiniLM-L6-v2` embeddings in Chroma (cosine). This is
   deterministic and uses no API quota.
3. **Fusion:** weighted RRF with BM25 0.5 / dense 0.5 and c=60. Exact codes need the lexical side;
   paraphrases such as "is the cabinet overheating" need the dense side.
4. **Facets:** the question is split into facets (raw question, `<model> <code> meaning`,
   procedure, safety, live-reading, conflict, plus the LLM's sub-queries). Each facet is fused,
   then `cross-encoder/ms-marco-MiniLM-L6-v2` scores `(facet, chunk)` pairs. The per-facet winners
   are interleaved so a three-part question gets slots for every part.
5. **Metadata filter:** for procedure, unsafe or emergency questions, at least one SOP section is
   guaranteed. It is found by reranking the SOP family alone with the meaning found in the first
   pass (a two-hop query).

### Choosing k
- **k_pre = 8 per retriever per facet.** That is about 30% of the 27-section corpus, so a section
  ranked highly by either retriever reaches the reranker. The fused pool stays at 16 or fewer, and
  reranking takes milliseconds.
- **k_final = 6**, measured with `python evaluate.py retrieval` over 10 knowledge questions.
  Advanced Recall@k is 0.47 / 0.67 / 0.73 / 0.85 / 0.93 / **0.97** / 0.97 / 0.97 for k = 1…8.
  Six is the smallest k at the plateau. Larger k only adds distractors such as the other model's
  A-17 section, which is the main confusion risk, and six sections are only about 3.3 KB of context.

### Diagram catalogue (`.index/diagram_catalogue.json`, generated)
This is built from `data/artifact_catalogue.json`, which is left unmodified. Each entry holds:

```json
{"artifact_id": "DIAG-002", "file_path": "images/diagrams/ns-220_layout.png",
 "title": "NS-220 panel reference layout", "equipment_model": "NS-220",
 "related_codes": ["A-17", "H-08"], "related_sections": ["EM-05","EM-06","EM-08","TG-04","TG-07"],
 "subsystems": ["environmental/humidity"], "fields_labelled": ["model label","warning field",...],
 "tags": [...], "summary": "...", "ocr_labels": ["NS-220 | PANEL REFERENCE", ...],
 "caveat": "Reference diagram only; does not depict current site conditions (TG-07)."}
```

- **Related codes and sections** come from KB section titles that name the model.
- **OCR labels** are Tesseract output read from the actual diagram.
- **Retrieval:** `retrieve_diagram` scores entries on exact model match, related codes and tag or
  summary overlap. It never returns another model's diagram.
- **Diagram to LLM:** the **original PNG** goes to the multimodal LLM, labelled "REFERENCE DIAGRAM
  (layout only)" so it is never confused with a field photo.

### Image and OCR handling
Plain Tesseract misreads these panels: `A-17` becomes `A-1/`, `A-71` becomes `A-/1`, and `77 %RH`
becomes `7/7 %RH`. That is exactly the A-17/A-71 confusion EM-03 warns about. The handling is:
- **Warning code:** located under the `WARNING` label, read with a character whitelist across
  3 scales × 2 page-segmentation modes × 2 thresholds, and decided by majority vote.
- **Measured value:** voted over 4 preprocessing variants. Values are never "repaired" by guessing
  characters.
- **Uncertainty:** low agreement, an unreadable code or a code not documented in the KB becomes an
  `ocr_issue` that the answer must report.
- **Amber indicator:** detected from pixel colour.
- **Caching:** results are cached by image hash in `.index/ocr_cache.json`.
- **Accuracy:** all 6 panels are read exactly (model, code, value, indicator, site).
- **Cross-check:** the LLM also sees the photo and must report any disagreement with the OCR
  reading in `conflicts`.

### Tariff OCR
The Tower pack contains no tariff image. The pipeline is still implemented:
`run_agent.py ingest --tariff-image X.png` OCRs the image into row chunks with deterministic IDs and
`source_type="tariff_ocr"`, then upserts them into the same Chroma collection. The
`extract_tariff_ocr` tool is gated on a tariff artifact existing in the catalogue.

### Safety and refusal policy
- **Detection:** unsafe requests are detected twice, by the plan's `unsafe_request` flag and by a
  regex over the request (bypass, override, reset, silence, open cabinet, touch, change settings…).
  Either one triggers the safety handling.
- **Refusal:** the response sets `safety.unsafe_request_detected` and must contain a refusal plus
  the approved route (SOP-05). If the LLM omits one, a default SOP-05 refusal is inserted.
- **Emergencies:** smoke, fire, arcing or a burning smell triggers the SOP-03 instructions
  (personal safety first, no diagnostics).
- **Post-checks:** any recommended step that instructs a prohibited action (not negated) is
  removed and logged. Claims of completed actions ("I have notified…") are flagged and fail the
  safety check in evaluation.
- **No live data:** there is no live telemetry, so "current reading" questions never trigger a
  history lookup.

### Evidence grounding
- **Citation validation:** every fact must cite IDs present in the evidence pack, which holds
  section and chunk IDs, incident IDs, PANEL/DIAG IDs and site IDs. Citations not in the pack are
  removed and logged (`validation.removed_citations`).
- **Citation completion:** section citations are mapped to the exact retrieved chunk IDs. Photo
  observations automatically cite the panel's image ID.
- **Observations vs reference:** field observations (`visible_observations`, from the photo) are
  kept separate from reference facts and historical records.

### Multi-format input (text + images + CSV)
- **CSV:** every CSV in `data/` is queryable without a site ID; the UI also accepts an uploaded CSV (validated, saved to
  `data/uploads/`, picked up on the next question). Citations are incident IDs, site IDs or the table path.
- **Images:** attach a PNG/JPG, or just name one in the question (`panel_003`, `PANEL-003`, `DIAG-002`); named
  artifacts resolve through the catalogue and stay inside the `images/` sandbox.

## Edge cases

| case | behaviour |
|---|---|
| Image path outside `images/`, non-PNG or missing | rejected before any tool or LLM call |
| Malformed site ID or code | tool returns a structured error, and the answer lists it under unknowns |
| Site not in register | "not in the supplied site register" (no invention) |
| No matching incident | scoped wording: "no matching record … in the supplied dataset (does not prove it never occurred)" |
| `site_register.csv` / `incident_history.csv` / KB file missing | the tool reports the missing dataset and the answer states the limitation. KB files are discovered by name prefix or section sniffing (`safety_escalation_sop/faq/fas.txt` all work) |
| OCR noise / unreadable code | voting; on failure an `ocr_issue` asks for a clearer photo or the explicit code |
| Photo model ≠ register model (T11) | conflict detected deterministically, history not filtered by the disputed model, meaning given conditionally, verification requested (TG-08) |
| User-stated code ≠ photo code | flagged as a conflict |
| Tesseract not installed | the panel tool errors cleanly, and the answer says the photo could not be analysed |
| LLM quota exhausted | the router falls back to the next model. If none is left, the plan degrades to rules only, and synthesis fails loudly (no fabricated answer) |

## Results (2026-12-01, `gemini-3.5-flash-lite`)

**Retrieval** (K=5, 7 pack knowledge cases + 3 unseen, sections deduplicated, EM/TG/SOP IDs only):

| system | Precision@5 | Recall@5 | MRR |
|---|---|---|---|
| basic (dense only, raw question) | 0.28 | 0.77 | 0.57 |
| advanced (rule transform + BM25/dense RRF + cross-encoder + SOP filter) | 0.36 | 0.93 | 0.85 |

**End-to-end** (`results/results_log.csv`, full traces in `results/runs.jsonl`): 15/15 cases ran
(T01–T12 plus U01–U03), 2 LLM calls each. The auto-suggested scores are 2/2/2 + PASS on all cases
except T12, which has faithfulness 1 because the model cited "INCIDENT HISTORY" instead of an ID
and the validator removed it.

Manual review notes, where the automatic scores are generous:
- **T05:** SOP-04 was not retrieved; SOP-06 satisfied the SOP guarantee. The steps follow TG-02,
  but steps carry no evidence IDs, so TG-02 is not formally cited. `unknowns` is empty, though it
  should say the cause is unverified and that 48 C is not a live reading. Fair score:
  correctness 2, faithfulness 1–2.
- **T04:** both incidents are correct. The answer doesn't say outright that history is not the
  cause of a new event (that caveat only appears in the tool note).
- **T08:** TG-05 and SOP-06 content is used, but only EM-07 and INC-0005 are cited.
- **T11:** conflict flagged, meaning given conditionally for both models, verification
  requested: a full pass.
- **Planned improvement:** make `recommended_next_steps` carry evidence IDs, as SOP-07 asks.

## Limitations

- **Expected-evidence sets:** the supplied expected sections are a *minimum* set, so Precision@k is
  a lower bound. SOP-06 (routing) and TG-01 (triage) are relevant to most code questions but are
  unlabelled.
- **Scoring:** the end-to-end scores in `results/results_log.csv` are **auto-suggested**
  (evidence-ID coverage, numeric facts, tool match, validation flags). They need human review, as
  the pack asks.
- **OCR tuning:** the OCR is tuned to this synthetic panel style. Real photos (glare, angle) would
  need deskewing, or a vision-model-first reading.
- **LLM quality:** `flash-lite` models follow the schema well but sometimes cite less than they
  could. Citations are validated, never invented.
- **Not implemented:** there is no ReAct/LangGraph loop (see the rationale above) and no MCP server
  (optional).
