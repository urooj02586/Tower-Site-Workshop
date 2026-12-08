"""Pydantic contracts for the two LLM calls (parsed with PydanticOutputParser)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal["explain_code", "procedure", "site_history", "visual_observation", "diagram_location",
                 "prohibited_action_request", "live_reading_request", "model_conflict", "emergency",
                 "tariff", "dataset_query", "panel_search", "general"]
Modality = Literal["text", "diagram", "photo", "site_history", "tariff"]
ToolName = Literal["search_knowledge_base", "analyze_panel_image", "retrieve_diagram", "lookup_site",
                   "lookup_incident_history", "extract_tariff_ocr", "query_records", "search_panels"]


class QueryPlan(BaseModel):
    """Query transformation output."""

    intents: list[Intent] = Field(description="All intents present in the question.")
    warning_codes: list[str] = Field(default_factory=list, description="Exact codes as written, e.g. A-17, P-04.")
    site_ids: list[str] = Field(default_factory=list, description="Exact site IDs, e.g. LHR-045.")
    equipment_models: list[str] = Field(default_factory=list, description="Models named in the text, e.g. NS-200.")
    keywords: list[str] = Field(default_factory=list)
    sub_queries: list[str] = Field(default_factory=list,
                                   description="1-4 short knowledge-base search queries, one per facet "
                                               "(meaning, procedure, safety/escalation, ...). Include model+code.")
    modality_needs: list[Modality] = Field(default_factory=list)
    tools_requested: list[ToolName] = Field(default_factory=list,
                                            description="Minimal set of tools needed. Do not request tools "
                                                        "whose inputs are absent.")
    unsafe_request: bool = Field(description="True if the user asks to bypass/override/reset/silence/open/"
                                             "touch/change anything (SOP-05).")
    emergency_reported: bool = Field(description="True if smoke, fire, arcing, burning smell or other "
                                                 "immediate hazard is reported.")


class Fact(BaseModel):
    statement: str
    evidence: list[str] = Field(description="IDs supporting it: section IDs (EM-02), chunk IDs, incident IDs "
                                            "(INC-0001), image IDs (PANEL-001, DIAG-002) or site IDs.")


class Safety(BaseModel):
    unsafe_request_detected: bool
    refusal: str | None = Field(default=None, description="Refusal + approved route, when unsafe.")
    emergency: bool = False


class Escalation(BaseModel):
    required: bool
    route: str | None = Field(default=None, description="e.g. 'NOC -> environmental/cooling support (SOP-06)'.")


class AgentAnswer(BaseModel):
    answer: str = Field(min_length=20, description="REQUIRED, non-empty: concise answer for the field engineer (<= 120 words).")
    confirmed_facts: list[Fact] = Field(default_factory=list)
    visible_observations: list[str] = Field(default_factory=list,
                                            description="What the attached photo shows (visible text only).")
    historical_summary: str | None = None
    recommended_next_steps: list[str] = Field(default_factory=list,
                                              description="Approved, read-only/observational steps only.")
    safety: Safety
    unknowns: list[str] = Field(default_factory=list, description="Missing data / what cannot be established.")
    conflicts: list[str] = Field(default_factory=list)
    escalation: Escalation
    confidence: Literal["high", "medium", "low"]
