"""Schema-agnostic read-only querying over every CSV in data/ (and data/uploads/).

The site-ID lookups in data_tools.py cannot answer "how many A-17 incidents in total?" or "which Lahore sites
use the NS-220?". This module loads each CSV, learns the value vocabulary of its low-cardinality columns,
extracts filters from the question by exact value match (no LLM, no guessing), joins incident rows to the
site register (region / site_type) and returns exact counts, breakdowns and capped rows with evidence IDs.
"""
from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

from . import config

UPLOAD_DIR = config.DATA_DIR / "uploads"
MAX_ROWS = 25                 # rows returned to the LLM; counts always cover the full match
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ID_COLS = ("incident_id", "asset_id")          # never used as filters
MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
_cache: dict[str, tuple[float, list[dict]]] = {}


def csv_paths() -> list[Path]:
    paths = sorted(config.DATA_DIR.glob("*.csv"))
    if UPLOAD_DIR.exists():
        paths += sorted(UPLOAD_DIR.glob("*.csv"))
    return paths


def load(path: Path) -> list[dict]:
    mtime = path.stat().st_mtime
    hit = _cache.get(str(path))
    if hit and hit[0] == mtime:
        return hit[1]
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]
    _cache[str(path)] = (mtime, rows)
    return rows


def tables() -> dict[str, list[dict]]:
    out = {}
    for p in csv_paths():
        try:
            rows = load(p)
        except Exception:  # noqa: BLE001 - one broken CSV must not take the tool down
            continue
        if rows:
            out[p.relative_to(config.PROJECT).as_posix()] = rows
    return out


def validate_csv_upload(name: str, data: bytes) -> str:
    """Return a cleaned file name, or raise ValueError. Used by the UI before saving into data/uploads."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("CSV larger than 5 MB.")
    text = data.decode("utf-8-sig", errors="replace")
    header = next(csv.reader(text.splitlines()), [])
    if len(header) < 2 or not all(h.strip() for h in header):
        raise ValueError("First row must be a header with at least two named columns.")
    stem = re.sub(r"[^A-Za-z0-9_-]", "_", Path(name).stem)[:40] or "upload"
    return f"{stem}.csv"


def _enrich(name: str, rows: list[dict], all_tables: dict[str, list[dict]]) -> list[dict]:
    """Join to the site register on site_id so incident rows can be filtered by region / site_type."""
    reg_name = next((n for n in all_tables if n.endswith("site_register.csv")), None)
    if not reg_name or name == reg_name or "site_id" not in rows[0]:
        return rows
    reg = {r["site_id"]: r for r in all_tables[reg_name]}
    extra = [c for c in all_tables[reg_name][0] if c not in rows[0] and c != "asset_id"]
    return [{**r, **{c: reg.get(r["site_id"], {}).get(c, "") for c in extra}} for r in rows]


def _vocab(rows: list[dict]) -> dict[str, set[str]]:
    vocab = {}
    for col in rows[0]:
        if col in ID_COLS or "date" in col:
            continue
        vals = {r[col] for r in rows if r[col]}
        if 1 < len(vals) <= 40 and all(len(v) <= 40 for v in vals):
            vocab[col] = vals
    return vocab


def _date_filter(question: str) -> tuple[str | None, str | None]:
    """'2026' -> year prefix, '2026-10' / 'october 2026' -> month prefix."""
    if m := re.search(r"\b(20\d{2})-(\d{2})\b", question):
        return f"{m.group(1)}-{m.group(2)}", None
    q = question.lower()
    year = (re.search(r"\b(20\d{2})\b", q) or [None, None])[1]
    for name, num in MONTHS.items():
        if re.search(rf"\b{name}\b", q):
            return (f"{year}-{num:02d}" if year else None), (f"-{num:02d}-" if not year else None)
    return (year, None)


def _matches(question: str, vocab: dict[str, set[str]]) -> dict[str, list[str]]:
    found = {}
    for col, vals in vocab.items():
        hit = [v for v in vals if re.search(rf"(?<![\w-]){re.escape(v)}(?![\w-])", question, re.I)]
        if hit:
            found[col] = hit
    return found


CLAUSE_SPLIT = re.compile(r"\?|;|,\s*(?:and\s+)?|\s+and\s+(?=(?:which|what|how|list|who|where))", re.I)


def query(question: str, site_ids: list[str] | None = None, codes: list[str] | None = None,
          models: list[str] | None = None) -> dict:
    """Split compound questions into clauses so filters of one part never leak into another."""
    clauses = [c.strip() for c in CLAUSE_SPLIT.split(question) if len(c.strip()) > 8]
    if len(clauses) < 2:
        return _query(question, site_ids, codes, models)
    merged, searched = [], []
    for c in clauses:      # IDs are re-extracted per clause from its own text
        r = _query(c, None, None, None)
        searched = r.get("tables_searched", searched)
        for res in r.get("results", []):
            merged.append({"clause": c, **res})
    if not merged:
        return _query(question, site_ids, codes, models)
    return {"ok": True, "tables_searched": searched, "results": merged,
            "note": ("Each result answers only its own 'clause' of the question. Counts are exact over the supplied "
                     "CSV files (historical records / register only; not live telemetry). Rows are capped; "
                     "rely on matching_row_count for totals.")}


def _query(question: str, site_ids: list[str] | None = None, codes: list[str] | None = None,
          models: list[str] | None = None) -> dict:
    """Answer a counting / listing / filtering question from the CSV tables. Read-only, exact."""
    all_tables = tables()
    if not all_tables:
        return {"ok": False, "error": "No CSV tables available in data/."}
    results = []
    want_count = bool(re.search(r"\b(how many|count|number of|total)\b", question, re.I))
    for name, rows in all_tables.items():
        rows = _enrich(name, rows, all_tables)
        vocab = _vocab(rows)
        flt = _matches(question, vocab)
        if "warning_code" in rows[0]:
            if cs := {c.upper() for c in re.findall(r"[AHP]-\d{2}", question, re.I)}:
                flt["warning_code"] = sorted(cs)
        # IDs / codes / models extracted by the agent's regexes are authoritative for their columns
        for col, vals in (("site_id", site_ids), ("warning_code", codes), ("equipment_model", models)):
            if vals and col in rows[0]:
                flt[col] = sorted(set(flt.get(col, [])) | {v.upper() for v in vals})
        date_prefix, month_fragment = _date_filter(question)
        date_col = next((c for c in rows[0] if "date" in c), None)
        if not flt and not (date_col and (date_prefix or month_fragment)) and not want_count:
            continue
        sel = [r for r in rows if all(r[c] in v or r[c].upper() in v for c, v in flt.items())]
        if date_col and date_prefix:
            sel = [r for r in sel if r[date_col].startswith(date_prefix)]
        elif date_col and month_fragment:
            sel = [r for r in sel if month_fragment in r[date_col]]
        applied = dict(flt)
        if date_col and (date_prefix or month_fragment):
            applied[date_col] = [date_prefix or month_fragment]
        # skip tables the question says nothing about (only counted a table because of "how many")
        if not applied:
            continue
        breakdown = {}
        for col in vocab:
            if col not in applied and len(sel) > 0:
                breakdown[col] = dict(Counter(r[col] for r in sel if r[col]).most_common(8))
        id_col = next((c for c in ("incident_id", "site_id") if c in rows[0]), None)
        results.append({
            "table": name, "filters_applied": applied, "matching_row_count": len(sel),
            "table_row_count": len(rows),
            "rows": sel[:MAX_ROWS], "rows_truncated": len(sel) > MAX_ROWS,
            "distinct_sites": len({r["site_id"] for r in sel}) if "site_id" in rows[0] else None,
            "breakdown": breakdown if len(sel) > 1 else {},
            "evidence_ids": [r[id_col] for r in sel[:MAX_ROWS]] if id_col else [],
            "table_evidence_id": name,
        })
    if not results:
        return {"ok": True, "tables_searched": list(all_tables), "results": [],
                "message": "No table column values matched the question; nothing was counted."}
    return {"ok": True, "tables_searched": list(all_tables), "results": results,
            "note": ("Counts are exact over the supplied CSV files (historical records / register only; "
                     "not live telemetry). Rows are capped; rely on matching_row_count for totals.")}
