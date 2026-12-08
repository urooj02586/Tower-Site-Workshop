"""Read-only lookups over the synthetic site register and incident history (TG-06 rules)."""
from __future__ import annotations

import csv
import re
from functools import lru_cache

from . import config

SITE_ID_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
CODE_RE = re.compile(r"^[A-Z]-\d{2}$")


def _read(path) -> list[dict] | None:
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def sites() -> list[dict] | None:
    return _read(config.SITE_REGISTER)


@lru_cache(maxsize=1)
def incidents() -> list[dict] | None:
    return _read(config.INCIDENTS)


def lookup_site(site_id: str) -> dict:
    site_id = site_id.strip().upper()
    if not SITE_ID_RE.match(site_id):
        return {"ok": False, "error": f"Invalid site ID format: {site_id!r} (expected e.g. LHR-045)."}
    rows = sites()
    if rows is None:
        return {"ok": False, "error": "site_register.csv is missing; site details unavailable."}
    row = next((r for r in rows if r["site_id"] == site_id), None)
    if row is None:
        return {"ok": True, "site_id": site_id, "found": False,
                "message": f"{site_id} is not in the supplied site register."}
    return {"ok": True, "found": True, "site_id": site_id, "record": row,
            "evidence_id": site_id, "note": "Register shows the RECORDED installation, not what is on site now (EM-01)."}


def lookup_incidents(site_id: str, warning_code: str | None = None, model: str | None = None) -> dict:
    """Exact site (+ code, + model when given). Other codes at the site are listed separately so they are
    never mistaken for recurrences; same code at other sites is never counted (TG-06)."""
    site_id = site_id.strip().upper()
    if not SITE_ID_RE.match(site_id):
        return {"ok": False, "error": f"Invalid site ID format: {site_id!r}."}
    if warning_code and not CODE_RE.match(warning_code.upper()):
        return {"ok": False, "error": f"Invalid warning code format: {warning_code!r}."}
    rows = incidents()
    if rows is None:
        return {"ok": False, "error": "incident_history.csv is missing; history unavailable."}
    at_site = [r for r in rows if r["site_id"] == site_id]
    code = warning_code.upper() if warning_code else None
    matches = [r for r in at_site if (not code or r["warning_code"] == code)
               and (not model or r["equipment_model"] == model)]
    others = [r for r in at_site if r not in matches]
    keep = ("incident_id", "observed_date", "equipment_model", "warning_code", "recorded_reading",
            "recorded_finding", "resolution_summary", "status")
    result = {
        "ok": True, "site_id": site_id, "filter": {"warning_code": code, "model": model},
        "matching_incidents": [{k: r[k] for k in keep} for r in sorted(matches, key=lambda r: r["observed_date"])],
        "other_codes_at_site": [{"incident_id": r["incident_id"], "warning_code": r["warning_code"],
                                 "observed_date": r["observed_date"]} for r in others],
        "policy_reference": "TG-06",
        "note": "Historical records only; they do not establish current conditions or the cause of a new event.",
    }
    if not matches:
        result["message"] = (f"No matching record for {code or 'any code'} at {site_id} exists in the supplied "
                             "dataset (this does not prove it has never occurred).")
    return result
