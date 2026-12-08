"""Images: Tesseract OCR (with preprocessing + voting), panel analysis, diagram catalogue, LLM image parts.

OCR noise is real on these panels: plain Tesseract reads "A-17" as "A-1/" and "A-71" as "A-/1", which
is exactly the A-17/A-71 confusion EM-03 warns about. So the warning code is read from a crop below the
"WARNING" label with a character whitelist, across several scales/thresholds/page-segmentation modes,
and the majority vote wins. Low agreement or an unknown code is reported as an OCR issue, never guessed.
"""
from __future__ import annotations

import base64
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from . import config

CODE_RE = re.compile(r"^[AHP]-\d{2}$")
MODEL_RE = re.compile(r"\b(NS-2[02]0|GL-100)\b")
MEASURE_RE = re.compile(r"\b(TEMP|TEMPERATURE|HUMIDITY|SUPPLY|COOLING)\s*[:;]\s*(.+)$", re.I)
SITE_RE = re.compile(r"\b([A-Z]{3}-\d{3})\b")


class OCRUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _tess():
    import pytesseract

    cmd = config.tesseract_cmd()
    if not cmd:
        raise OCRUnavailable("Tesseract binary not found (install it or set TESSERACT_CMD).")
    pytesseract.pytesseract.tesseract_cmd = cmd
    return pytesseract


def preprocess(im: Image.Image, scale: int = 3, threshold: int = 128, invert: bool = False,
               pad: int = 0) -> Image.Image:
    g = im.convert("L")
    g = g.resize((g.width * scale, g.height * scale), Image.LANCZOS)
    if invert:
        g = ImageOps.invert(g)
    g = ImageOps.autocontrast(g).filter(ImageFilter.SHARPEN)
    g = g.point(lambda p: 255 if p > threshold else 0)
    return ImageOps.expand(g, pad, 255) if pad else g


def _lines(im: Image.Image, scale: int = 3, invert: bool = False) -> list[str]:
    text = _tess().image_to_string(preprocess(im, scale=scale, invert=invert), config="--psm 6")
    return [ln.strip() for ln in text.splitlines() if ln.strip()]


def ocr_lines(path: Path, invert: bool = False) -> list[str]:
    return _lines(Image.open(path), invert=invert)


# ------------------------------------------------------------------------------- path safety
def validate_image_path(path: str | Path) -> Path:
    """Only PNGs inside images/ are readable: no traversal, no arbitrary files."""
    p = Path(path)
    p = (config.PROJECT / p).resolve() if not p.is_absolute() else p.resolve()
    root = config.IMAGES_DIR.resolve()
    if root not in p.parents:
        raise ValueError(f"Image path outside the permitted images/ folder: {path}")
    if p.suffix.lower() != ".png":
        raise ValueError(f"Only .png artifacts are accepted: {path}")
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    return p


@lru_cache(maxsize=1)
def artifact_catalogue() -> list[dict]:
    if not config.ARTIFACT_CATALOGUE.exists():
        return []
    return json.loads(config.ARTIFACT_CATALOGUE.read_text(encoding="utf-8"))


def artifact_for_path(p: Path) -> dict | None:
    rel = p.relative_to(config.PROJECT).as_posix()
    return next((a for a in artifact_catalogue() if a["file_path"] == rel), None)


# ------------------------------------------------------------------------------- panel analysis
def _read_code(im: Image.Image, warn_box: tuple[int, int, int, int] | None) -> tuple[str | None, dict]:
    if warn_box:
        x, y, w, h = warn_box
        crop = im.crop((max(0, x - 20), y + h, min(im.width, x + 620), min(im.height, y + h + 150)))
    else:  # fallback: middle band of the display
        crop = im.crop((0, int(im.height * 0.38), im.width, int(im.height * 0.58)))
    votes: Counter = Counter()
    for scale in (2, 3, 4):
        for psm in (7, 8):
            for thr in (100, 150):
                t = _tess().image_to_string(
                    preprocess(crop, scale, thr, pad=40),
                    config=f"--psm {psm} -c tessedit_char_whitelist=AHP0123456789-").strip().replace(" ", "")
                if CODE_RE.match(t):
                    votes[t] += 1
    if not votes:
        return None, {}
    code, n = votes.most_common(1)[0]
    return code, dict(votes)


def _amber_indicator(im: Image.Image) -> bool:
    rgb = im.convert("RGB").resize((im.width // 4, im.height // 4))
    amber = sum(1 for r, g, b in rgb.getdata() if r > 200 and 140 < g < 205 and b < 100)
    return amber > 40


def analyze_panel(path_str: str, known_codes: frozenset[str] = frozenset()) -> dict:
    """Deterministic read of a field panel capture, cached on disk by image content hash."""
    import hashlib

    p = validate_image_path(path_str)
    cache_file = config.INDEX_DIR / "ocr_cache.json"
    cache = json.loads(cache_file.read_text(encoding="utf-8")) if cache_file.exists() else {}
    key = hashlib.sha1(p.read_bytes()).hexdigest() + "|" + ",".join(sorted(known_codes))
    if key in cache:
        return cache[key]
    result = _analyze_panel(p, known_codes)
    cache[key] = result
    config.INDEX_DIR.mkdir(exist_ok=True)
    cache_file.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return result


def _analyze_panel(p: Path, known_codes: frozenset[str]) -> dict:
    im = Image.open(p)
    tess = _tess()
    data = tess.image_to_data(preprocess(im), config="--psm 11", output_type=tess.Output.DICT)
    warn_box = None
    for i, word in enumerate(data["text"]):
        if word.strip().upper().startswith("WARN"):
            warn_box = tuple(v // 3 for v in (data["left"][i], data["top"][i], data["width"][i], data["height"][i]))
            break
    code, votes = _read_code(im, warn_box)

    # Several preprocessing variants; values are voted, never "repaired" by guessing characters.
    variants = [_lines(im, scale, inv) for scale in (2, 3) for inv in (False, True)]
    lines = variants[0]
    joined = "\n".join(ln for v in variants for ln in v)
    model = (m.group(1) if (m := MODEL_RE.search(joined)) else None)
    valid, raw, dashed = Counter(), Counter(), 0
    field = None
    for v in variants:
        for ln in v:
            if mm := MEASURE_RE.search(ln):
                field = mm.group(1).upper()
                val = re.sub(r"\s+", " ", mm.group(2).strip())
                raw[val] += 1
                if re.fullmatch(r"\d{1,3} ?(C|%RH)", val) or val.upper() in {"ADVISORY", "UNKNOWN"}:
                    valid[val.replace(" %", " %")] += 1
                elif re.fullmatch(r"[-_=\s]+", val):
                    dashed += 1
    issues = []
    measured_value = None
    if valid and sum(valid.values()) >= dashed:
        measured_value, n = valid.most_common(1)[0]
        if len(valid) > 1:
            issues.append(f"OCR variants disagree on measured value {dict(valid)}; majority used - verify visually.")
    elif dashed:
        measured_value = "blank/dashed (no reading displayed)"
    elif raw:
        issues.append(f"Measured value unreadable by OCR: {list(raw)}")
    header = re.search(r"PANEL-\d{3}", joined)
    site = re.search(r"Reported site:\s*([A-Z]{3}-\d{3})", joined)
    if code is None:
        issues.append("Warning code unreadable by OCR; ask for a clearer photo or the explicit code.")
    elif votes and max(votes.values()) / sum(votes.values()) < 0.7:
        issues.append(f"Low OCR agreement on warning code: {votes}")
    if code and known_codes and code not in known_codes:
        issues.append(f"OCR code {code} is not a code documented in the knowledge base.")
    if not model:
        issues.append("Model label unreadable.")
    art = artifact_for_path(p)
    return {
        "image_id": art["artifact_id"] if art else f"UPLOAD:{p.name}",
        "file_path": p.relative_to(config.PROJECT).as_posix(),
        "category": "field_panel_observation",
        "visible_model": model,
        "visible_warning_code": code,
        "code_ocr_votes": votes,
        "measured_field": field,
        "visible_measured_value": measured_value,
        "advisory_indicator_lit_amber": _amber_indicator(im),
        "reported_site_on_image": site.group(1) if site else None,
        "panel_label": header.group(0) if header else None,
        "ocr_lines": lines,
        "ocr_issues": issues,
        "note": "Visible text at capture time only; not live telemetry and not a diagnosis (EM-08, SOP-08).",
    }


# ------------------------------------------------------------------------------- diagram catalogue
def build_diagram_catalogue(kb_chunks) -> list[dict]:
    """Enrich data/artifact_catalogue.json diagrams with codes, sections, subsystems and OCR labels."""
    entries = []
    for a in artifact_catalogue():
        if a.get("category") != "reference_diagram":
            continue
        model = a.get("equipment_model")
        model_sections = [c for c in kb_chunks if model and model in c.metadata["title"]]
        codes = sorted({m for c in model_sections for m in re.findall(r"\b[AHP]-\d{2}\b", c.metadata["title"])})
        try:
            labels = ocr_lines(config.PROJECT / a["file_path"])
        except Exception as e:  # OCR missing: catalogue still usable from metadata
            labels = [f"(OCR unavailable: {e})"]
        subsystem = {"temperature": "environmental/cooling", "humidity": "environmental/humidity",
                     "supply status": "power supply monitoring"}
        entries.append({
            "artifact_id": a["artifact_id"],
            "file_path": a["file_path"],
            "title": f"{model} panel reference layout",
            "equipment_model": model,
            "related_codes": codes,
            "related_sections": sorted({c.metadata["section_id"] for c in model_sections} | {"TG-07", "EM-08"}),
            "subsystems": sorted({subsystem[t] for t in a.get("tags", []) if t in subsystem}),
            "fields_labelled": ["model label", "warning field", "measured value", "status/advisory indicator"],
            "tags": a.get("tags", []),
            "summary": a.get("description", ""),
            "ocr_labels": labels,
            "caveat": "Reference diagram only; does not depict current site conditions (TG-07).",
        })
    config.INDEX_DIR.mkdir(exist_ok=True)
    config.DIAGRAM_CATALOGUE.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    return entries


def load_diagram_catalogue(kb_chunks) -> list[dict]:
    if config.DIAGRAM_CATALOGUE.exists():
        return json.loads(config.DIAGRAM_CATALOGUE.read_text(encoding="utf-8"))
    return build_diagram_catalogue(kb_chunks)


def search_diagrams(catalogue: list[dict], query: str, model: str | None, codes: list[str]) -> list[dict]:
    q = set(re.findall(r"[a-z0-9-]+", query.lower()))
    scored = []
    for e in catalogue:
        s = 0.0
        if model and e["equipment_model"] == model:
            s += 3
        elif model:
            continue                                   # never hand back another model's diagram
        s += 2 * len(set(codes) & set(e["related_codes"]))
        vocab = set(" ".join(e["tags"] + [e["summary"], e["equipment_model"].lower()] + e["subsystems"]).lower()
                    .replace("/", " ").split())
        s += len(q & vocab) * 0.5
        if s >= 1.5:
            scored.append((s, e))
    scored.sort(key=lambda x: -x[0])
    return [e for _, e in scored[:1]]


def image_part(path: Path) -> dict:
    b64 = base64.b64encode(path.read_bytes()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}


# ------------------------------------------------------------------------------- all-panels index
PANEL_REF_RE = re.compile(r"\b(?:PANEL[-_ ]?(\d{3})|panel_(\d{3})(?:\.png)?|DIAG[-_ ]?(\d{3}))\b", re.I)


def resolve_image_ref(question: str) -> str | None:
    """'what does panel_003 show?' / 'PANEL-003' / 'DIAG-001' -> catalogue file path (only supplied artifacts)."""
    m = PANEL_REF_RE.search(question)
    if not m:
        return None
    prefix, num = ("DIAG", m.group(3)) if m.group(3) else ("PANEL", m.group(1) or m.group(2))
    art = next((a for a in artifact_catalogue() if a["artifact_id"].upper() == f"{prefix}-{num}"), None)
    return art["file_path"] if art else None


def panel_index(known_codes: frozenset[str] = frozenset()) -> list[dict]:
    """OCR-read every supplied field panel (cached by image hash) so questions about 'which panels ...' work."""
    out = []
    for a in artifact_catalogue():
        if a.get("category") == "field_panel_observation" or "panels/" in a.get("file_path", ""):
            try:
                out.append(analyze_panel(a["file_path"], known_codes))
            except Exception as e:  # noqa: BLE001
                out.append({"image_id": a["artifact_id"], "file_path": a["file_path"], "error": str(e)})
    return out


def search_panels(known_codes: frozenset[str], model: str | None = None, code: str | None = None,
                  site_id: str | None = None) -> dict:
    keep = ("image_id", "file_path", "visible_model", "visible_warning_code", "measured_field",
            "visible_measured_value", "advisory_indicator_lit_amber", "reported_site_on_image", "ocr_issues")
    rows = []
    for p in panel_index(known_codes):
        if "error" in p:
            continue
        if model and p.get("visible_model") != model:
            continue
        if code and p.get("visible_warning_code") != code:
            continue
        if site_id and p.get("reported_site_on_image") != site_id:
            continue
        rows.append({k: p.get(k) for k in keep})
    return {"ok": True, "filter": {"model": model, "code": code, "site_id": site_id}, "panels": rows,
            "note": "Visible text on supplied captures only; not live telemetry."}
