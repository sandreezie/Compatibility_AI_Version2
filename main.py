from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, JSONResponse
from openai import OpenAI
import json
import base64
import os
import io
from typing import Optional, Dict, Any, List, Tuple
import difflib
from difflib import SequenceMatcher
import logging
from logging.handlers import RotatingFileHandler
import uuid
import traceback
from datetime import datetime
from PIL import Image

# ---------- Konfiguration / Logging ----------
LOG_DIR = os.environ.get("COMPAT_LOG_DIR", "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "compatibility.log")
ERROR_DUMP_FILE = os.path.join(LOG_DIR, "error_responses.jsonl")

LOG_LEVEL = os.environ.get("COMPAT_LOG_LEVEL", "DEBUG").upper()

logger = logging.getLogger("compatibility")
logger.setLevel(LOG_LEVEL)

if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setLevel(LOG_LEVEL)
    ch_formatter = logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(message)s")
    ch.setFormatter(ch_formatter)
    logger.addHandler(ch)

    fh = RotatingFileHandler(LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
    fh.setLevel(LOG_LEVEL)
    fh.setFormatter(ch_formatter)
    logger.addHandler(fh)


class RequestIdFilter(logging.Filter):
    def filter(self, record):
        if not hasattr(record, "request_id"):
            record.request_id = "-"
        return True


logger.addFilter(RequestIdFilter())


def log_info(msg: str, request_id: str = "-"):
    logger.info(msg, extra={"request_id": request_id})


def log_debug(msg: str, request_id: str = "-"):
    logger.debug(msg, extra={"request_id": request_id})


def log_error(msg: str, request_id: str = "-"):
    logger.error(msg, extra={"request_id": request_id})


def dump_error_record(record: dict):
    try:
        with open(ERROR_DUMP_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception as e:
        logger.error(
            "Fehler beim Schreiben des Error-Dumps: %s",
            str(e),
            extra={"request_id": record.get("request_id", "-")},
        )


# ---------- API Key ----------
api_key = os.environ.get("NEW_OPENAI_KEY")
if not api_key:
    raise ValueError("COMPATIBILITY_AI_KEY Umgebungsvariable nicht gesetzt!")

client = OpenAI(api_key=api_key)

app = FastAPI()

# ---------- Kompatibilitätsdaten ----------
COMPATIBLE_DEVICES = {
    "stromleser": {
        "Apator": ["APOX+", "Lepus", "Norax 3D", "Picus"],
        "Baylan": ["BM"],
        "DZG": ["DVS7420", "DVS7612", "DWS7410", "DWS7412", "DWS7420", "DWS7612"],
        "EasyMeter": ["M60", "Q1A", "Q3A", "Q3B", "Q3C"],
        "eBZ": ["DD3", "MD3"],
        "Elster": ["AS2020", "AS3500"],
        "EMH": ["eBZD", "ED300L", "eHZ", "mMe4.0"],
        "Iskra": ["MT 174", "MT 175", "MT 631", "MT 681"],
        "Itron": ["3.HZ", "eHZ", "HZ1"],
        "Landis + Gyr": ["E220", "E230", "E320", "E350"],
    },
    "gasleser": {
        "Apator": ["G1,6", "G2,5", "G4", "UG", "G10", "G16", "G25"],
        "BK-Gaszähler": ["BK-G1,6", "BK-G2,5", "BK-G4", "BK-G6", "BK-G10", "BK-G16"],
        "Elster": ["BK - G1.6", "BK - G2.5", "BK-G4", "BK-G6"],
        "Pietro Fiorentini": ["G4", "G6", "G10"],
        "EnBW": ["HL G4"],
        "Metrix": ["G4"],
        "SamGas": ["G4", "G6"],
        "Pipersberg": ["BK - G6", "BK-G2,5 bis BK-G100", "Apator UG-2,5 - G6", "UG-2,5 - G4 TK"],
    },
    "waermeleser" : {
    "brummerhoop": ["F90U3", "F90S3", "F90SOLAR", "F90M3-IST", "F90M3-A"],
    "Engelmann": ["SensoStar E", "SensoStar U"],
    "Wassergeräte": ["VoluMess VI"],
    "Elster": ["F90U3", "F90-S3"],
    "WDV Molliné": ["Ultramess C3"],
    "Allmess": ["Integral-V"],
    },
    "wasserleser": {}
}


# ---------- Bildfunktionen ----------
def open_image_from_bytes(content: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(content))
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def crop_center(image: Image.Image, crop_ratio: float = 0.72) -> Image.Image:
    width, height = image.size
    new_w = int(width * crop_ratio)
    new_h = int(height * crop_ratio)

    left = max(0, (width - new_w) // 2)
    top = max(0, (height - new_h) // 2)
    right = min(width, left + new_w)
    bottom = min(height, top + new_h)

    return image.crop((left, top, right, bottom))


def crop_water_dial_region(image: Image.Image) -> Image.Image:
    """
    Typischer Crop für Wasserzähler:
    Fokus auf den unteren/rechten Bereich, wo das kleine Drehrad oft sitzt.
    """
    width, height = image.size

    left = int(width * 0.32)
    top = int(height * 0.28)
    right = int(width * 0.95)
    bottom = int(height * 0.95)

    return image.crop((left, top, right, bottom))


def prepare_wasserleser_image(content: bytes) -> bytes:
    """
    Kombiniert Center-Crop + Fokus-Crop.
    """
    img = open_image_from_bytes(content)
    img = crop_center(img, crop_ratio=0.72)
    img = crop_water_dial_region(img)

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()


def image_bytes_to_data_url(image_bytes: bytes, mime_type: str = "image/jpeg") -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


# ---------- Hilfsfunktionen ----------
def compact_compatible_list(product_type: str, max_chars: int = 300) -> str:
    groups = COMPATIBLE_DEVICES.get(product_type, {}) or {}
    parts = []
    for mfr, models in groups.items():
        if models:
            parts.append(f"{mfr}:{','.join(models)}")
    compact = "; ".join(parts)
    if not compact:
        return "KEINE_DATEN"
    if len(compact) > max_chars:
        return compact[: max_chars - 3] + "..."
    return compact


def string_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def fuzzy_match_manufacturer(input_mfr: str, product_type: str, cutoff: float = 0.6) -> Optional[str]:
    if not input_mfr:
        return None
    keys = list((COMPATIBLE_DEVICES.get(product_type) or {}).keys())
    if not keys:
        return None
    lower_keys = [k.lower() for k in keys]
    matches = difflib.get_close_matches(input_mfr.lower(), lower_keys, n=1, cutoff=cutoff)
    if matches:
        idx = lower_keys.index(matches[0])
        return keys[idx]
    for k in keys:
        if input_mfr.lower() in k.lower() or k.lower() in input_mfr.lower():
            return k
    return None


def fuzzy_match_model(input_model: str, manufacturer_key: Optional[str], product_type: str, model_cutoff: float = 0.7) -> Optional[str]:
    if not input_model:
        return None

    product_map = COMPATIBLE_DEVICES.get(product_type, {}) or {}
    candidates = []

    if manufacturer_key and manufacturer_key in product_map:
        candidates = product_map[manufacturer_key]
    else:
        for models in product_map.values():
            candidates.extend(models)

    input_norm = input_model.strip().lower()
    best_match = None
    best_score = 0.0

    for cand in candidates:
        cand_norm = cand.strip().lower()
        if input_norm == cand_norm or input_norm in cand_norm or cand_norm in input_norm:
            return cand
        score = string_similarity(input_norm, cand_norm)
        if score > best_score:
            best_score = score
            best_match = cand

    if best_score >= model_cutoff:
        return best_match
    return None


def match_device_backend(manufacturer: Optional[str], model: Optional[str], product_type: str) -> Dict[str, Any]:
    if not manufacturer and not model:
        return {"match_type": "none"}

    product_map = COMPATIBLE_DEVICES.get(product_type, {}) or {}
    manu = (manufacturer or "").strip()
    mdl = (model or "").strip()

    for mfr_key, models in product_map.items():
        if mfr_key.strip().lower() == manu.lower() and mdl:
            for cand in models:
                if cand.strip().lower() == mdl.lower() or mdl.lower() in cand.strip().lower() or cand.strip().lower() in mdl.lower():
                    return {"manufacturer": mfr_key, "model": cand, "match_type": "exact", "score": 1.0}

    fuzzy_mfr = fuzzy_match_manufacturer(manu, product_type) if manu else None
    fuzzy_model = fuzzy_match_model(mdl, fuzzy_mfr, product_type) if mdl else None

    if fuzzy_mfr and fuzzy_model:
        return {"manufacturer": fuzzy_mfr, "model": fuzzy_model, "match_type": "fuzzy", "score": 0.8}

    if mdl:
        cross_model = fuzzy_match_model(mdl, None, product_type)
        if cross_model:
            for mfr_key, models in product_map.items():
                if cross_model in models:
                    return {"manufacturer": mfr_key, "model": cross_model, "match_type": "fuzzy", "score": 0.75}

    return {"match_type": "none"}


def find_non_serializable(obj: Any, path: str = "") -> List[Tuple[str, str]]:
    problems: List[Tuple[str, str]] = []

    basic_types = (str, int, float, bool, type(None))
    if isinstance(obj, basic_types):
        return problems

    if isinstance(obj, dict):
        for k, v in obj.items():
            problems.extend(find_non_serializable(v, f"{path}.{k}" if path else str(k)))
        return problems

    if isinstance(obj, (list, tuple)):
        for idx, v in enumerate(obj):
            problems.extend(find_non_serializable(v, f"{path}[{idx}]"))
        return problems

    if isinstance(obj, set):
        problems.append((path or "root", "set"))
        for idx, v in enumerate(list(obj)):
            problems.extend(find_non_serializable(v, f"{path}{{set_item_{idx}}}"))
        return problems

    if isinstance(obj, (bytes, bytearray)):
        problems.append((path or "root", type(obj).__name__))
        return problems

    problems.append((path or "root", type(obj).__name__))
    return problems


def safe_serialize_response(resp: Any) -> Dict[str, Any]:
    if resp is None:
        return {}

    data = {}
    try:
        for attr in ("status", "model", "id", "type"):
            if hasattr(resp, attr):
                try:
                    data[attr] = getattr(resp, attr)
                except Exception:
                    data[attr] = "<unserializable>"

        try:
            out = getattr(resp, "output", None)
            if out:
                data["output_preview"] = str(out)[:4000]
        except Exception:
            pass

        try:
            ot = getattr(resp, "output_text", None)
            if ot:
                data["output_text_preview"] = ot[:4000]
        except Exception:
            pass
    except Exception:
        data["error"] = "Fehler bei safe_serialize_response"

    return data


def extract_json_from_response(response: Any) -> Dict[str, Any]:
    """
    Robuster Fallback-Parser für Responses API.
    """
    # 1) output_text
    try:
        raw_text = getattr(response, "output_text", None)
        if raw_text and isinstance(raw_text, str):
            cleaned = raw_text.strip().replace("```json", "").replace("```", "").strip()
            return json.loads(cleaned)
    except Exception:
        pass

    # 2) output blocks
    try:
        output = getattr(response, "output", None)
        if output and isinstance(output, list):
            for item in output:
                if hasattr(item, "content"):
                    content = getattr(item, "content", None)
                    if isinstance(content, list):
                        for block in content:
                            text = getattr(block, "text", None)
                            if text:
                                cleaned = text.strip().replace("```json", "").replace("```", "").strip()
                                return json.loads(cleaned)
    except Exception:
        pass

    raise ValueError("Keine parsebare JSON-Antwort gefunden")


# ---------- Prompt / Few-Shot ----------
def build_base_instruction(product_type: str, compact_list: str) -> str:
    if product_type == "wasserleser":
        return """Du analysierst einen Wasserzähler.

                        AUFGABE:
                        Prüfe ausschließlich das kleine Drehrad (runde Anzeige).

                        SCHRITT 1:
                        Beschreibe das Drehrad:
                        - Welche Farben sind sichtbar?
                        - Gibt es ein silbernes, metallisches oder reflektierendes Element?

                        SCHRITT 2:
                        Treffe eine Entscheidung basierend auf folgender REGEL:

                        - Wenn ein metallisches / silbernes / reflektierendes Segment sichtbar ist → compatible = true
                        - Wenn eindeutig KEIN Metall sichtbar ist → compatible = false
                        - Wenn du dir NICHT sicher bist → compatible = null

                        WICHTIG:
                        - Rate NICHT
                        - Wenn unsicher, entscheide NICHT

                        SCHRITT 3:
                        Falls unsicher:
                        - bitte den Nutzer zu bestätigen, ob eine Metallscheibe vorhanden ist
                        - oder empfehle, den Support zu kontaktieren

                        SCHRITT 4:
                        Falls compatible = false:
                        - weise darauf hin, dass der Zähler möglicherweise dennoch kompatibel ist,
                        aber noch nicht in der Liste enthalten sein könnte

                        Antwort ausschließlich im JSON Format:

                        {
                        "manufacturer": "",
                        "model": "",
                        "compatible": true | false | null,
                        "reason": "kurz begründen",
                        "mounting_tip": "Klebepad",
                        "confidence": "high | medium | low",
                        "user_action": "none | ask_user | contact_support",
                        "note": "optional Hinweis bei nicht kompatibel"
                        }
                        """

    if product_type == "gasleser":
        return f"""
Du bist technischer Assistent für Zähler-Kompatibilität.
Analysiere das Bild und antworte AUSSCHLIESSLICH im JSON-Format.

Felder:
{{
  "manufacturer": "...",
  "model": "...",
  "compatible": true,
  "reason": "max 12 Wörter",
  "mounting_tip": "Adapter|Klebepad|Keiner",
  "confidence": "high|medium|low",
  "user_action": "none|contact_support"
}}

Gaszähler: achte auf Größe, Typ und Modell.
Referenz-Liste: {compact_list}
""".strip()

    return f"""
Du bist technischer Assistent für Zähler-Kompatibilität.
Analysiere das Bild und antworte AUSSCHLIESSLICH im JSON-Format.

Felder:
{{
  "manufacturer": "...",
  "model": "...",
  "compatible": true,
  "reason": "max 12 Wörter",
  "mounting_tip": "Adapter|Klebepad|Keiner",
  "confidence": "high|medium|low",
  "user_action": "none|contact_support"
}}

Stromzähler: erkenne Hersteller und Modell möglichst genau.
Referenz-Liste: {compact_list}
""".strip()


def build_few_shot_messages(product_type: str) -> List[Dict[str, Any]]:
    """
    HIER deine Few-Shot-Bilder einfügen.
    Für Wasserleser am besten reale Bilder verwenden.
    """
    if product_type != "wasserleser":
        return []

    # ---------------------------------------------
    # PLATZHALTER:
    # Ersetze example_data_url_* durch echte base64 data URLs oder HTTPS-URLs.
    # Beispiel:
    # example_data_url_1 = "data:image/jpeg;base64,...."
    # ---------------------------------------------
    example_data_url_1 = "PASTE_COMPATIBLE_REAL_IMAGE_1_HERE"
    example_data_url_2 = "PASTE_COMPATIBLE_REAL_IMAGE_2_HERE"
    example_data_url_3 = "PASTE_NOT_COMPATIBLE_REAL_IMAGE_1_HERE"

    few_shots: List[Dict[str, Any]] = []

    # Kompatibel Beispiel 1
    if example_data_url_1 != "PASTE_COMPATIBLE_REAL_IMAGE_1_HERE":
        few_shots.append({
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Beispiel 1: Prüfe diesen Wasserzähler."},
                {"type": "input_image", "image_url": example_data_url_1},
            ],
        })
        few_shots.append({
            "role": "assistant",
            "content": [
                {
                    "type": "output_text",
                    "text": json.dumps({
                        "manufacturer": "",
                        "model": "",
                        "compatible": True,
                        "reason": "Metallisches Segment im Drehrad sichtbar",
                        "mounting_tip": "Klebepad",
                        "confidence": "high",
                        "user_action": "none"
                    }, ensure_ascii=False)
                }
            ],
        })

    # Kompatibel Beispiel 2
    if example_data_url_2 != "PASTE_COMPATIBLE_REAL_IMAGE_2_HERE":
        few_shots.append({
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Beispiel 2: Prüfe diesen Wasserzähler."},
                {"type": "input_image", "image_url": example_data_url_2},
            ],
        })
        few_shots.append({
            "role": "assistant",
            "content": [
                {
                    "type": "output_text",
                    "text": json.dumps({
                        "manufacturer": "",
                        "model": "",
                        "compatible": True,
                        "reason": "Reflektierende Metallscheibe sichtbar",
                        "mounting_tip": "Adapter",
                        "confidence": "high",
                        "user_action": "none"
                    }, ensure_ascii=False)
                }
            ],
        })

    # Nicht kompatibel Beispiel
    if example_data_url_3 != "PASTE_NOT_COMPATIBLE_REAL_IMAGE_1_HERE":
        few_shots.append({
            "role": "user",
            "content": [
                {"type": "input_text", "text": "Beispiel 3: Prüfe diesen Wasserzähler."},
                {"type": "input_image", "image_url": example_data_url_3},
            ],
        })
        few_shots.append({
            "role": "assistant",
            "content": [
                {
                    "type": "output_text",
                    "text": json.dumps({
                        "manufacturer": "",
                        "model": "",
                        "compatible": False,
                        "reason": "Kein metallisches Segment sichtbar",
                        "mounting_tip": "Keiner",
                        "confidence": "high",
                        "user_action": "none"
                    }, ensure_ascii=False)
                }
            ],
        })

    return few_shots


def build_llm_input(product_type: str, prompt: str, image_data_url: str) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []

    # System-ähnliche Anweisung als erstes User-Element
    messages.append({
        "role": "user",
        "content": [
            {"type": "input_text", "text": prompt}
        ],
    })

    # Few-shot Beispiele
    messages.extend(build_few_shot_messages(product_type))

    # Eigentliche Anfrage
    messages.append({
        "role": "user",
        "content": [
            {"type": "input_text", "text": "Prüfe jetzt dieses neue Bild."},
            {"type": "input_image", "image_url": image_data_url},
        ],
    })

    return messages


# ---------- Endpoints ----------
@app.get("/")
async def read_index():
    return FileResponse("index.html")


@app.post("/check")
async def check_compatibility(
    product_type: str = Form(...),
    image: Optional[UploadFile] = File(None),
    manufacturer: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
):
    request_id = str(uuid.uuid4())
    log_debug(
        f"Start request product_type={product_type}, image_provided={bool(image)}, manu_provided={bool(manufacturer)}, model_provided={bool(model)}",
        request_id=request_id,
    )

    # ---------- Manueller Check ----------
    if manufacturer or model:
        manu_in = (manufacturer or "").strip()
        model_in = (model or "").strip()
        backend_match = match_device_backend(manu_in, model_in, product_type)

        if backend_match.get("match_type") != "none":
            log_info(f"Manual match succeeded: {backend_match}", request_id=request_id)
            return {
                "compatible": True,
                "reason": f"{backend_match['manufacturer']} {backend_match['model']} ist kompatibel",
                "mounting_tip": "Klebepad",
                "confidence": backend_match.get("match_type"),
                "user_action": "none",
                "request_id": request_id,
            }

        log_info(f"Manual match failed for input: '{manu_in}' '{model_in}'", request_id=request_id)
        return {
            "compatible": False,
            "reason": f"{manu_in} {model_in} nicht in Liste",
            "mounting_tip": "Keiner",
            "confidence": "unknown",
            "user_action": "contact_support",
            "request_id": request_id,
        }

    # ---------- Bild fehlt ----------
    if not image:
        return JSONResponse(
            {
                "compatible": False,
                "reason": "Kein Bild angegeben",
                "mounting_tip": "Keiner",
                "confidence": "low",
                "user_action": "contact_support",
                "request_id": request_id,
            },
            status_code=400,
        )

    # ---------- Bild lesen ----------
    try:
        original_content = await image.read()
    except Exception as e:
        log_error(f"Fehler beim Lesen der Bilddatei: {e}", request_id=request_id)
        return JSONResponse(
            {
                "compatible": False,
                "reason": "Fehler beim Lesen des Bildes",
                "mounting_tip": "Keiner",
                "confidence": "low",
                "user_action": "contact_support",
                "request_id": request_id,
            },
            status_code=400,
        )

    if not original_content:
        return JSONResponse(
            {
                "compatible": False,
                "reason": "Leere Bilddatei",
                "mounting_tip": "Keiner",
                "confidence": "low",
                "user_action": "contact_support",
                "request_id": request_id,
            },
            status_code=400,
        )

    try:
        processed_content = original_content
        if product_type == "wasserleser":
            processed_content = prepare_wasserleser_image(original_content)
            log_debug(
                f"Wasserleser-Cropping angewendet: original={len(original_content)} bytes, cropped={len(processed_content)} bytes",
                request_id=request_id,
            )
    except Exception as e:
        log_error(f"Cropping fehlgeschlagen: {e}", request_id=request_id)
        processed_content = original_content

    image_data_url = image_bytes_to_data_url(processed_content)
    compact_list = compact_compatible_list(product_type, max_chars=300)
    prompt = build_base_instruction(product_type, compact_list)

    payload = {
        "model": "gpt-4o-mini",
        "input": build_llm_input(product_type, prompt, image_data_url),
        "temperature": 0.0,
        "max_output_tokens": 220,
    }

    try:
        json.dumps(payload)
    except TypeError as te:
        problems = find_non_serializable(payload)
        debug_record = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "request_id": request_id,
            "product_type": product_type,
            "serialization_error": str(te),
            "non_serializable_paths": problems,
            "prompt_preview": prompt[:1200],
        }
        dump_error_record(debug_record)
        log_error(f"Pre-serialize JSON error: {te} paths={problems}", request_id=request_id)
        return JSONResponse(
            {
                "compatible": False,
                "reason": "Interner Serialisierungsfehler",
                "mounting_tip": "Keiner",
                "confidence": "low",
                "user_action": "contact_support",
                "request_id": request_id,
            },
            status_code=500,
        )

    # ---------- LLM Call ----------
    try:
        response = client.responses.create(**payload)
        ai_result = extract_json_from_response(response)

        manufacturer_ai = str(ai_result.get("manufacturer", "") or "").strip()
        model_ai = str(ai_result.get("model", "") or "").strip()
        compatible_raw = ai_result.get("compatible", None)
        reason_ai = str(ai_result.get("reason", "") or "")[:200]
        mounting_tip_ai = str(ai_result.get("mounting_tip", "Keiner") or "Keiner")
        confidence_ai = str(ai_result.get("confidence", "low") or "low")
        user_action_ai = str(ai_result.get("user_action", "none") or "none")

        log_debug(
            f"LLM result manufacturer='{manufacturer_ai}' model='{model_ai}' compatible={compatible_raw} confidence={confidence_ai} action={user_action_ai}",
            request_id=request_id,
        )

        # ---------- Speziallogik Wasserleser ----------
        if product_type == "wasserleser":
            if compatible_raw is True:
                return {
                    "compatible": True,
                    "reason": reason_ai or "Metallscheibe erkannt",
                    "mounting_tip": mounting_tip_ai if mounting_tip_ai in ("Adapter", "Klebepad") else "Klebepad",
                    "confidence": confidence_ai,
                    "user_action": "none",
                    "request_id": request_id,
                }

            if compatible_raw is False:
                return {
                    "compatible": False,
                    "reason": reason_ai or "Keine Metallscheibe sichtbar",
                    "mounting_tip": "Keiner",
                    "confidence": confidence_ai,
                    "user_action": "none",
                    "request_id": request_id,
                }

            # compatible == null / None / unsicher
            return {
                "compatible": None,
                "reason": reason_ai or "Metallscheibe nicht sicher erkennbar",
                "mounting_tip": "Keiner",
                "confidence": confidence_ai,
                "user_action": "ask_user",
                "message": "Bitte prüfe, ob auf dem kleinen Drehrad eine Metallscheibe sichtbar ist. Falls unklar, kontaktiere den Support.",
                "request_id": request_id,
            }

        # ---------- Gas / Strom mit Backend-Matching ----------
        backend_match = match_device_backend(manufacturer_ai, model_ai, product_type)

        if backend_match.get("match_type") != "none":
            return {
                "compatible": True,
                "reason": f"{backend_match['manufacturer']} {backend_match['model']} in lokaler Liste",
                "mounting_tip": mounting_tip_ai,
                "confidence": backend_match.get("match_type"),
                "user_action": "none",
                "request_id": request_id,
            }

        if compatible_raw is True:
            serialized = safe_serialize_response(response)
            debug_record = {
                "timestamp": datetime.utcnow().isoformat() + "Z",
                "request_id": request_id,
                "product_type": product_type,
                "prompt_preview": prompt[:1200],
                "ai_result": ai_result,
                "response_preview": serialized,
                "note": "LLM claimed compatible but backend has no match",
            }
            dump_error_record(debug_record)

            return {
                "compatible": False,
                "reason": "Modell nicht in lokaler Liste gefunden",
                "mounting_tip": "Keiner",
                "confidence": confidence_ai,
                "user_action": "contact_support",
                "request_id": request_id,
            }

        return {
            "compatible": False,
            "reason": reason_ai or f"{manufacturer_ai} {model_ai} nicht in Liste",
            "mounting_tip": "Keiner",
            "confidence": confidence_ai,
            "user_action": user_action_ai if user_action_ai in ("none", "contact_support") else "contact_support",
            "request_id": request_id,
        }

    except Exception as e:
        tb = traceback.format_exc()
        serialized = {}
        try:
            serialized = safe_serialize_response(locals().get("response", None))
        except Exception:
            serialized = {"error": "failed to serialize response"}

        error_record = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "request_id": request_id,
            "product_type": product_type,
            "exception": str(e),
            "traceback": tb,
            "response_preview": serialized,
        }
        dump_error_record(error_record)
        log_error(f"Unhandled exception during LLM call: {e}", request_id=request_id)

        return JSONResponse(
            {
                "compatible": False,
                "reason": f"API Fehler (siehe Logs), request_id={request_id}",
                "mounting_tip": "Keiner",
                "confidence": "low",
                "user_action": "contact_support",
                "request_id": request_id,
            },
            status_code=500,
        )