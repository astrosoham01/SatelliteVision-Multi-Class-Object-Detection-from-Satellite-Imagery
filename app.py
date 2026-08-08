"""
DefenseVisionAI — FastAPI Backend
==================================
Loads both DIOR (20-class remote sensing) and Military (7-class
ground vehicle) YOLO models. Serves a detection API and proxies
the Space Devs Launch Library 2 API for rocket launch schedules.
"""

import time
import base64
from pathlib import Path

import cv2
import numpy as np
import httpx
from fastapi import FastAPI, File, Query, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from draw_utils import draw_premium_boxes, get_threat_level, get_color

# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="DefenseVisionAI",
    description="Defense Intelligence Dashboard — Computer Vision + Launch Monitoring",
    version="1.0.0",
)

# ============================================================
# MODEL LOADING
# ============================================================

ROOT = Path(__file__).parent
DIOR_MODEL_PATH = ROOT / "best (1).pt"
MILITARY_MODEL_PATH = ROOT / "Military Intel" / "best.pt"

# Lazy-load so import doesn't fail in environments without torch
_dior_model = None
_military_model = None


def _load_models():
    global _dior_model, _military_model
    if _dior_model is None or _military_model is None:
        from ultralytics import YOLO
        print("⏳  Loading DIOR model …")
        _dior_model = YOLO(str(DIOR_MODEL_PATH))
        print("✅  DIOR model loaded")
        print("⏳  Loading Military model …")
        _military_model = YOLO(str(MILITARY_MODEL_PATH))
        print("✅  Military model loaded")


@app.on_event("startup")
async def startup():
    _load_models()


# ============================================================
# LAUNCH CACHE  (TTL = 5 min, respects 15 req/hr free tier)
# ============================================================

_launch_cache: dict = {"data": None, "ts": 0}
_CACHE_TTL = 300  # seconds


# ============================================================
# API ROUTES
# ============================================================

@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    model: str = Query("both"),
    confidence: float = Query(0.25, ge=0.05, le=0.95),
):
    """Run object detection on an uploaded image."""
    _load_models()

    contents = await file.read()
    arr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        return JSONResponse(status_code=400,
                            content={"error": "Could not decode image."})

    detections: list[dict] = []
    model_label = ""

    # ── DIOR ─────────────────────────────────────────────────
    if model in ("dior", "both"):
        results = _dior_model.predict(image, imgsz=800,
                                       conf=confidence, verbose=False)
        model_label = "DIOR"
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                detections.append({
                    "class_name": _dior_model.names[cls_id],
                    "confidence": round(float(box.conf[0]), 4),
                    "bbox": [round(v, 1) for v in box.xyxy[0].tolist()],
                    "model": "DIOR",
                    "threat_level": get_threat_level(_dior_model.names[cls_id]),
                })

    # ── Military ─────────────────────────────────────────────
    if model in ("military", "both"):
        results = _military_model.predict(image, imgsz=640,
                                           conf=confidence, verbose=False)
        model_label = "Military" if model == "military" else "DIOR + Military"
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                detections.append({
                    "class_name": _military_model.names[cls_id],
                    "confidence": round(float(box.conf[0]), 4),
                    "bbox": [round(v, 1) for v in box.xyxy[0].tolist()],
                    "model": "Military",
                    "threat_level": get_threat_level(
                        _military_model.names[cls_id]),
                })

    # ── Draw premium boxes ───────────────────────────────────
    annotated = draw_premium_boxes(image, detections, model_label)

    _, buf = cv2.imencode('.jpg', annotated,
                          [cv2.IMWRITE_JPEG_QUALITY, 92])
    img_b64 = base64.b64encode(buf).decode()

    # ── Summary counts ───────────────────────────────────────
    summary: dict[str, int] = {}
    for d in detections:
        summary[d["class_name"]] = summary.get(d["class_name"], 0) + 1

    return {
        "image": img_b64,
        "detections": detections,
        "summary": summary,
        "total": len(detections),
        "model_used": model_label,
        "image_size": {"width": image.shape[1], "height": image.shape[0]},
    }


@app.get("/api/launches")
async def get_launches():
    """Return upcoming rocket launches (cached 5 min)."""
    now = time.time()
    if _launch_cache["data"] and (now - _launch_cache["ts"]) < _CACHE_TTL:
        return _launch_cache["data"]

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://ll.thespacedevs.com/2.3.0/launches/upcoming/",
                params={"limit": 20, "mode": "normal"},
            )
            resp.raise_for_status()
            raw = resp.json()
    except Exception as exc:
        if _launch_cache["data"]:
            return _launch_cache["data"]
        return {"launches": [], "count": 0, "error": str(exc)}

    launches = []
    for item in raw.get("results", []):
        provider = item.get("launch_service_provider") or {}
        countries = provider.get("country") or [{}]
        mission = item.get("mission") or {}
        pad = item.get("pad") or {}
        pad_loc = pad.get("location") or {}
        image = item.get("image") or {}
        rocket_cfg = (item.get("rocket") or {}).get("configuration") or {}

        launches.append({
            "id":                 item.get("id"),
            "name":               item.get("name", "Unknown Mission"),
            "status":             (item.get("status") or {}).get("name", "Unknown"),
            "status_abbrev":      (item.get("status") or {}).get("abbrev", "?"),
            "net":                item.get("net"),
            "window_start":       item.get("window_start"),
            "window_end":         item.get("window_end"),
            "image":              image.get("thumbnail_url") or image.get("image_url"),
            "provider":           provider.get("name", "Unknown"),
            "provider_country":   countries[0].get("alpha_2_code", "") if countries else "",
            "rocket":             rocket_cfg.get("name", "Unknown Rocket"),
            "mission_name":       mission.get("name"),
            "mission_description": mission.get("description"),
            "mission_type":       mission.get("type"),
            "pad_name":           pad.get("name"),
            "pad_location":       pad_loc.get("name"),
        })

    result = {"launches": launches, "count": raw.get("count", 0)}
    _launch_cache["data"] = result
    _launch_cache["ts"] = now
    return result


# ============================================================
# SERVE FRONTEND
# ============================================================

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = ROOT / "static" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


app.mount("/static", StaticFiles(directory=str(ROOT / "static")), name="static")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
