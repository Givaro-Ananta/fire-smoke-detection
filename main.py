"""
Fire & Smoke Detection API — FastAPI Backend
Serves YOLOv8 model inference for real-time fire and smoke detection,
supporting live camera streams, uploaded images, video frames, and model metrics.
"""

import base64
import csv
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ultralytics import YOLO

# ========================
# MODEL RESOLUTION
# ========================
BASE_DIR = Path(__file__).resolve().parent


def resolve_model_path() -> Tuple[str, bool]:
    """
    Resolve trained YOLOv8 weights across root, backend, and Docker layouts.
    Returns (path, is_fallback).
    """
    env_path = os.environ.get("MODEL_PATH")
    if env_path and os.path.exists(env_path):
        return env_path, False

    candidates = [
        BASE_DIR / "model" / "best.pt",
        BASE_DIR / "runs" / "detect" / "fire_smoke_detector" / "weights" / "best.pt",
        BASE_DIR.parent / "model" / "best.pt",
        BASE_DIR.parent / "runs" / "detect" / "fire_smoke_detector" / "weights" / "best.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate), False

    return env_path or "yolov8n.pt", True


def find_results_csv() -> Optional[Path]:
    """Locate YOLOv8 training results.csv if present in workspace."""
    candidates = [
        BASE_DIR / "runs" / "detect" / "fire_smoke_detector" / "results.csv",
        BASE_DIR.parent / "runs" / "detect" / "fire_smoke_detector" / "results.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


# Runtime state
MODEL_PATH: str = ""
IS_FALLBACK_MODEL: bool = False
model: Optional[YOLO] = None

# BGR colors for OpenCV drawing
CLASS_COLORS = {
    "fire": (46, 77, 255),     # Vibrant orange-red
    "smoke": (248, 189, 56),   # Crisp sky-slate for visibility
}
DEFAULT_COLOR = (129, 185, 16)

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/bmp",
    "image/webp",
}

# Verified baseline training summary from runs/detect/fire_smoke_detector (74 epochs)
EMBEDDED_METRICS_SUMMARY: Dict[str, Any] = {
    "source": "embedded_summary",
    "architecture": "YOLOv8n (Nano)",
    "input_size": 640,
    "classes": ["fire", "smoke"],
    "dataset": {
        "train_images": 1596,
        "val_images": 400,
        "total_images": 1996,
        "train_instances": {"fire": 3338, "smoke": 2090},
        "val_instances": {"fire": 859, "smoke": 533},
        "preprocessing": "CLAHE (LAB L-channel) + 640x640 Letterbox",
    },
    "training": {
        "epochs_completed": 74,
        "epochs_target": 100,
        "early_stopping_patience": 10,
        "batch_size": 16,
        "duration_minutes": 46.8,
        "best_epoch": 66,
    },
    "metrics": {
        "map50": 0.6433,
        "map50_95": 0.3538,
        "precision": 0.6909,
        "precision_peak": 0.7228,
        "recall": 0.5849,
        "recall_peak": 0.5852,
    },
    "confusion_matrix_normalized": {
        "labels": ["fire", "smoke", "background"],
        "matrix": [
            [0.61, 0.00, 0.68],
            [0.00, 0.62, 0.32],
            [0.39, 0.38, 0.00],
        ],
    },
    "history": [
        {"epoch": 1, "precision": 0.2826, "recall": 0.3892, "map50": 0.2284, "map50_95": 0.0969},
        {"epoch": 6, "precision": 0.5782, "recall": 0.4732, "map50": 0.4959, "map50_95": 0.2206},
        {"epoch": 11, "precision": 0.5657, "recall": 0.4994, "map50": 0.5237, "map50_95": 0.2487},
        {"epoch": 17, "precision": 0.5791, "recall": 0.5138, "map50": 0.5385, "map50_95": 0.2649},
        {"epoch": 20, "precision": 0.6342, "recall": 0.5345, "map50": 0.5757, "map50_95": 0.2947},
        {"epoch": 29, "precision": 0.6324, "recall": 0.5545, "map50": 0.5906, "map50_95": 0.2979},
        {"epoch": 35, "precision": 0.6252, "recall": 0.5650, "map50": 0.6045, "map50_95": 0.3108},
        {"epoch": 41, "precision": 0.6448, "recall": 0.5549, "map50": 0.6067, "map50_95": 0.3205},
        {"epoch": 45, "precision": 0.6557, "recall": 0.5653, "map50": 0.6209, "map50_95": 0.3294},
        {"epoch": 50, "precision": 0.6876, "recall": 0.5497, "map50": 0.6309, "map50_95": 0.3326},
        {"epoch": 57, "precision": 0.6908, "recall": 0.5829, "map50": 0.6386, "map50_95": 0.3387},
        {"epoch": 63, "precision": 0.7228, "recall": 0.5483, "map50": 0.6391, "map50_95": 0.3472},
        {"epoch": 64, "precision": 0.6945, "recall": 0.5649, "map50": 0.6366, "map50_95": 0.3538},
        {"epoch": 66, "precision": 0.6909, "recall": 0.5849, "map50": 0.6433, "map50_95": 0.3498},
        {"epoch": 74, "precision": 0.6436, "recall": 0.5852, "map50": 0.6262, "map50_95": 0.3474},
    ],
}


# ========================
# HELPERS
# ========================
def apply_clahe(img: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE illumination normalization matching prepare_data.py
    so live inference matches the distribution seen during training.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)
    lab = cv2.merge([l_channel, a_channel, b_channel])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def compute_alert_level(class_summary: Dict[str, int]) -> str:
    """Determine threat severity from detected object counts."""
    if class_summary.get("fire", 0) > 0:
        return "CRITICAL"
    if class_summary.get("smoke", 0) > 0:
        return "WARNING"
    return "SAFE"


def annotate_detections(img: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
    """Draw bounding boxes and readable labels onto a copy of the image."""
    annotated = img.copy()
    h, w = annotated.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.55, min(0.85, w / 900.0))
    thickness = max(2, int(round(w / 320.0)))

    for det in detections:
        cls_name = det["class"]
        bbox = det["bbox"]
        x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]

        color = CLASS_COLORS.get(cls_name.lower(), DEFAULT_COLOR)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

        label = cls_name.upper()
        (label_w, label_h), baseline = cv2.getTextSize(label, font, font_scale, 2)

        # Keep label inside top edge of frame
        rect_top = y1 - label_h - baseline - 8
        rect_bottom = y1
        if rect_top < 0:
            rect_top = y1
            rect_bottom = min(h, y1 + label_h + baseline + 8)

        rect_right = min(w, x1 + label_w + 12)
        cv2.rectangle(annotated, (x1, rect_top), (rect_right, rect_bottom), color, -1)
        text_y = rect_bottom - baseline - 4
        cv2.putText(
            annotated,
            label,
            (x1 + 6, text_y),
            font,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated


def load_training_metrics() -> Dict[str, Any]:
    """Load training curve and peak metrics from results.csv if available."""
    csv_path = find_results_csv()
    if csv_path is None:
        return EMBEDDED_METRICS_SUMMARY

    history: List[Dict[str, Any]] = []
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cleaned = {k.strip(): v.strip() for k, v in row.items() if k}
                history.append(
                    {
                        "epoch": int(float(cleaned["epoch"])),
                        "precision": round(float(cleaned["metrics/precision(B)"]), 4),
                        "recall": round(float(cleaned["metrics/recall(B)"]), 4),
                        "map50": round(float(cleaned["metrics/mAP50(B)"]), 4),
                        "map50_95": round(float(cleaned["metrics/mAP50-95(B)"]), 4),
                        "train_box_loss": round(float(cleaned["train/box_loss"]), 4),
                        "val_box_loss": round(float(cleaned["val/box_loss"]), 4),
                        "time_sec": round(float(cleaned["time"]), 1),
                    }
                )
    except Exception:
        return EMBEDDED_METRICS_SUMMARY

    if not history:
        return EMBEDDED_METRICS_SUMMARY

    best_map50_row = max(history, key=lambda r: r["map50"])
    best_map95_row = max(history, key=lambda r: r["map50_95"])
    best_prec_row = max(history, key=lambda r: r["precision"])
    best_rec_row = max(history, key=lambda r: r["recall"])
    last_row = history[-1]

    summary = dict(EMBEDDED_METRICS_SUMMARY)
    summary["source"] = "results.csv"
    summary["training"] = {
        **EMBEDDED_METRICS_SUMMARY["training"],
        "epochs_completed": last_row["epoch"],
        "duration_minutes": round(last_row.get("time_sec", 2807.0) / 60.0, 1),
        "best_epoch": best_map50_row["epoch"],
    }
    summary["metrics"] = {
        "map50": best_map50_row["map50"],
        "map50_95": best_map95_row["map50_95"],
        "precision": best_map50_row["precision"],
        "precision_peak": best_prec_row["precision"],
        "recall": best_map50_row["recall"],
        "recall_peak": best_rec_row["recall"],
    }
    summary["history"] = history
    return summary


# ========================
# LIFESPAN & APP SETUP
# ========================
@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the YOLOv8 model cleanly on startup."""
    global model, MODEL_PATH, IS_FALLBACK_MODEL

    MODEL_PATH, IS_FALLBACK_MODEL = resolve_model_path()
    if not IS_FALLBACK_MODEL and os.path.exists(MODEL_PATH):
        model = YOLO(MODEL_PATH)
        print(f"[FireSense API] Trained model loaded from: {MODEL_PATH}")
    else:
        print(f"[FireSense API] WARNING: Trained model not found at: {MODEL_PATH}")
        print("[FireSense API] Falling back to pretrained yolov8n.pt (COCO classes).")
        model = YOLO("yolov8n.pt")
        IS_FALLBACK_MODEL = True

    yield


app = FastAPI(
    title="FireSense — Fire & Smoke Detection API",
    description="YOLOv8 inference backend for real-time fire and smoke detection.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ========================
# ENDPOINTS
# ========================
@app.get("/")
async def root():
    """Service overview endpoint."""
    return {
        "service": "FireSense Fire & Smoke Detection API",
        "version": "2.0.0",
        "status": "online",
        "endpoints": ["/health", "/detect", "/model-info", "/metrics", "/docs"],
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "is_fallback": IS_FALLBACK_MODEL,
        "model_path": MODEL_PATH,
        "classes": list(model.names.values()) if model and hasattr(model, "names") else [],
    }


@app.post("/detect")
async def detect_fire_smoke(
    file: UploadFile = File(...),
    conf_threshold: float = Query(default=0.25, ge=0.05, le=0.95),
    use_clahe: bool = Query(default=True),
    return_image: bool = Query(default=True),
):
    """
    Detect fire and smoke in an uploaded image or video frame.
    Set return_image=false for faster real-time streaming when the client draws overlays.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Allowed: {sorted(ALLOWED_CONTENT_TYPES)}",
        )

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Could not decode image")

        img_h, img_w = img.shape[:2]
        inference_img = apply_clahe(img) if use_clahe else img

        t0 = time.perf_counter()
        results = model.predict(
            source=inference_img,
            conf=conf_threshold,
            imgsz=640,
            verbose=False,
        )
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        detections: List[Dict[str, Any]] = []
        class_summary: Dict[str, int] = {}
        max_confidence = 0.0

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                conf = float(boxes.conf[i].cpu().numpy())
                cls_id = int(boxes.cls[i].cpu().numpy())
                cls_name = str(result.names[cls_id]).lower()

                x1, y1, x2, y2 = map(int, xyxy)
                x1 = max(0, min(img_w, x1))
                y1 = max(0, min(img_h, y1))
                x2 = max(0, min(img_w, x2))
                y2 = max(0, min(img_h, y2))

                area_ratio = round(((x2 - x1) * (y2 - y1)) / max(1, img_w * img_h), 4)
                max_confidence = max(max_confidence, conf)
                class_summary[cls_name] = class_summary.get(cls_name, 0) + 1

                detections.append(
                    {
                        "class": cls_name,
                        "confidence": round(conf, 4),
                        "area_ratio": area_ratio,
                        "bbox": {
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                        },
                    }
                )

        # Sort detections by highest confidence first
        detections.sort(key=lambda d: d["confidence"], reverse=True)

        annotated_image_data: Optional[str] = None
        if return_image:
            annotated_img = annotate_detections(img, detections)
            _, buffer = cv2.imencode(".jpg", annotated_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            img_base64 = base64.b64encode(buffer).decode("utf-8")
            annotated_image_data = f"data:image/jpeg;base64,{img_base64}"

        alert_level = compute_alert_level(class_summary)

        return JSONResponse(
            {
                "success": True,
                "alert_level": alert_level,
                "total_detections": len(detections),
                "detections": detections,
                "class_summary": class_summary,
                "max_confidence": round(max_confidence, 4),
                "inference_ms": inference_ms,
                "clahe_applied": use_clahe,
                "annotated_image": annotated_image_data,
                "image_size": {
                    "width": img_w,
                    "height": img_h,
                },
            }
        )

    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(exc)}")


@app.get("/model-info")
async def model_info():
    """Get information about the loaded model."""
    if model is None:
        return {"loaded": False}

    return {
        "loaded": True,
        "is_fallback": IS_FALLBACK_MODEL,
        "model_path": MODEL_PATH,
        "task": "detect",
        "imgsz": 640,
        "names": model.names if hasattr(model, "names") else {},
    }


@app.get("/metrics")
async def training_metrics():
    """Return evaluation metrics, confusion matrix, and training progression."""
    return load_training_metrics()


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    reload_enabled = os.environ.get("UVICORN_RELOAD", "false").lower() == "true"
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=reload_enabled)
