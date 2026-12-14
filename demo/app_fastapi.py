"""Optional FastAPI inference endpoint for Safety Helmet Detection (YOLOv8)."""

from io import BytesIO
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
import numpy as np
from ultralytics import YOLO

app = FastAPI(title="Safety Helmet Detection API")
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "best.pt"
_model = None


def get_model() -> YOLO:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(status_code=503, detail=f"Model not found at {MODEL_PATH}")
        _model = YOLO(str(MODEL_PATH))
    return _model


@app.get("/health")
def health():
    return {"status": "ok", "model_ready": MODEL_PATH.exists()}


@app.post("/predict")
async def predict(file: UploadFile = File(...), conf: float = 0.35):
    data = await file.read()
    img = Image.open(BytesIO(data)).convert("RGB")
    model = get_model()
    res = model.predict(np.array(img), conf=conf, verbose=False)[0]
    detections = []
    for box in res.boxes:
        detections.append({
            "class": model.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 4),
            "bbox_xyxy": [round(float(x), 1) for x in box.xyxy[0].tolist()],
        })
    return {"count": len(detections), "detections": detections}
