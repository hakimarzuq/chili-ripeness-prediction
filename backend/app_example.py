"""Template server FastAPI untuk integrasi algoritma prediksi kematangan cabe."""

from io import BytesIO
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

app = FastAPI(
    title="Chili Ripeness Prediction API",
    description="Endpoint prediksi kematangan cabe (Matang / Tidak Matang).",
    version="2.0.0",
)

# Izinkan request dari frontend lokal (file://, localhost, 127.0.0.1, dll.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ======================== KONFIGURASI ALGORITMA =======================

# Kelas (sesuai nama di data.yaml) yang dianggap "Matang". Selain itu = "Tidak Matang".
RIPE_CLASSES = {"Cabai Merah"}
CONF_THRESHOLD = 0.25      # skor minimum deteksi
IOU_THRESHOLD = 0.5        # NMS
MAX_DETECTIONS = 20
INPUT_SIZE = 640           # sama dengan pre-processing dataset Roboflow (stretch 640x640)
RUNTIME = "google-colab"

WEIGHT_CANDIDATES = [
    Path("/content/best.pt"),                                   # upload manual di Colab
    Path("/content/drive/MyDrive/chili_ripeness/best.pt"),      # hasil training di Colab
    Path("/content/runs/chili/weights/best.pt"),                # run training terakhir di Colab
    Path(__file__).resolve().parent / "best.pt",               # bobot lokal (backend/best.pt)
    Path(__file__).resolve().parent.parent / "best.pt",       # bobot lokal (root repo)
]
# =======================================================================


_model = None


def get_model():
    """Muat bobot YOLO sekali saja (lazy)."""
    global _model
    if _model is None:
        weights = next((p for p in WEIGHT_CANDIDATES if p.exists()), None)
        if weights is None:
            raise RuntimeError(
                "Bobot model (best.pt) tidak ditemukan. Jalankan training di Google Colab "
                "(Cell 2) atau letakkan file best.pt di folder backend/."
            )
        from ultralytics import YOLO

        _model = YOLO(str(weights))
        print(f"Model dimuat dari: {weights}")
    return _model


def aggregate_detections(
    detections: List[Dict[str, object]], ripe_classes: Optional[set] = None
) -> Dict[str, object]:
    """Gabungkan semua deteksi pada satu gambar menjadi keputusan Matang / Tidak Matang.

    Tiap deteksi diberi bobot = confidence x luas box (cabai yang lebih besar/jelas lebih
    menentukan). Dari situ dihitung:
      - share  : porsi bobot kelas "matang" terhadap total bobot
      - C      : rata-rata confidence berbobot
      - P(matang) = share*C + (1-share)*(1-C)
    Jadi satu cabai merah dengan confidence 0.92 menghasilkan Matang 92% / Tidak Matang 8%,
    sedangkan gambar campuran atau deteksi yang ragu akan mendekati 50%.
    """
    ripe_classes = RIPE_CLASSES if ripe_classes is None else ripe_classes
    if not detections:
        raise ValueError(
            "Cabai tidak terdeteksi pada gambar. Pastikan cabai terlihat jelas dan tidak terlalu jauh."
        )

    weights = [float(d["confidence"]) * max(float(d["area"]), 1e-6) for d in detections]
    total_w = sum(weights)
    mean_conf = sum(float(d["confidence"]) * w for d, w in zip(detections, weights)) / total_w
    ripe_share = sum(w for d, w in zip(detections, weights) if d["class_name"] in ripe_classes) / total_w

    ripe_prob = ripe_share * mean_conf + (1.0 - ripe_share) * (1.0 - mean_conf)
    ripe_pct = round(ripe_prob * 100.0, 1)
    unripe_pct = round(100.0 - ripe_pct, 1)

    class_weight: Dict[str, float] = {}
    for d, w in zip(detections, weights):
        class_weight[str(d["class_name"])] = class_weight.get(str(d["class_name"]), 0.0) + w
    class_probabilities = {name: round(w / total_w * 100.0, 1) for name, w in class_weight.items()}
    dominant_class = max(class_weight, key=class_weight.get)

    if ripe_pct >= 50.0:
        prediction, confidence = "Matang", ripe_pct
    else:
        prediction, confidence = "Tidak Matang", unripe_pct

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": {"Matang": ripe_pct, "Tidak Matang": unripe_pct},
        "dominant_class": dominant_class,
        "class_probabilities": class_probabilities,
    }


def predict_chili_ripeness(image_bytes: bytes) -> Dict[str, object]:
    """Deteksi cabai dengan YOLO11 lalu tentukan kematangan (Matang / Tidak Matang)."""
    try:
        image = Image.open(BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")   # auto-orient seperti Roboflow
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("File bukan gambar yang valid.") from exc

    # Samakan dengan pre-processing dataset: stretch ke 640x640
    image = image.resize((INPUT_SIZE, INPUT_SIZE))

    model = get_model()
    result = model.predict(
        image, imgsz=INPUT_SIZE, conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
        max_det=MAX_DETECTIONS, agnostic_nms=True, verbose=False,
    )[0]

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxyn[0].tolist()
        detections.append({
            "class_name": model.names[int(box.cls[0])],
            "confidence": float(box.conf[0]),
            "area": max(x2 - x1, 0.0) * max(y2 - y1, 0.0),
            "box": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
        })

    output = aggregate_detections(detections)
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    output["num_detections"] = len(detections)
    output["detections"] = [
        {"class": d["class_name"], "confidence": round(d["confidence"] * 100.0, 1), "box": d["box"]}
        for d in detections
    ]
    return output


@app.get("/health")
def health_check() -> Dict[str, object]:
    return {"status": "ok", "runtime": RUNTIME, "model_loaded": _model is not None}


@app.post("/predict")
async def predict(image: UploadFile = File(...)) -> Dict[str, object]:
    """Menerima gambar cabe dan mengembalikan hasil prediksi kematangan."""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File harus berupa gambar (JPEG, PNG, atau WebP).",
        )

    contents = await image.read()
    if not contents:
        raise HTTPException(status_code=400, detail="File gambar kosong.")

    start = time.perf_counter()
    try:
        result = await run_in_threadpool(predict_chili_ripeness, contents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    result["processing_time_ms"] = round((time.perf_counter() - start) * 1000)
    return result
