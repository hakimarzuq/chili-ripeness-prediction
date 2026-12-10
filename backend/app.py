"""Server FastAPI lokal untuk prediksi kematangan cabai (Matang / Tidak Matang).

Jalankan dari folder backend/:
    uvicorn app:app --host 0.0.0.0 --port 8000

Model (chili_ripeness_model.joblib) dicari otomatis, lihat find_model_path().
"""

import os
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, Optional

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError

from chili_pipeline import FEATURE_NAMES, encode_png_b64, run_pipeline, stage_images

app = FastAPI(
    title="Chili Ripeness Prediction API",
    description="Prediksi kematangan cabai (Matang / Tidak Matang) dengan segmentasi, mask, morfologi, dan masking biner.",
    version="3.0.0",
)

# Izinkan request dari frontend lokal (file://, localhost, 127.0.0.1, dll.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

UNRIPE_LABEL = "Tidak Matang"          # nama kelas "Mentah" di API (frontend memakai "Tidak Matang")
RIPE_LABEL = "Matang"                   # nama kelas "Matang"
GREEN_FRAC_THRESHOLD = 0.4              # fraksi hijau >= 0.4 -> dominan hijau -> cabai muda (Tidak Matang)
YELLOW_FRAC_THRESHOLD = 0.5             # fraksi kuning >= 0.5 -> masih menguning -> Tidak Matang
RED_FRAC_THRESHOLD = 0.5                # fraksi merah >= 0.5 -> dominan merah -> cabai matang (Matang)
ORANGE_FRAC_THRESHOLD = 0.5             # fraksi oranye >= 0.5 -> cabai oranye/setengah matang -> Matang
# Catatan: dataset training hanya berisi merah pekat untuk kelas Matang, sehingga oranye
# cerah tidak dikenali model. Aturan warna di atas menutup celah tersebut.
MODEL_FILENAME = "chili_ripeness_model.joblib"
BASE_DIR = Path(__file__).resolve().parent

_bundle: Optional[dict] = None
_model_path: Optional[Path] = None


def find_model_path() -> Path:
    """Cari file model otomatis. Urutan: env CHILI_MODEL_PATH, models/, folder backend, folder induknya,
    lalu file *.joblib terbaru di models/."""
    env = os.environ.get("CHILI_MODEL_PATH")
    candidates = [Path(env)] if env else []
    candidates += [BASE_DIR / "models" / MODEL_FILENAME, BASE_DIR / MODEL_FILENAME,
                   BASE_DIR.parent / "models" / MODEL_FILENAME]
    for path in candidates:
        if path.is_file():
            return path
    found = sorted((BASE_DIR / "models").glob("*.joblib"), key=lambda p: p.stat().st_mtime, reverse=True)
    if found:
        return found[0]
    raise RuntimeError(
        f"File model '{MODEL_FILENAME}' tidak ditemukan. Salin dari Google Drive "
        f"(MyDrive/chili_ripeness/) ke folder {BASE_DIR / 'models'}, atau set env CHILI_MODEL_PATH."
    )


def get_model() -> dict:
    """Muat model klasifier sekali saja (lazy)."""
    global _bundle, _model_path
    if _bundle is None:
        _model_path = find_model_path()
        _bundle = joblib.load(_model_path)
        trained_with = _bundle.get("sklearn_version")
        import sklearn
        if trained_with and trained_with != sklearn.__version__:
            print(f"PERINGATAN: model dilatih dengan scikit-learn {trained_with}, di sini {sklearn.__version__}. "
                  f"Jika error/hasil aneh: pip install scikit-learn=={trained_with}")
        print(f"Model dimuat dari: {_model_path}")
    return _bundle


def decode_image(image_bytes: bytes) -> np.ndarray:
    try:
        image = Image.open(BytesIO(image_bytes))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("File bukan gambar yang valid.") from exc
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def classify_component_color(features: np.ndarray, model_prob_matang: Optional[float] = None) -> tuple:
    """Klasifikasi kematangan SATU objek cabai dari fitur fraksi warna
    (frac_merah, frac_oranye, frac_kuning, frac_hijau). Mengembalikan (label, prob).

    Aturan warna (selaras dengan tampilan visual cabai):
      - Dominan MERAH / ORANYE -> "Matang". Dataset hanya berisi merah pekat, sehingga
        oranye cerah (mis. cabai setengah matang lanjut) tidak dikenali model -> diputuskan aturan.
      - Dominan KUNING / HIJAU -> "Tidak Matang" (muda / masih menguning).
      - Campuran warna yang seimbang -> ikuti probabilitas model.
    """
    # features = [frac_merah, frac_oranye, frac_kuning, frac_hijau, ...]
    frac_merah = float(features[0])
    frac_oranye = float(features[1])
    frac_kuning = float(features[2])
    frac_hijau = float(features[3])

    # Merah / oranye -> matang. Probabilitas dari fraksi warna dominan.
    if frac_merah >= RED_FRAC_THRESHOLD or frac_oranye >= ORANGE_FRAC_THRESHOLD:
        prob = max(frac_merah, frac_oranye)
        if model_prob_matang is not None and frac_merah >= RED_FRAC_THRESHOLD:
            prob = max(prob, float(model_prob_matang))
        return RIPE_LABEL, float(prob)

    # Hijau / kuning -> belum matang (muda / transisi menguning).
    if frac_hijau >= GREEN_FRAC_THRESHOLD or frac_kuning >= YELLOW_FRAC_THRESHOLD:
        prob_unripe = max(frac_hijau, frac_kuning)
        if model_prob_matang is not None:
            prob_unripe = max(prob_unripe, float(1.0 - float(model_prob_matang)))
        return UNRIPE_LABEL, float(prob_unripe)

    # Campuran seimbang: percayakan ke model.
    if model_prob_matang is None:
        return UNRIPE_LABEL, 0.5
    prob = float(model_prob_matang)
    if prob >= 0.5:
        return RIPE_LABEL, prob
    return UNRIPE_LABEL, float(1.0 - prob)


def predict_chili_ripeness(image_bytes: bytes, include_stages: bool = False) -> Dict[str, object]:
    """Segmentasi -> mask -> morfologi -> masking biner -> fitur warna -> klasifikasi Matang / Tidak Matang."""
    out = run_pipeline(decode_image(image_bytes))
    components = out["components"]
    if not components:
        raise ValueError(
            "Cabai tidak terdeteksi pada gambar. Pastikan cabai terlihat jelas dengan latar yang kontras."
        )

    bundle = get_model()
    clf = bundle["model"]
    cols = [FEATURE_NAMES.index(n) for n in bundle["feature_names"]]      # fitur yang dipakai saat training
    matang_idx = list(clf.classes_).index("Matang")
    p_matang = clf.predict_proba(np.stack([c["features"][cols] for c in components]))[:, matang_idx]

    areas = np.array([c["area"] for c in components], dtype=np.float64)
    weights = areas / areas.sum()                       # cabai yang lebih besar lebih menentukan

    # Klasifikasi SATU PER OBJEK cabai yang terlihat, berdasarkan aturan warna fitur fraksi:
    #   Matang -> dominan merah; Tidak Matang (Mentah) -> dominan hijau; warna lain ikuti model.
    object_labels = []
    object_probs = []
    for c, p in zip(components, p_matang):
        label, prob = classify_component_color(c["features"], float(p))
        object_labels.append(label)
        object_probs.append(float(prob))

    # Hasil akhir agregasi per objek (bobot area -> mayoritas objek yang "Matang").
    # Logika ini harus sama dengan classify_component_color() di Cell 5 notebook Colab.
    ripe_weight = float(sum(float(w) for w, lab in zip(weights, object_labels) if lab == RIPE_LABEL))
    is_ripe = ripe_weight >= 0.5

    if is_ripe:
        prediction = RIPE_LABEL
        confidence = round(float(sum(float(w) * float(prob) for w, lab, prob in zip(weights, object_labels, object_probs) if lab == RIPE_LABEL)) * 100.0, 1)
    else:
        prediction = UNRIPE_LABEL
        confidence = round(float(sum(float(w) * float(prob) for w, lab, prob in zip(weights, object_labels, object_probs) if lab == UNRIPE_LABEL)) * 100.0, 1)

    color_names = ("merah", "oranye", "kuning", "hijau")
    ratios = np.stack([c["features"][:4] for c in components])
    color_ratio = {n: round(float((ratios[:, i] * weights).sum()) * 100.0, 1) for i, n in enumerate(color_names)}

    result = {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": {
            prediction: confidence,
            (UNRIPE_LABEL if prediction == RIPE_LABEL else RIPE_LABEL): round(100.0 - confidence, 1),
        },
        "num_objects": len(components),
        "color_ratio": color_ratio,
        "objects": [
            {
                "prediction": label,
                "probability_matang": round(float(p) * 100.0, 1),      # P(Matang) dari model
                "confidence": round(float(prob) * 100.0, 1),           # keyakinan label objek
                "area_percent": round(c["area_ratio"] * 100.0, 1),
                "box": [round(float(v), 4) for v in c["box"]],
            }
            for c, p, label, prob in zip(components, p_matang, object_labels, object_probs)
        ],
    }
    if include_stages:
        result["stages"] = {name: encode_png_b64(img) for name, img in stage_images(out).items()}
    return result


try:                                    # muat saat server menyala agar permintaan pertama cepat
    get_model()
except RuntimeError as exc:
    print("PERINGATAN:", exc)


@app.get("/health")
def health_check() -> Dict[str, object]:
    """Endpoint sederhana untuk memastikan server backend aktif."""
    return {"status": "ok", "runtime": "local", "model_loaded": _bundle is not None,
            "model_path": str(_model_path) if _model_path else None}


@app.post("/predict")
async def predict(image: UploadFile = File(...), include_stages: bool = False) -> Dict[str, object]:
    """Menerima gambar cabai dan mengembalikan hasil prediksi kematangan."""
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File harus berupa gambar (JPEG, PNG, atau WebP).")

    contents = await image.read()
    if not contents:
        raise HTTPException(status_code=400, detail="File gambar kosong.")

    start = time.perf_counter()
    try:
        result = await run_in_threadpool(predict_chili_ripeness, contents, include_stages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    result["processing_time_ms"] = round((time.perf_counter() - start) * 1000)
    return result
