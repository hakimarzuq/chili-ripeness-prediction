"""Template server FastAPI untuk integrasi algoritma prediksi kematangan cabe."""

from io import BytesIO
import time
from typing import Dict

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError

app = FastAPI(
    title="Chili Ripeness Prediction API",
    description="Endpoint prediksi kematangan cabe (Matang / Tidak Matang).",
    version="1.0.0",
)

# Izinkan request dari frontend lokal (file://, localhost, 127.0.0.1, dll.)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def predict_chili_ripeness(image_bytes: bytes) -> Dict[str, object]:
    """Placeholder fungsi prediksi kematangan cabe.

    Ganti isi fungsi ini dengan algoritma / model machine learning buatan tim.
    Pastikan output dictionary memuat key `prediction` dan `confidence`.
    """
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise ValueError("File bukan gambar yang valid.") from exc

    # TODO: Ganti logika heuristik sederhana berikut dengan algoritma/model tim.
    resized = image.resize((64, 64))
    pixels = list(resized.getdata())
    total_pixels = len(pixels)

    avg_r = sum(p[0] for p in pixels) / total_pixels
    avg_g = sum(p[1] for p in pixels) / total_pixels

    # Skor sementara: seberapa dominan kanal merah dibanding hijau
    red_ratio = (avg_r + 1.0) / (avg_r + avg_g + 2.0)
    ripe_prob = round(min(max(red_ratio * 100.0, 5.0), 95.0), 1)
    unripe_prob = round(100.0 - ripe_prob, 1)

    if ripe_prob >= 50.0:
        prediction = "Matang"
        confidence = ripe_prob
    else:
        prediction = "Tidak Matang"
        confidence = unripe_prob

    return {
        "prediction": prediction,
        "confidence": confidence,
        "probabilities": {
            "Matang": ripe_prob,
            "Tidak Matang": unripe_prob,
        },
    }


@app.get("/health")
def health_check() -> Dict[str, str]:
    """Endpoint sederhana untuk memastikan server backend aktif."""
    return {"status": "ok"}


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
        result = predict_chili_ripeness(contents)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    elapsed_ms = round((time.perf_counter() - start) * 1000)
    result["processing_time_ms"] = elapsed_ms
    return result
