"""Alur pengolahan citra untuk prediksi kematangan cabai.

    1. Segmentasi   : ubah ke HSV, pisahkan piksel cabai dari latar dengan ambang warna
    2. Mask         : hasil segmentasi menjadi mask biner mentah
    3. Morfologi    : opening -> closing -> isi lubang -> buang objek kecil
    4. Masking biner: mask akhir x citra asli -> hanya piksel cabai yang dianalisis

Salinan dari Cell 2 notebook colab/chili_ripeness_api_colab.ipynb. Jika parameter diubah
di salah satu tempat, samakan di tempat lainnya (fitur harus identik dengan saat training).
"""
import base64
import random

import cv2
import numpy as np

# ============================ PARAMETER ============================
MAX_SIDE = 640            # sisi terpanjang gambar (gambar lebih besar diperkecil)
BLUR_KSIZE = 5            # Gaussian blur untuk meredam noise sebelum segmentasi
S_MIN, S_MAX_THR = 40, 150   # batas saturasi minimum (dihitung otomatis dengan Otsu, lalu dibatasi)
V_MIN = 20                # abaikan piksel yang terlalu gelap (hitam pekat / kotak cutout)
H_CHILI_MAX = 80          # hue (skala OpenCV 0-180): 0-80 = merah, oranye, kuning, hijau
H_RED_WRAP_MIN = 165      # hue 165-180 = merah (hue merah "melingkar")
OPEN_KSIZE = 5            # kernel opening: membuang bintik noise
CLOSE_KSIZE = 9           # kernel closing: menutup celah / pantulan cahaya pada cabai
MIN_AREA_RATIO = 0.01     # objek lebih kecil dari 1% luas gambar dianggap noise
MAX_OBJECTS = 10          # maksimum cabai (objek) yang dianalisis per gambar
RED_MAX_H, ORANGE_MAX_H, YELLOW_MAX_H = 10, 22, 35   # batas hue merah / oranye / kuning
# ===================================================================

FEATURE_NAMES = [
    "frac_merah", "frac_oranye", "frac_kuning", "frac_hijau",
    "mean_s", "std_s", "mean_v", "std_v",
    "mean_L", "mean_a", "mean_b", "std_a",
]
# Fitur yang dipakai model. Fitur simpangan (std_s, std_v, std_a) sengaja DIBUANG: nilainya sangat bergantung pada
# pantulan cahaya, bayangan, dan banyaknya cabai yang menyatu, sehingga membuat model salah pada foto di luar dataset.
MODEL_FEATURES = [
    "frac_merah", "frac_oranye", "frac_kuning", "frac_hijau",
    "mean_s", "mean_v", "mean_L", "mean_a", "mean_b",
]
MODEL_COLS = [FEATURE_NAMES.index(n) for n in MODEL_FEATURES]


def resize_max_side(bgr: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return bgr
    return cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def segment_color(bgr: np.ndarray):
    """Tahap 1 + 2: Segmentasi warna di ruang HSV -> mask biner mentah."""
    blur = cv2.GaussianBlur(bgr, (BLUR_KSIZE, BLUR_KSIZE), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # Latar putih/abu punya saturasi rendah, cabai saturasi tinggi -> ambang saturasi dicari otomatis (Otsu)
    otsu, _ = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    s_thr = int(np.clip(otsu, S_MIN, S_MAX_THR))
    hue_ok = (h <= H_CHILI_MAX) | (h >= H_RED_WRAP_MIN)      # buang biru / teal / ungu
    mask_raw = (hue_ok & (s >= s_thr) & (v >= V_MIN)).astype(np.uint8) * 255
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    return hsv, lab, mask_raw, s_thr


def clean_mask(mask_raw: np.ndarray) -> np.ndarray:
    """Tahap 3: Morfologi (opening, closing, isi lubang, buang objek kecil)."""
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KSIZE, OPEN_KSIZE))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (CLOSE_KSIZE, CLOSE_KSIZE))
    m = cv2.morphologyEx(mask_raw, cv2.MORPH_OPEN, k_open)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(m)
    min_area = MIN_AREA_RATIO * m.size
    for c in contours:
        if cv2.contourArea(c) >= min_area:
            cv2.drawContours(filled, [c], -1, 255, -1)       # -1 = isi penuh (menutup lubang)
    return filled


def color_features(hsv: np.ndarray, lab: np.ndarray, pixel_mask: np.ndarray) -> np.ndarray:
    """Fitur warna dari piksel cabai saja (Tahap 4: masking biner)."""
    hp, lp = hsv[pixel_mask], lab[pixel_mask]
    h = hp[:, 0].astype(np.int32)
    s, v = hp[:, 1].astype(np.float32), hp[:, 2].astype(np.float32)
    n = max(len(h), 1)
    red = (h <= RED_MAX_H) | (h >= H_RED_WRAP_MIN)
    orange = (h > RED_MAX_H) & (h <= ORANGE_MAX_H)
    yellow = (h > ORANGE_MAX_H) & (h <= YELLOW_MAX_H)
    green = (h > YELLOW_MAX_H) & (h <= H_CHILI_MAX)
    L, a, b = (lp[:, i].astype(np.float32) for i in range(3))
    return np.array([
        red.sum() / n, orange.sum() / n, yellow.sum() / n, green.sum() / n,
        s.mean(), s.std(), v.mean(), v.std(),
        L.mean(), a.mean(), b.mean(), a.std(),
    ], dtype=np.float32)


def augment_color(bgr: np.ndarray, rng: random.Random) -> np.ndarray:
    """Variasi pencahayaan untuk training: suhu warna (hangat/dingin), gamma (terang/gelap), saturasi."""
    img = bgr.astype(np.float32) / 255.0
    t = rng.uniform(-0.2, 0.2)
    gains = np.array([1.0 - t, rng.uniform(0.92, 1.08), 1.0 + t], dtype=np.float32)   # urutan B, G, R
    img = np.clip(img * gains, 0.0, 1.0) ** rng.uniform(0.8, 1.25)
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.2), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def run_pipeline(bgr: np.ndarray) -> dict:
    """Jalankan seluruh alur pada satu gambar BGR; kembalikan hasil tiap tahap + daftar objek cabai."""
    bgr = resize_max_side(bgr)
    height, width = bgr.shape[:2]
    hsv, lab, mask_raw, s_thr = segment_color(bgr)           # 1. Segmentasi  2. Mask
    mask = clean_mask(mask_raw)                              # 3. Morfologi
    masked = cv2.bitwise_and(bgr, bgr, mask=mask)            # 4. Masking biner

    n, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA_RATIO * height * width:
            continue
        components.append({
            "label": i,
            "area": int(area),
            "area_ratio": float(area) / (height * width),
            "box": [x / width, y / height, (x + w) / width, (y + h) / height],
            "centroid": (centroids[i][0] / width, centroids[i][1] / height),
            "features": color_features(hsv, lab, labels == i),
        })
    components.sort(key=lambda c: c["area"], reverse=True)

    return {
        "image": bgr, "hsv": hsv, "lab": lab, "labels": labels,
        "mask_raw": mask_raw, "mask": mask, "masked": masked,
        "components": components[:MAX_OBJECTS], "s_threshold": s_thr,
    }


def stage_images(out: dict) -> dict:
    """Gambar visual tiap tahap (untuk ditampilkan / dikirim ke frontend)."""
    bgr, mask_raw, mask = out["image"], out["mask_raw"], out["mask"]
    gray = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    segmented = np.where(mask_raw[..., None] > 0, bgr, (gray * 0.35).astype(np.uint8))
    masked = out["masked"].copy()
    height, width = masked.shape[:2]
    for c in out["components"]:
        x1, y1, x2, y2 = c["box"]
        cv2.rectangle(masked, (int(x1 * width), int(y1 * height)), (int(x2 * width), int(y2 * height)),
                      (0, 255, 255), 2)
    return {
        "segmentasi": segmented,
        "mask": cv2.cvtColor(mask_raw, cv2.COLOR_GRAY2BGR),
        "morfologi": cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR),
        "masking_biner": masked,
    }


def encode_png_b64(img: np.ndarray, max_side: int = 320) -> str:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
