"""Padanan lokal dari Cell 3 notebook Colab: latih model kematangan cabai (Matang / Mentah).

Alur (harus sama dengan notebook `colab/chili_ripeness_api_colab.ipynb` Cell 3):
1. Cari dataset (folder berisi data.yaml dan sub-folder */images).
2. Filter hanya kelas yang dipakai: Cabai Merah -> Matang, Cabai Setengah Matang -> Mentah.
3. Bagi train/val per FOTO ASLI (bukan per file), proporsional per label.
4. Augmentasi pencahayaan untuk data train + foto tambahan (opsional).
5. Ekstrak 9 fitur warna via pipeline: segmentasi -> mask -> morfologi -> masking biner.
6. Latih RandomForestClassifier dan simpan bundle ke backend/models/chili_ripeness_model.joblib.

Jalankan dari folder backend/:
    cd backend
    python train_chili_model.py

Dataset: isi DATASET_DIR di bawah, set environment CHILI_DATASET_DIR, atau taruh folder
`tubes_citra` di dekat proyek (script mencarinya otomatis sampai 2 level subfolder).
"""

import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import joblib
import numpy as np
import sklearn
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, cross_val_predict

from chili_pipeline import MODEL_COLS, MODEL_FEATURES, augment_color, color_features, run_pipeline

# ============================ KONFIGURASI ============================
DATASET_DIR = os.environ.get("CHILI_DATASET_DIR")   # isi manual, contoh: "D:/dataset/tubes_citra"
DATASET_FOLDER_NAME = "tubes_citra"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "chili_ripeness_model.joblib"
RETRAIN = True                # True = latih ulang walau model sudah ada. Ubah ke False setelah selesai.
# Filter kelas: nama kelas di data.yaml -> label yang dipakai. Kelas lain (Cabai Hijau,
# Cabai Kering-Busuk) diabaikan, baris labelnya dibuang.
CLASS_MAP = {"Cabai Merah": "Matang", "Cabai Setengah Matang": "Mentah"}
VAL_RATIO = 0.2
SEED = 42
REFIT_ALL = False             # True = model akhir dilatih ulang dengan SEMUA data (evaluasi jadi terlalu optimis)
AUG_COPIES = 3                # jumlah salinan augmentasi pencahayaan per gambar TRAIN (0 = tanpa augmentasi)
# Foto tambahan tanpa label kotak. Taruh foto di dua folder ini (folder yang tidak ada akan dilewati).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTRA_DIRS = {
    "Matang": str(_PROJECT_ROOT / "data" / "foto_tambahan" / "matang"),
    "Mentah": str(_PROJECT_ROOT / "data" / "foto_tambahan" / "mentah"),
}
# =====================================================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_dataset_root() -> Path:
    """Cari folder dataset (berisi data.yaml dan sub-folder */images) secara lokal."""
    if DATASET_DIR:
        candidates = [Path(DATASET_DIR)]
    else:
        bases = [Path.cwd(), Path(__file__).resolve().parent, _PROJECT_ROOT]
        candidates = []
        for base in bases:
            for pattern in (DATASET_FOLDER_NAME, f"*/{DATASET_FOLDER_NAME}", f"*/*/{DATASET_FOLDER_NAME}"):
                candidates += sorted(base.glob(pattern))
        # buang duplikat sambil mempertahankan urutan
        candidates = list(dict.fromkeys(candidates))
    for cand in candidates:
        if (cand / "data.yaml").exists() and list(cand.glob("*/images")):
            return cand
    raise FileNotFoundError(
        f"Folder dataset '{DATASET_FOLDER_NAME}' tidak ditemukan. Isi DATASET_DIR di train_chili_model.py "
        f"atau set environment CHILI_DATASET_DIR, contoh: CHILI_DATASET_DIR=D:/dataset/tubes_citra"
    )


def source_photo_id(stem: str) -> str:
    """ID foto asli: buang '_jpg.rf.<hash>' agar semua salinan augmentasi satu foto punya ID sama."""
    return re.sub(r"_(jpe?g|png|bmp|webp)\.rf\.[0-9a-zA-Z]+$", "", stem, flags=re.I)


def read_filtered_boxes(label_path: Path, id_to_label: dict):
    """Baca label YOLO, simpan HANYA baris kelas yang dipakai. Hasil: [(label, (cx, cy, w, h)), ...]."""
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        if cls not in id_to_label:
            continue                                   # <- filter: buang Hijau / Kering-Busuk
        vals = [float(v) for v in parts[1:]]
        if len(vals) == 4:                             # format box: cx cy w h
            cx, cy, w, h = vals
        else:                                          # format polygon: x1 y1 x2 y2 ... -> bounding box
            xs, ys = vals[0::2], vals[1::2]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        boxes.append((id_to_label[cls], (cx, cy, w, h)))
    return boxes


def collect_items(root: Path):
    """Daftar (path_gambar, boxes_terfilter, id_foto_asli) untuk gambar yang masih ada di folder."""
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    id_to_name = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    id_to_label = {i: CLASS_MAP[n] for i, n in id_to_name.items() if n in CLASS_MAP}
    if not id_to_label:
        raise ValueError(f"Tidak ada kelas {list(CLASS_MAP)} di data.yaml: {list(id_to_name.values())}")

    items, skipped = [], Counter()
    for img_dir in sorted(root.glob("*/images")):
        label_dir = img_dir.parent / "labels"
        for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            boxes = read_filtered_boxes(label_dir / f"{img.stem}.txt", id_to_label)
            if boxes:
                items.append((img, boxes, source_photo_id(img.stem)))
            else:
                skipped["dilewati (tanpa label Merah/Setengah Matang)"] += 1
    return items, skipped, id_to_name, id_to_label


def collect_extra_items():
    """Foto tambahan dari EXTRA_DIRS. Tanpa kotak label: seluruh cabai pada foto dianggap satu sampel."""
    items = []
    for label, folder in EXTRA_DIRS.items():
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for img in sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            items.append((img, [(label, None)], f"extra_{label}_{img.stem}"))
    return items


def dominant_label(boxes) -> str:
    return max(boxes, key=lambda b: (b[1][2] * b[1][3]) if b[1] else 1.0)[0]


def split_items(items, val_ratio: float, seed: int):
    """Bagi train/val per FOTO ASLI (bukan per file) dan proporsional per label, tanpa kebocoran data."""
    photos = defaultdict(list)
    for it in items:
        photos[it[2]].append(it)
    by_label = defaultdict(list)
    for gid, its in photos.items():
        by_label[dominant_label(its[0][1])].append(gid)

    rng = random.Random(seed)
    train, val = [], []
    for label, ids in sorted(by_label.items()):
        ids.sort()
        rng.shuffle(ids)
        n_val = max(1, round(len(ids) * val_ratio)) if len(ids) > 1 else 0
        for i, gid in enumerate(ids):
            (val if i < n_val else train).extend(photos[gid])
    return train, val, {k: len(v) for k, v in by_label.items()}


def extract_samples(items, aug_copies: int = 0, seed: int = SEED):
    """Jalankan alur segmentasi -> mask -> morfologi -> masking biner, lalu ambil fitur warna per cabai.
    aug_copies > 0 menambahkan salinan dengan variasi pencahayaan (hanya untuk data train)."""
    rng = random.Random(seed)
    X, y, groups, stats = [], [], [], Counter()
    for img_path, boxes, gid in items:
        original = cv2.imread(str(img_path))
        if original is None:
            stats["gagal dibaca"] += 1
            continue
        variants = [original] + [augment_color(original, rng) for _ in range(aug_copies)]
        for bgr in variants:
            out = run_pipeline(bgr)
            for label, box in boxes:
                if box is None:                              # foto tambahan: semua objek cabai pada foto
                    ids = [c["label"] for c in out["components"]]
                else:
                    cx, cy, w, h = box
                    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
                    ids = [c["label"] for c in out["components"]
                           if x1 <= c["centroid"][0] <= x2 and y1 <= c["centroid"][1] <= y2]
                if not ids:
                    stats["segmentasi gagal (objek tidak ditemukan)"] += 1
                    continue
                X.append(color_features(out["hsv"], out["lab"], np.isin(out["labels"], ids))[MODEL_COLS])
                y.append(label)
                groups.append(gid)
    return np.array(X), np.array(y, dtype=object), np.array(groups, dtype=object), stats


def new_classifier() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                  random_state=SEED, n_jobs=-1)


def train_classifier(train_items, val_items) -> None:
    print("Mengekstrak fitur (segmentasi -> mask -> morfologi -> masking biner)...")
    X_tr, y_tr, g_tr, st_tr = extract_samples(train_items, aug_copies=AUG_COPIES)
    X_va, y_va, g_va, st_va = extract_samples(val_items)
    for name, st in (("train", st_tr), ("val", st_va)):
        for reason, n in st.items():
            print(f"  [{name}] {reason}: {n}")
    print(f"Sampel train: {Counter(y_tr)} | val: {Counter(y_va)}")

    clf = new_classifier().fit(X_tr, y_tr)
    pred = clf.predict(X_va)
    print("\n=== Evaluasi pada data validasi (dibagi per foto asli) ===")
    print(classification_report(y_va, pred, digits=3))
    labels = sorted(set(y_va) | set(pred))
    print("Confusion matrix (baris = asli, kolom = prediksi), urutan:", labels)
    print(confusion_matrix(y_va, pred, labels=labels))

    X_all, y_all, g_all = np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va]), np.concatenate([g_tr, g_va])
    n_groups = len(set(g_all.tolist()))
    if n_groups >= 2:
        n_splits = min(5, n_groups)
        cv_pred = cross_val_predict(new_classifier(), X_all, y_all, groups=g_all, cv=GroupKFold(n_splits=n_splits))
        print(f"Akurasi cross-validation {n_splits}-fold (per foto asli): {(cv_pred == y_all).mean() * 100:.1f}%")
    else:
        print("Cross-validation dilewati: jumlah foto asli kurang dari 2.")

    importances = sorted(zip(MODEL_FEATURES, clf.feature_importances_), key=lambda t: -t[1])[:5]
    print("Fitur paling berpengaruh:", ", ".join(f"{n} ({v:.2f})" for n, v in importances))

    final = new_classifier().fit(X_all, y_all) if REFIT_ALL else clf
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "feature_names": MODEL_FEATURES, "class_map": CLASS_MAP,
                 "sklearn_version": sklearn.__version__}, MODEL_PATH)
    print(f"\nModel disimpan ke: {MODEL_PATH}" + (" (dilatih dengan semua data)" if REFIT_ALL else ""))
    print(f"Untuk backend lokal, pasang versi yang sama: pip install scikit-learn=={sklearn.__version__}")


if __name__ == "__main__":
    DATASET_ROOT = find_dataset_root()
    ITEMS, SKIPPED, ID_TO_NAME, ID_TO_LABEL = collect_items(DATASET_ROOT)
    EXTRA_ITEMS = collect_extra_items()
    ITEMS = ITEMS + EXTRA_ITEMS
    TRAIN_ITEMS, VAL_ITEMS, PHOTO_COUNTS = split_items(ITEMS, VAL_RATIO, SEED)

    print("Dataset ditemukan di:", DATASET_ROOT)
    print("Kelas di data.yaml  :", list(ID_TO_NAME.values()))
    print("Kelas yang dipakai  :", {ID_TO_NAME[i]: lab for i, lab in ID_TO_LABEL.items()})
    for reason, n in SKIPPED.items():
        print(f"{reason}: {n} gambar")
    print(f"Foto tambahan (EXTRA_DIRS): {len(EXTRA_ITEMS)} foto" if EXTRA_ITEMS
          else "Foto tambahan (EXTRA_DIRS): tidak ada (folder belum dibuat), hanya memakai dataset.")
    print(f"Gambar dipakai: {len(ITEMS)} file dari {sum(PHOTO_COUNTS.values())} foto asli "
          f"| train: {len(TRAIN_ITEMS)} | val: {len(VAL_ITEMS)}")
    for lab, n in sorted(PHOTO_COUNTS.items()):
        print(f"  {lab:<8}: {n} foto asli")

    if MODEL_PATH.exists() and not RETRAIN:
        print(f"\nModel sudah ada di {MODEL_PATH}, training dilewati (set RETRAIN = True untuk melatih ulang).")
    else:
        train_classifier(TRAIN_ITEMS, VAL_ITEMS)
