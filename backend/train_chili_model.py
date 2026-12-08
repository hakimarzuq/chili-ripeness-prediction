"""Fine-tuning classifier kematangan cabe (Matang / Mentah) - salinan dari notebook Cell 3.

Alur:
1. Load dataset dari folder (atau Google Drive: /content/drive/MyDrive/tubes_citra).
2. Filter hanya kelas yang dipakai: Cabai Merah -> Matang, Cabai Setengah Matang -> Mentah.
3. Split train/val per FOTO ASLI (bukan per file), proporsional per label.
4. Ekstrak fitur warna via pipeline: segmentasi -> mask -> morfologi -> masking biner -> color_features.
5. Train RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced").
6. Simpan bundle ke backend/models/chili_ripeness_model.joblib.

Catatan: jalankan dari folder backend/ (agar `from chili_pipeline import ...` resolve):
    cd backend
    python train_chili_model.py
"""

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

from chili_pipeline import FEATURE_NAMES, color_features, run_pipeline

# ============================ KONFIGURASI ============================
DATASET_DIR = None            # isi path lokal, contoh: /home/user/tubes_citra ; di Colab: /content/drive/MyDrive/tubes_citra
DATASET_FOLDER_NAME = "tubes_citra"
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "chili_ripeness_model.joblib"
RETRAIN = True
CLASS_MAP = {"Cabai Merah": "Matang", "Cabai Setengah Matang": "Mentah"}
VAL_RATIO = 0.2
SEED = 42
REFIT_ALL = False
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
# =====================================================================

def find_dataset_root() -> Path:
    if DATASET_DIR:
        candidates = [Path(DATASET_DIR)]
    else:
        raise FileNotFoundError("Isi DATASET_DIR (path folder dataset berisi data.yaml & sub-folder images).")
    for cand in candidates:
        if (cand / "data.yaml").exists() and list(cand.glob("*/images")):
            return cand
    raise FileNotFoundError(f"Folder dataset '{DATASET_FOLDER_NAME}' tidak ditemukan: {DATASET_DIR}")


def source_photo_id(stem: str) -> str:
    return re.sub(r"_(jpe?g|png|bmp|webp)\.rf\.[0-9a-zA-Z]+$", "", stem, flags=re.I)


def read_filtered_boxes(label_path: Path, id_to_label: dict):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(float(parts[0]))
        if cls not in id_to_label:
            continue
        vals = [float(v) for v in parts[1:]]
        if len(vals) == 4:
            cx, cy, w, h = vals
        else:
            xs, ys = vals[0::2], vals[1::2]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            w, h = max(xs) - min(xs), max(ys) - min(ys)
        boxes.append((id_to_label[cls], (cx, cy, w, h)))
    return boxes


def collect_items(root: Path):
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


def dominant_label(boxes) -> str:
    return max(boxes, key=lambda b: b[1][2] * b[1][3])[0]


def split_items(items, val_ratio: float, seed: int):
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


def extract_samples(items):
    X, y, groups = [], [], []
    for img_path, boxes, gid in items:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        out = run_pipeline(bgr)
        for label, (cx, cy, w, h) in boxes:
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            ids = [c["label"] for c in out["components"] if x1 <= c["centroid"][0] <= x2 and y1 <= c["centroid"][1] <= y2]
            if not ids:
                continue
            X.append(color_features(out["hsv"], out["lab"], np.isin(out["labels"], ids)))
            y.append(label)
            groups.append(gid)
    return np.array(X), np.array(y, dtype=object), np.array(groups, dtype=object)


def new_classifier() -> RandomForestClassifier:
    from sklearn.ensemble import RandomForestClassifier as RF
    return RF(n_estimators=300, min_samples_leaf=2, class_weight="balanced", random_state=SEED, n_jobs=-1)


def train_classifier(train_items, val_items) -> None:
    X_tr, y_tr, g_tr = extract_samples(train_items)
    X_va, y_va, g_va = extract_samples(val_items)
    clf = new_classifier().fit(X_tr, y_tr)
    pred = clf.predict(X_va)
    print("=== Evaluasi pada data validasi (dibagi per foto asli) ===")
    print(classification_report(y_va, pred, digits=3))
    print("Confusion matrix:", confusion_matrix(y_va, pred, labels=sorted(set(y_va) | set(pred))))
    X_all, y_all, g_all = np.vstack([X_tr, X_va]), np.concatenate([y_tr, y_va]), np.concatenate([g_tr, g_va])
    n_splits = min(5, len(set(g_all.tolist())))
    cv_pred = cross_val_predict(new_classifier(), X_all, y_all, groups=g_all, cv=GroupKFold(n_splits=n_splits))
    print(f"Akurasi CV {n_splits}-fold (per foto asli): {(cv_pred == y_all).mean() * 100:.1f}%")
    final = new_classifier().fit(X_all, y_all) if REFIT_ALL else clf
    joblib.dump(
        {"model": final, "feature_names": FEATURE_NAMES, "class_map": CLASS_MAP, "sklearn_version": sklearn.__version__},
        MODEL_PATH,
    )
    print(f"Model disimpan ke: {MODEL_PATH}")


if __name__ == "__main__":
    DATASET_ROOT = find_dataset_root()
    ITEMS, SKIPPED, ID_TO_NAME, ID_TO_LABEL = collect_items(DATASET_ROOT)
    TRAIN_ITEMS, VAL_ITEMS, PHOTO_COUNTS = split_items(ITEMS, VAL_RATIO, SEED)
    print("Dataset:", DATASET_ROOT, "| gambar dipakai:", len(ITEMS))
    train_classifier(TRAIN_ITEMS, VAL_ITEMS)
