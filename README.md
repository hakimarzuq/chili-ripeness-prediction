# Prediksi Kematangan Cabe (Chili Ripeness Prediction)

Repository tugas besar pengolahan citra digital untuk memprediksi kematangan buah cabe (**Matang** atau **Tidak Matang**) berdasarkan input gambar.

Alur pengolahan citra: **segmentasi HSV → mask biner → morfologi (opening, closing, isi lubang) → masking biner → fitur warna → klasifikasi**. Keputusan akhir per objek memakai aturan warna (dominan merah/oranye → **Matang**, dominan kuning/hijau → **Tidak Matang**), dengan **Random Forest** sebagai penentu untuk campuran warna yang seimbang. Backend berjalan ringan di laptop (tanpa GPU) dan frontend memakai HTML/CSS/JS murni.

## Struktur Folder

```text
chili-ripeness-prediction/
├── backend/                       # API FastAPI + pipeline + model
│   ├── app.py                     # Server API (GET /health, POST /predict)
│   ├── chili_pipeline.py          # Segmentasi, mask, morfologi, masking, fitur warna
│   ├── train_chili_model.py       # Padanan lokal dari notebook Cell 3
│   ├── requirements.txt
│   ├── README.md
│   └── models/
│       └── chili_ripeness_model.joblib   # Model siap pakai (dilatih scikit-learn 1.6.1)
├── colab/                         # Notebook Google Colab (training + API + tunnel)
│   └── chili_ripeness_api_colab.ipynb
├── frontend/                      # Antarmuka web (HTML + CSS + JavaScript)
│   ├── index.html
│   ├── style.css
│   └── app.js
├── matang1.jpg … matang3.jpg      # Contoh gambar uji (cabai matang)
├── mentah1.jpg … mentah3.jpg      # Contoh gambar uji (cabai belum matang / setengah matang)
├── data/                          # (opsional) dataset / foto tambahan untuk training lokal
└── README.md
```

> **Catatan sinkronisasi:** `backend/chili_pipeline.py` = Cell 2 notebook, dan aturan klasifikasi di `backend/app.py` = Cell 5 notebook. Jika salah satu diubah, samakan keduanya lalu **latih ulang** model agar fitur tetap identik.

---

## Menjalankan Backend Lokal (Disarankan)

Cara ini menghasilkan URL tetap `http://localhost:8000/predict` dan tidak bergantung pada Colab.

1. **Install dependensi** (Python 3.10+):
   ```bash
   cd backend
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```
   Model sudah tersedia di `backend/models/`, jadi tidak perlu training ulang. `requirements.txt` memakai `scikit-learn==1.6.1` di Python 3.10–3.13 (sesuai versi training); di Python 3.14 otomatis memakai versi terbaru karena wheel 1.6.1 belum tersedia.

2. **Jalankan server:**
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```
   Cek: buka `http://localhost:8000/health` → `{"status":"ok","model_loaded":true,...}`.

3. **Buka frontend:**
   - Buka `frontend/index.html` langsung di browser (atau lewat Live Server).
   - Matikan toggle **Mode Simulasi (Mock)**.
   - Isi **URL Endpoint API** dengan `http://localhost:8000/predict`, klik **Tes Koneksi**.
   - Unggah foto cabe lalu klik **Prediksi Kematangan**.

> Frontend yang di-host di `https://` (misalnya GitHub Pages) bisa diblokir browser saat memanggil `http://localhost`. Untuk demo, buka frontend secara lokal atau jalankan backend lewat Colab (HTTPS).

---

## Alternatif: Menjalankan di Google Colab

1. Buka [`colab/chili_ripeness_api_colab.ipynb`](colab/chili_ripeness_api_colab.ipynb) di [Google Colab](https://colab.research.google.com/) (upload file `.ipynb` atau buka dari GitHub repo).
2. Jalankan **Cell 1** — instalasi dependensi dan `cloudflared` (gratis, tanpa akun/token).
3. Jalankan **Cell 2** — fungsi alur pengolahan citra.
4. *(Sekali saja)* Jalankan **Cell 3** — filter dataset, ekstraksi fitur, training, lalu simpan `chili_ripeness_model.joblib` ke `MyDrive/chili_ripeness/`. Setelah selesai, ubah `RETRAIN = False`.
5. *(Opsional)* Jalankan **Cell 4** — visualisasi tiap tahap pada satu gambar.
6. Jalankan **Cell 5** — algoritma prediksi + definisi API FastAPI.
7. *(Opsional)* Jalankan **Cell 6** — evaluasi akurasi pada data validasi dan foto uji sendiri.
8. Jalankan **Cell 7** — server + Cloudflare Tunnel. Salin URL `https://xxxx.trycloudflare.com/predict` ke frontend, lalu klik **Tes Koneksi**.

> URL Cloudflare berubah setiap sesi Colab. Jika hanya ingin menguji tampilan UI tanpa server, aktifkan **Mode Simulasi (Mock)** di frontend.

---

## Kontrak API

### `GET /health`

```json
{ "status": "ok", "runtime": "local", "model_loaded": true, "model_path": "..." }
```

### `POST /predict`

- **Content-Type:** `multipart/form-data`
- **Field input:** `image` (file `.jpg`, `.jpeg`, `.png`, `.webp`)
- **Query opsional:** `include_stages=true` untuk menyertakan gambar tiap tahap (PNG base64).

Contoh response:

```json
{
  "prediction": "Matang",
  "confidence": 94.0,
  "probabilities": {
    "Matang": 94.0,
    "Tidak Matang": 6.0
  },
  "num_objects": 1,
  "color_ratio": {
    "merah": 94.0,
    "oranye": 0.2,
    "kuning": 0.5,
    "hijau": 5.2
  },
  "objects": [
    {
      "prediction": "Matang",
      "probability_matang": 94.0,
      "confidence": 94.0,
      "area_percent": 22.3,
      "box": [0.0261, 0.0893, 0.9658, 0.8429]
    }
  ],
  "processing_time_ms": 592
}
```

Dengan `include_stages=true`, response menambahkan:

```json
{ "stages": { "segmentasi": "data:image/png;base64,...", "mask": "...", "morfologi": "...", "masking_biner": "..." } }
```

**Catatan label:** model memakai kelas internal `Matang` / `Mentah`. API mengirim label `Matang` / `Tidak Matang` (lihat `UNRIPE_LABEL` di `app.py`). `confidence` memakai skala 0–100 dan merupakan keyakinan label yang diprediksi; frontend juga menormalkan nilai 0–1 bila ada. Pada `objects`, `probability_matang` = P(Matang) menurut model, sedangkan `confidence` = keyakinan label objek tersebut.

---

## Melatih Ulang Model

Model dilatih dari dataset berlabel YOLO (`data.yaml` + sub-folder `*/images` dan `*/labels`).

**Opsi A — Notebook Colab (utama):**
- Jalankan Cell 1–3. Cell 3 membagi train/val per foto asli, melakukan augmentasi pencahayaan, mengevaluasi, dan menyimpan model ke `MyDrive/chili_ripeness/`.
- Salin hasilnya ke `backend/models/chili_ripeness_model.joblib`.

**Opsi B — Script lokal (`backend/train_chili_model.py`):**
- Script ini adalah padanan lokal Cell 3 (9 fitur, augmentasi, split per foto, evaluasi).
- Isi `DATASET_DIR` di dalam script, atau set environment `CHILI_DATASET_DIR`, atau taruh folder `tubes_citra` di dekat proyek (dicari otomatis sampai 2 level subfolder).
- Jalankan dari folder `backend/`:
  ```bash
  python train_chili_model.py
  ```
- Foto tambahan tanpa label bisa ditaruh di `data/foto_tambahan/matang/` dan `data/foto_tambahan/mentah/` (opsional).

---

## Catatan

- `matang1–3.jpg`, `mentah1–3.jpg`, dan `images.jpg` adalah contoh gambar uji. Hasil pengujian lokal: `matang*.jpg` → **Matang** (84–93%), `mentah*.jpg` → **Tidak Matang** (97–98%), `images.jpg` (cabai oranye) → **Matang** (88%).
- `backend/models/chili_ripeness_model.joblib` sudah disertakan agar proyek langsung bisa dijalankan. Model dilatih dengan `scikit-learn==1.6.1`; jika memakai Python 3.14, peringatan `InconsistentVersionWarning` wajar dan hasil prediksi tetap valid.
- Folder `data/` (dataset/foto tambahan) tidak wajib ada untuk menjalankan aplikasi.
- CORS sudah aktif (`allow_origins=["*"]`) agar frontend lokal bisa memanggil API.

---

## Panduan Kolaborasi Git (Untuk Rekan Tim)

1. **Clone repository:**
   ```bash
   git clone https://github.com/hakimarzuq/chili-ripeness-prediction.git
   cd chili-ripeness-prediction
   ```
2. **Buat branch baru sebelum mengerjakan fitur/algoritma:**
   ```bash
   git checkout -b feat/nama-fitur
   ```
3. **Simpan perubahan dan push ke branch tersebut:**
   ```bash
   git add .
   git commit -m "feat: deskripsi perubahan"
   git push -u origin feat/nama-fitur
   ```
4. Buat **Pull Request** ke branch `main` di GitHub untuk direview dan di-merge.
