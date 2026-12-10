# Backend Prediksi Kematangan Cabai

Backend memakai alur pengolahan citra (segmentasi → mask → morfologi → masking biner), lalu 9 fitur warna untuk menentukan **Matang** atau **Tidak Matang**. Keputusan akhir per objek memakai aturan warna (dominan merah/oranye → Matang, dominan kuning/hijau → Tidak Matang), dengan Random Forest sebagai penentu campuran warna. Tidak memerlukan GPU.

## Menjalankan Server Lokal (URL Tetap)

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
   `requirements.txt` memakai `scikit-learn==1.6.1` di Python 3.10–3.13 (sama dengan versi training) dan versi terbaru di Python 3.14.

2. **Model** sudah tersedia di `backend/models/chili_ripeness_model.joblib`. Server mencari model otomatis dengan urutan:
   - environment variable `CHILI_MODEL_PATH`,
   - `backend/models/chili_ripeness_model.joblib`,
   - `backend/chili_ripeness_model.joblib`,
   - `models/chili_ripeness_model.joblib` di folder induk,
   - file `*.joblib` terbaru di `backend/models/`.

3. **Jalankan server:**
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```
   Cek: `http://localhost:8000/health`.

4. Di frontend, matikan **Mode Simulasi (Mock)**, isi `http://localhost:8000/predict`, klik **Tes Koneksi**, lalu unggah gambar.

Frontend yang di-host di `https://` (misalnya GitHub Pages) bisa diblokir browser saat memanggil `http://localhost`.

## Endpoint

- `GET /health` → `{"status": "ok", "runtime": "local", "model_loaded": true, "model_path": "..."}`
- `POST /predict` (field `image`) → `prediction`, `confidence`, `probabilities`, `num_objects`, `color_ratio`, `objects`, `processing_time_ms`.
- `POST /predict?include_stages=true` → menambahkan `stages`: gambar PNG base64 tahap segmentasi, mask, morfologi, dan masking biner.

## Melatih Ulang Model

Model dilatih dengan 9 fitur (`MODEL_FEATURES` di `chili_pipeline.py`); fitur simpangan (`std_s`, `std_v`, `std_a`) sengaja dibuang karena sensitif terhadap pantulan cahaya dan bayangan.

**Opsi A — Notebook Colab (utama):**
- Jalankan Cell 1–3 di `../colab/chili_ripeness_api_colab.ipynb`. Model disimpan ke `MyDrive/chili_ripeness/chili_ripeness_model.joblib`.
- Salin hasilnya ke `backend/models/`.

**Opsi B — Script lokal (padanan Cell 3):**
```bash
cd backend
python train_chili_model.py
```
Isi `DATASET_DIR` di script, set environment `CHILI_DATASET_DIR`, atau taruh folder dataset `tubes_citra` di dekat proyek. Foto tambahan opsional dapat ditaruh di `data/foto_tambahan/matang/` dan `data/foto_tambahan/mentah/`.

## Catatan

- `chili_pipeline.py` adalah salinan Cell 2 notebook; `app.py` mengikuti aturan klasifikasi Cell 5. Jika salah satunya diubah, samakan keduanya lalu **latih ulang** model.
- Jika muncul peringatan versi scikit-learn: di Python 3.10–3.13 install `scikit-learn==1.6.1` (versi training); di Python 3.14 peringatan ini wajar karena wheel 1.6.1 belum tersedia dan prediksi tetap berjalan.
- `matang1–3.jpg` / `mentah1–3.jpg` di root repo bisa dipakai untuk uji cepat:
  ```bash
  curl -X POST -F "image=@../matang1.jpg" http://localhost:8000/predict
  curl -X POST -F "image=@../mentah1.jpg" http://localhost:8000/predict
  ```

## Alternatif: Jalankan di Google Colab

Cell 5 dan Cell 7 di notebook tetap bisa dipakai untuk demo sementara lewat Cloudflare Tunnel (URL berubah tiap sesi).
