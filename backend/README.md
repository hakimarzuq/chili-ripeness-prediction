# Backend Prediksi Kematangan Cabai

Backend memakai alur pengolahan citra (segmentasi → mask → morfologi → masking biner), lalu klasifier Random Forest atas fitur warna untuk menentukan **Matang** atau **Tidak Matang**. Tidak memerlukan GPU.

## Menjalankan Server Lokal (URL tetap)

1. **Latih model sekali di Google Colab** (`../colab/chili_ripeness_api_colab.ipynb`, Cell 1–3). Hasilnya `chili_ripeness_model.joblib` di `MyDrive/chili_ripeness/`. Setelah training, Cell 3 mencetak versi scikit-learn yang dipakai.
2. **Salin file model** dari Drive ke folder `backend/models/`:
   ```text
   backend/
   ├── app.py
   ├── chili_pipeline.py
   ├── requirements.txt
   └── models/
       └── chili_ripeness_model.joblib
   ```
   Server mencari model otomatis di `models/`. Lokasi lain bisa diatur dengan environment variable `CHILI_MODEL_PATH`.
3. **Buat virtual environment dan install dependensi:**
   ```bash
   cd backend
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   pip install -r requirements.txt
   pip install scikit-learn==<versi dari Cell 3>
   ```
4. **Jalankan server:**
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```
5. Di frontend, matikan **Mode Simulasi (Mock)** dan isi URL endpoint dengan `http://localhost:8000/predict`, lalu klik **Tes Koneksi**. URL ini tetap, tidak berubah seperti URL Cloudflare, dan tidak bergantung pada Colab.

Buka frontend dari `frontend/index.html` langsung (file://) atau Live Server. Frontend yang di-host di `https://` (misalnya GitHub Pages) bisa diblokir browser saat memanggil `http://localhost`.

## Endpoint

- `GET /health` → `{"status": "ok", "model_loaded": true, ...}`
- `POST /predict` (field `image`) → `prediction`, `confidence`, `probabilities`, `processing_time_ms`, serta `color_ratio` dan `objects` (detail tiap cabai).
- `POST /predict?include_stages=true` → menambahkan `stages`: gambar PNG base64 tahap segmentasi, mask, morfologi, dan masking biner.

## Catatan

- `chili_pipeline.py` adalah salinan Cell 2 notebook. Jika parameter di salah satunya diubah, samakan keduanya lalu **latih ulang** model, karena fitur harus sama persis dengan saat training.
- Jika muncul peringatan versi scikit-learn atau error saat memuat model, samakan versinya dengan yang dicetak Cell 3.
- `app_example.py` (template lama) boleh dihapus.

## Alternatif: Jalankan di Google Colab

Cell 5 dan Cell 7 di notebook tetap bisa dipakai untuk demo sementara lewat Cloudflare Tunnel (URL berubah tiap sesi).
