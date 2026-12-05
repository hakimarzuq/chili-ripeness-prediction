# Backend Integration Guide (Algoritma Prediksi Kematangan Cabe)

Folder ini berisi template server API berbasis **FastAPI** untuk menghubungkan algoritma pengolahan citra / machine learning dengan `frontend/`.

## Langkah Integrasi

1. Buat dan aktifkan virtual environment Python:
   ```bash
   cd backend
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. Install dependensi dasar (dan tambahkan library algoritma yang digunakan, mis. `opencv-python`, `numpy`, `scikit-learn`, `tensorflow`, atau `torch`):
   ```bash
   pip install -r requirements.txt
   ```
3. Buka `app_example.py` (atau salin menjadi `app.py`), lalu ubah isi fungsi `predict_chili_ripeness(image_bytes)` dengan logika ekstraksi fitur / model prediksi kematangan cabe yang sudah dibuat.
4. Jalankan server API secara lokal:
   ```bash
   uvicorn app_example:app --reload --host 0.0.0.0 --port 8000
   ```
5. Buka frontend, matikan **Mode Simulasi (Mock)**, dan pastikan URL endpoint mengarah ke `http://localhost:8000/predict`.
