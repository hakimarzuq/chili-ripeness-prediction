# Backend Integration Guide (Algoritma Prediksi Kematangan Cabe)

## Opsi Utama: Jalankan di Google Colab (Ringan untuk Laptop)

Jika tidak ingin menginstal Python dan library pengolahan citra di laptop, gunakan notebook siap pakai di [`../colab/chili_ripeness_api_colab.ipynb`](../colab/chili_ripeness_api_colab.ipynb):
1. Upload atau buka notebook tersebut di Google Colab.
2. Edit fungsi `predict_chili_ripeness(image_bytes)` pada Cell 2 dengan algoritma/model buatan tim.
3. Jalankan Cell 3 untuk mendapatkan URL HTTPS sementara (`https://xxxx.trycloudflare.com/predict`) yang langsung bisa ditempel ke `frontend/index.html`.

---

## Opsi Alternatif: Jalankan Server Lokal

Jika ingin menjalankan backend secara lokal di laptop yang sudah terpasang Python:

1. Buat dan aktifkan virtual environment Python:
   ```bash
   cd backend
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Ubah fungsi `predict_chili_ripeness(image_bytes)` di `app_example.py`.
4. Jalankan server API lokal:
   ```bash
   uvicorn app_example:app --reload --host 0.0.0.0 --port 8000
   ```
5. Buka frontend, matikan **Mode Simulasi (Mock)**, dan arahkan URL endpoint ke `http://localhost:8000/predict`.
