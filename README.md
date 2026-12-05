# Prediksi Kematangan Cabe (Chili Ripeness Prediction)

Repository tugas besar pengolahan citra digital untuk memprediksi kematangan buah cabe (**Matang** atau **Tidak Matang**) berdasarkan input gambar.

Backend algoritma dirancang agar ringan di laptop dengan berjalan di **Google Colab** (`colab/chili_ripeness_api_colab.ipynb`), sedangkan frontend berjalan ringan di browser memakai HTML/CSS/JS murni.

## Struktur Folder

```text
chili-ripeness-prediction/
├── colab/                 # Notebook Google Colab siap pakai (FastAPI + Cloudflare Tunnel)
│   └── chili_ripeness_api_colab.ipynb
├── frontend/              # Antarmuka web sederhana (HTML + CSS + JavaScript)
│   ├── index.html
│   ├── style.css
│   └── app.js
├── backend/               # Alternatif kerangka API server jika dijalankan lokal
│   ├── README.md
│   ├── requirements.txt
│   └── app_example.py
├── .gitignore
└── README.md
```

---

## Alur Menjalankan dengan Google Colab (Disarankan)

1. **Jalankan Backend di Google Colab (bagian algoritma):**
   - Buka [`colab/chili_ripeness_api_colab.ipynb`](colab/chili_ripeness_api_colab.ipynb) di [Google Colab](https://colab.research.google.com/) (upload file `.ipynb` atau buka langsung dari GitHub repo).
   - Jalankan **Cell 1** untuk instalasi dependensi dan `cloudflared` (gratis, tanpa daftar akun/token).
   - Masukkan algoritma/model kematangan cabe ke fungsi `predict_chili_ripeness()` di **Cell 2**, lalu jalankan.
   - Jalankan **Cell 3** sampai muncul URL publik seperti `https://xxxx.trycloudflare.com/predict`. Biarkan cell ini tetap berjalan.

2. **Buka Frontend di Browser (tanpa install Python/Node):**
   - Buka `frontend/index.html` langsung di browser (atau lewat Live Server).
   - Matikan toggle **Mode Simulasi (Mock)**.
   - Tempel URL dari Colab ke kolom **URL Endpoint API** → klik **Tes Koneksi** untuk memastikan status terhubung.
   - Unggah foto cabe lalu klik **Prediksi Kematangan**.

*(Jika belum menyalakan Google Colab, aktifkan **Mode Simulasi (Mock)** di frontend untuk menguji tampilan UI.)*

---

## Kontrak API Backend (`POST /predict`)

- **Method:** `POST`
- **Content-Type:** `multipart/form-data`
- **Field Input:** `image` (file gambar `.jpg`, `.jpeg`, `.png`, atau `.webp`)
- **Health Check:** `GET /health` → mengembalikan `{"status": "ok"}`

### Format Response JSON

```json
{
  "prediction": "Matang",
  "confidence": 94.5,
  "probabilities": {
    "Matang": 94.5,
    "Tidak Matang": 5.5
  },
  "processing_time_ms": 42
}
```

> **Catatan:**
> - `confidence` boleh dalam skala `0–100` (mis. `94.5`) atau `0–1` (mis. `0.945`); frontend akan menormalisasinya ke persentase otomatis.
> - Pastikan **CORS** aktif di backend (`allow_origins=["*"]`) agar request dari browser diizinkan.

---

## Panduan Kolaborasi Git (Untuk Rekan Tim)

1. **Clone repository:**
   ```bash
   git clone https://github.com/hakimarzuq/chili-ripeness-prediction.git
   cd chili-ripeness-prediction
   ```
2. **Buat branch baru sebelum mengerjakan fitur/algoritma:**
   ```bash
   git checkout -b feat/algoritma-prediksi
   ```
3. **Simpan perubahan dan push ke branch tersebut:**
   ```bash
   git add .
   git commit -m "feat: implement chili ripeness algorithm in colab notebook"
   git push -u origin feat/algoritma-prediksi
   ```
4. Buat **Pull Request** ke branch `main` di GitHub untuk direview dan di-merge.
