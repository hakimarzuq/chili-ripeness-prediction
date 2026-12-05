# Prediksi Kematangan Cabe (Chili Ripeness Prediction)

Repository tugas besar pengolahan citra digital untuk memprediksi kematangan buah cabe (**Matang** atau **Tidak Matang**) berdasarkan input gambar.

## Struktur Folder

```text
chili-ripeness-prediction/
├── frontend/              # Antarmuka web sederhana (HTML + CSS + JavaScript)
│   ├── index.html
│   ├── style.css
│   └── app.js
├── backend/               # Kerangka API server untuk integrasi algoritma prediksi
│   ├── README.md
│   ├── requirements.txt
│   └── app_example.py
├── .gitignore
└── README.md
```

---

## Cara Menjalankan Frontend

Frontend dibangun dengan **HTML, CSS, dan JavaScript murni** tanpa perlu instalasi Node.js atau bundler:

1. Buka file `frontend/index.html` langsung di browser, **atau** jalankan server lokal ringan (misal lewat ekstensi **Live Server** di VS Code atau `python -m http.server 5500` dari folder `frontend/`).
2. Pilih gambar cabe (drag & drop atau klik area upload).
3. Gunakan **Mode Simulasi (Mock)** jika backend algoritma belum dijalankan, atau matikan mode simulasi dan arahkan ke URL API backend (default: `http://localhost:8000/predict`).

---

## Kontrak API Backend (`POST /predict`)

Agar frontend dan algoritma backend dapat langsung terhubung tanpa saling ubah kode, backend diharapkan menyediakan endpoint berikut:

- **URL Default:** `http://localhost:8000/predict`
- **Method:** `POST`
- **Content-Type:** `multipart/form-data`
- **Field Input:** `image` (file gambar `.jpg`, `.jpeg`, `.png`, atau `.webp`)

### Format Response JSON yang Diharapkan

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
> - `probabilities` dan `processing_time_ms` bersifat opsional.
> - Pastikan **CORS** diaktifkan di backend agar request dari browser/frontend diizinkan.

Panduan integrasi lengkap untuk backend tersedia di [backend/README.md](backend/README.md).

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
   git commit -m "feat: implement chili ripeness prediction algorithm"
   git push -u origin feat/algoritma-prediksi
   ```
4. Buat **Pull Request** ke branch `main` di GitHub agar perubahan bisa digabungkan dengan aman tanpa konflik.
