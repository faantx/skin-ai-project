# SkinScan — Klasifikasi Kondisi Kulit Berbasis AI (Multi-Platform)

Sistem deteksi awal kondisi kulit berbasis citra (5 kelas: `acne`, `eczema`, `melanoma`, `normal`, `psoriasis`) dengan model **EfficientNet-B0** terkompresi **ONNX Float16** serta penjelasan medis, ciri gejala, dan saran penanganan awal.

> **Disclaimer:** Aplikasi ini hanya untuk keperluan edukasi dan bukan pengganti diagnosis medis dokter.

## Arsitektur Multi-Platform
1. **Web Browser (Lokal — FastAPI):** `app/main.py` + `app/static/index.html` (mendukung upload galeri, drag-drop, dan kamera langsung `getUserMedia`).
2. **Web Static (Online — Vercel / Netlify):** `public/index.html` menggunakan `onnxruntime-web` sehingga inferensi berjalan langsung di browser tanpa server Python.
3. **REST API:** `POST /predict`, `GET /health`, dan dokumentasi Swagger `GET /docs`.
4. **Desktop Terminal (CLI):** `predict.py` menggunakan `SkinEngine` yang sama dengan backend API.

## Struktur File Utama
- `build_clean_dataset.py` — Kurasi & deduplikasi dataset klinis asli (DermNet terfilter, Fitzpatrick17k-C, Neperl, non-vignette Melanoma) bebas bocor antar split.
- `train_real_skin.py` — Pelatihan transfer learning EfficientNet-B0 (PyTorch) dengan class weighting, label smoothing, dan ekspor ONNX FP32 + Float16.
- `app/engine.py` — Inference engine terpadu (`onnx-cnn` dengan fallback `sklearn-rf`).
- `app/main.py` — Server FastAPI.
- `app/static/index.html` — Antarmuka web Modern Medical Clean (terhubung ke FastAPI).
- `public/` — Versi static siap deploy ke Vercel (`index.html`, `skin_model.onnx`, `classes.json`).
- `predict.py` — Inferensi lewat terminal/CLI.
- `evaluate.py` — Benchmark metrik model, kompresi, latensi, RAM, dan konsistensi lintas platform (`evaluation_report.json`).

## Cara Menjalankan (Lokal)
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- Web UI: `http://localhost:8000`
- API Docs: `http://localhost:8000/docs`
- CLI (Desktop Terminal):
  ```bash
  python predict.py dataset_real/test/psoriasis/psoriasis_0000.jpg
  ```
- Evaluasi Lengkap:
  ```bash
  python evaluate.py
  ```

## Hasil Evaluasi (`evaluation_report.json` — 500 Sampel Uji Klinis Terkurasi)
| Model | Ukuran | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Latensi Rata-rata |
|---|---:|---:|---:|---:|---:|---:|
| ONNX FP32 (`models/skin_model_fp32.onnx`) | 15693.94 KB | 0.8860 | 0.8900 | 0.8860 | 0.8873 | 6.09 ms |
| ONNX FP16 (`models/skin_model.onnx`) | 7895.44 KB (-49.7%) | 0.8880 | 0.8921 | 0.8880 | 0.8893 | 5.99 ms |

Per-class F1-Score (`ONNX FP16`, 100 sampel uji per kelas):
- `acne`: `0.9215` (precision `0.9670`, recall `0.8800`)
- `eczema`: `0.7619` (precision `0.7273`, recall `0.8000`)
- `melanoma`: `0.9849` (precision `0.9899`, recall `0.9800`)
- `normal`: `0.9901` (precision `0.9804`, recall `1.0000`)
- `psoriasis`: `0.7879` (precision `0.7959`, recall `0.7800`)

- **Penggunaan RAM (RSS):** `214.30 MB` -> `241.63 MB`
- **Konsistensi Lintas Platform (CLI vs Web/API):** `25/25` (`100.0%`, `max_conf_diff = 0.000000`)

> **Dataset:** 4.371 foto klinis terkurasi bebas duplikat (`dataset_real/`: 3.371 train, 500 val, 500 test).

## Deploy Gratis ke Vercel
Set **Root Directory** ke `public` dan **Application Preset** ke `Other` (konfigurasi tersedia di `vercel.json`).
