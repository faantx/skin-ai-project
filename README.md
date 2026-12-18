# SkinScan — Klasifikasi Kondisi Kulit Berbasis AI (Multi-Platform)

Sistem deteksi awal kondisi kulit berbasis citra (5 kelas: `acne`, `eczema`, `melanoma`, `normal`, `psoriasis`) dengan model CNN terkompresi **ONNX INT8** serta penjelasan kondisi dan saran penanganan awal.

> **Disclaimer:** Aplikasi ini hanya untuk keperluan edukasi dan bukan pengganti diagnosis medis dokter.

## Arsitektur Multi-Platform
1. **Web Browser (Lokal — FastAPI):** `app/main.py` + `app/static/index.html` (mendukung upload galeri, drag-drop, dan kamera langsung `getUserMedia`).
2. **Web Static (Online — Vercel / Netlify):** `public/index.html` menggunakan `onnxruntime-web` sehingga inferensi berjalan langsung di browser tanpa server Python.
3. **REST API:** `POST /predict`, `GET /health`, dan dokumentasi Swagger `GET /docs`.
4. **Desktop Terminal (CLI):** `predict.py` menggunakan `SkinEngine` yang sama dengan backend API.

## Struktur File Utama
- `train_cnn_onnx.py` — Pelatihan CNN Depthwise-Separable (PyTorch) + ekspor ONNX FP32 & kuantisasi INT8.
- `app/engine.py` — Inference engine terpadu (`onnx-cnn` dengan fallback `sklearn-rf`).
- `app/main.py` — Server FastAPI.
- `app/static/index.html` — Antarmuka web klasik (terhubung ke FastAPI).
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
  python predict.py test_raw
  ```
- Evaluasi Lengkap:
  ```bash
  python evaluate.py
  ```

## Hasil Evaluasi (`evaluation_report.json` — 250 Sampel Uji)
| Model | Ukuran | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Latensi Rata-rata |
|---|---:|---:|---:|---:|---:|---:|
| ONNX FP32 (`models/skin_model_fp32.onnx`) | 492.24 KB | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.51 ms |
| ONNX INT8 (`models/skin_model.onnx`) | 157.25 KB (-68.1%) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 2.16 ms |

- **Penggunaan RAM (RSS):** `194.07 MB` -> `201.34 MB`
- **Konsistensi Lintas Platform (CLI vs Web/API):** `25/25` (`100.0%`, `max_conf_diff = 0.000000`)

> **Catatan Dataset:** Dataset bawaan bersifat sintetis untuk pengujian pipeline. Untuk performa dunia nyata, latih ulang menggunakan dataset medis asli (mis. HAM10000 / ISIC / DermNet) lalu jalankan ulang `python evaluate.py`.

## Deploy Gratis ke Vercel
Set **Root Directory** ke `public` dan **Application Preset** ke `Other` (konfigurasi tersedia di `vercel.json`).
