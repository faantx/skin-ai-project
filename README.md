# Skin Condition Detection – Timeline Pertemuan 9–16
| Minggu | Isi | File |
|---|---|---|
| 9–10 | Eksplorasi data, dataset | `generate_dataset.py` (sintetis), ganti dgn dataset asli (HAM10000/ISIC/DermNet) |
| 11–12 | Training, tuning, konversi | `train_baseline.py` (CPU), `train_mobilenet.py` (Colab) → `.onnx`/`.tflite` |
| 13–14 | UI + inference engine | `predict.py` (bungkus ke FastAPI/Gradio/Flutter + onnxruntime) |
| 15 | Uji kinerja | `python predict.py test_raw` → akurasi + `hasil_prediksi.csv`; ukur latensi & ukuran model |
| 16 | Demo | upload foto → prediksi + confidence |

Jalankan: `python generate_dataset.py && python train_baseline.py && python predict.py test_raw`

⚠ Data sintetis hanya untuk uji alur pipeline. Hasil 100% di sini TIDAK mewakili performa nyata.
Model ini bukan alat diagnosis medis – tampilkan disclaimer di aplikasi.

## Menjalankan UI + API (Minggu 13–14)
```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- UI web: http://localhost:8000  (bisa dibuka dari HP di jaringan yang sama via http://<IP-laptop>:8000)
- Dokumentasi API otomatis (Swagger): http://localhost:8000/docs
- Health check: `GET /health`
- Prediksi: `curl -F "file=@test_raw/img_0001.png" http://localhost:8000/predict`

Engine otomatis memakai `models/skin_model.onnx` (CNN) bila ada; jika tidak, fallback ke `models/skin_rf.joblib`.
Setelah training di Colab: taruh `skin_model.onnx` + `classes.json` di folder `models/`, restart server.
Catatan: akses kamera (`capture`) di HP berfungsi pada HTTP lokal; untuk deploy publik gunakan HTTPS.
