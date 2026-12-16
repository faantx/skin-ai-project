"""FastAPI server.  Jalankan:  uvicorn app.main:app --host 0.0.0.0 --port 8000"""
import os
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.engine import SkinEngine

MAX_BYTES = 10 * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
DISCLAIMER = "Hasil ini hanya prediksi AI untuk keperluan edukasi dan BUKAN diagnosis medis. Konsultasikan dengan dokter."

app = FastAPI(title="Skin Condition Detection API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])  # agar bisa dipanggil Flutter/Web lain
engine = SkinEngine()
STATIC = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(os.path.join(STATIC, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "backend": engine.backend, "classes": engine.classes}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"Tipe file tidak didukung: {file.content_type}. Gunakan JPG/PNG/WEBP.")
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Ukuran file maksimal 10 MB.")
    try:
        result = engine.predict(data)
    except Exception:
        raise HTTPException(422, "Gambar tidak dapat dibaca / rusak.")
    result["disclaimer"] = DISCLAIMER
    return result
