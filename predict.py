"""Inferensi CLI (Desktop Terminal): python predict.py <gambar | folder>"""
import glob
import os
import sys
import pandas as pd
from app.engine import SkinEngine


def main():
    engine = SkinEngine()
    target = sys.argv[1] if len(sys.argv) > 1 else "test_raw"
    if os.path.isdir(target):
        files = sorted(
            p for p in glob.glob(os.path.join(target, "*"))
            if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp"))
        )
    else:
        files = [target]

    rows = []
    for f in files:
        with open(f, "rb") as fp:
            res = engine.predict(fp.read())
        rows.append((os.path.basename(f), res["prediction"], res["confidence"], res["inference_ms"], res["backend"]))

    df = pd.DataFrame(rows, columns=["filename", "prediksi", "confidence", "inference_ms", "backend"])
    if os.path.exists("test_raw_labels.csv") and os.path.isdir(target):
        df = df.merge(pd.read_csv("test_raw_labels.csv"), on="filename")
        print("Akurasi test_raw:", round(float((df.prediksi == df.label).mean()), 4))
    df.to_csv("hasil_prediksi.csv", index=False)
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
