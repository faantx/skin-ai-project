"""Inferensi: python predict.py <gambar | folder> ; juga evaluasi test_raw jika ada test_raw_labels.csv"""
import sys, os, glob, json, joblib, numpy as np, pandas as pd
from train_baseline import features
clf = joblib.load("models/skin_rf.joblib"); CLASSES = json.load(open("models/classes.json"))

def predict_file(p):
    pr = clf.predict_proba([features(p)])[0]; i = int(pr.argmax())
    return CLASSES[i], float(pr[i]), dict(zip(CLASSES, map(float, pr.round(3))))

if __name__ == "__main__":
    t = sys.argv[1] if len(sys.argv) > 1 else "test_raw"
    files = sorted(glob.glob(os.path.join(t, "*.png"))) if os.path.isdir(t) else [t]
    res = [(os.path.basename(f), *predict_file(f)[:2]) for f in files]
    df = pd.DataFrame(res, columns=["filename", "prediksi", "confidence"])
    if os.path.exists("test_raw_labels.csv") and os.path.isdir(t):
        df = df.merge(pd.read_csv("test_raw_labels.csv"), on="filename")
        print("Akurasi test_raw:", (df.prediksi == df.label).mean().round(4))
    df.to_csv("hasil_prediksi.csv", index=False); print(df.head(10).to_string(index=False))
