"""Evaluasi lengkap Komponen 3: Metrik Model, Kompresi ONNX FP32 vs FP16, Latensi, RAM, dan Konsistensi Lintas Platform."""
import glob
import json
import os
import time
import numpy as np
import onnxruntime as ort
import psutil
from PIL import Image
from fastapi.testclient import TestClient
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

from app.engine import SkinEngine, IMG, MEAN, STD
from app.main import app


def load_test_samples(classes):
    base = "dataset_real/test" if os.path.exists("dataset_real/test") else "dataset/test"
    samples = []
    for idx, cls in enumerate(classes):
        for p in sorted(glob.glob(f"{base}/{cls}/*")):
            samples.append((p, cls, idx))
    return samples


def bench_onnx(onnx_path, samples, classes):
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    y_true, y_pred, times = [], [], []
    for p, _, idx in samples:
        img = Image.open(p).convert("RGB").resize((IMG, IMG), Image.BILINEAR)
        arr = np.asarray(img, np.float32) / 255.0
        arr = ((arr - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
        t0 = time.perf_counter()
        logits = sess.run(None, {inp: arr})[0][0]
        times.append((time.perf_counter() - t0) * 1000)
        y_true.append(idx)
        y_pred.append(int(np.argmax(logits)))
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "model_path": onnx_path,
        "size_kb": round(os.path.getsize(onnx_path) / 1024, 2),
        "accuracy": round(float(acc), 4),
        "precision_macro": round(float(prec), 4),
        "recall_macro": round(float(rec), 4),
        "f1_macro": round(float(f1), 4),
        "latency_mean_ms": round(float(np.mean(times)), 2),
        "latency_p95_ms": round(float(np.percentile(times, 95)), 2),
        "confusion_matrix": cm,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def main():
    proc = psutil.Process(os.getpid())
    ram_before = proc.memory_info().rss / (1024 * 1024)

    engine = SkinEngine()
    classes = engine.classes
    samples = load_test_samples(classes)

    print(f"=== Evaluasi Model ({len(samples)} sampel test, kelas: {classes}) ===")
    fp32_path = "models/skin_model_fp32.onnx"
    int8_path = "models/skin_model.onnx"
    report = {"classes": classes, "test_samples": len(samples)}

    if os.path.exists(fp32_path):
        fp32_res = bench_onnx(fp32_path, samples, classes)
        print(f"[ONNX FP32] size={fp32_res['size_kb']} KB | acc={fp32_res['accuracy']} | f1={fp32_res['f1_macro']} | lat={fp32_res['latency_mean_ms']} ms")
        report["onnx_fp32"] = {k: v for k, v in fp32_res.items() if k not in ("y_true", "y_pred")}

    if os.path.exists(int8_path):
        comp_res = bench_onnx(int8_path, samples, classes)
        print(f"[ONNX FP16] size={comp_res['size_kb']} KB | acc={comp_res['accuracy']} | f1={comp_res['f1_macro']} | lat={comp_res['latency_mean_ms']} ms")
        print("\nClassification Report (ONNX FP16):")
        print(classification_report(comp_res["y_true"], comp_res["y_pred"], target_names=classes, digits=4))
        print("Confusion Matrix (rows=true, cols=pred):")
        print(np.array(comp_res["confusion_matrix"]))
        report["onnx_fp16"] = {k: v for k, v in comp_res.items() if k not in ("y_true", "y_pred")}

    ram_after = proc.memory_info().rss / (1024 * 1024)
    report["system_ram_mb"] = {"before": round(ram_before, 2), "after": round(ram_after, 2), "delta": round(ram_after - ram_before, 2)}
    print(f"\n=== Penggunaan RAM ===\nRSS sebelum: {ram_before:.2f} MB | sesudah: {ram_after:.2f} MB")

    # Uji konsistensi lintas platform: Desktop CLI (SkinEngine) vs Web/REST API (/predict)
    client = TestClient(app)
    check_samples = samples[:25]
    matches = 0
    max_prob_diff = 0.0
    for p, _, _ in check_samples:
        with open(p, "rb") as f:
            raw = f.read()
        cli_res = engine.predict(raw)
        api_res = client.post("/predict", files={"file": (os.path.basename(p), raw, "image/png")}).json()
        if cli_res["prediction"] == api_res["prediction"]:
            matches += 1
        diff = abs(cli_res["confidence"] - api_res["confidence"])
        max_prob_diff = max(max_prob_diff, diff)

    consistency = round(matches / len(check_samples), 4)
    report["cross_platform_consistency"] = {
        "platforms": ["Desktop CLI (SkinEngine)", "Web / REST API (/predict)"],
        "checked_samples": len(check_samples),
        "exact_matches": matches,
        "consistency_rate": consistency,
        "max_confidence_diff": round(max_prob_diff, 6),
    }
    print(f"\n=== Konsistensi Lintas Platform ===\nMatch: {matches}/{len(check_samples)} ({consistency*100:.1f}%), max_conf_diff={max_prob_diff:.6f}")

    with open("evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved evaluation_report.json")


if __name__ == "__main__":
    main()
