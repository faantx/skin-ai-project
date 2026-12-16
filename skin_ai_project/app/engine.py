"""Inference engine: pakai ONNX (CNN) jika models/skin_model.onnx ada, jika tidak fallback ke RandomForest baseline."""
import io, json, os, sys, time
import numpy as np
from PIL import Image, ImageOps

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
MODELS = os.path.join(ROOT, "models")
ONNX_PATH = os.path.join(MODELS, "skin_model.onnx")
RF_PATH = os.path.join(MODELS, "skin_rf.joblib")
IMG = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)


class SkinEngine:
    def __init__(self):
        cls_file = os.path.join(MODELS, "classes.json")
        self.classes = json.load(open(cls_file))
        if os.path.exists(ONNX_PATH):
            import onnxruntime as ort
            self.backend = "onnx-cnn"
            self.sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
            self.inp = self.sess.get_inputs()[0].name
            # urutan kelas ImageFolder (alfabet) disimpan oleh train_mobilenet.py di classes.json di root
            alt = os.path.join(ROOT, "classes.json")
            if os.path.exists(alt): self.classes = json.load(open(alt))
        elif os.path.exists(RF_PATH):
            import joblib
            self.backend = "sklearn-rf"
            self.rf = joblib.load(RF_PATH)
        else:
            raise RuntimeError("Model tidak ditemukan di folder models/")

    @staticmethod
    def load_image(data: bytes) -> Image.Image:
        img = Image.open(io.BytesIO(data)); img = ImageOps.exif_transpose(img)  # foto HP sering terputar
        return img.convert("RGB")

    def predict(self, data: bytes) -> dict:
        img = self.load_image(data); t0 = time.perf_counter()
        if self.backend == "onnx-cnn":
            a = np.asarray(img.resize((IMG, IMG), Image.BILINEAR), np.float32) / 255.0
            a = ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
            logits = self.sess.run(None, {self.inp: a})[0][0]
            e = np.exp(logits - logits.max()); probs = e / e.sum()
        else:
            import cv2
            from train_baseline import features_bgr
            bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
            probs = self.rf.predict_proba([features_bgr(bgr)])[0]
        ms = (time.perf_counter() - t0) * 1000
        order = np.argsort(-probs)
        top = int(order[0])
        return {
            "prediction": self.classes[top],
            "confidence": round(float(probs[top]), 4),
            "probabilities": {self.classes[i]: round(float(probs[i]), 4) for i in order},
            "low_confidence": bool(probs[top] < 0.6),
            "backend": self.backend,
            "inference_ms": round(ms, 1),
        }
