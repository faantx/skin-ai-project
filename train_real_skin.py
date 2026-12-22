"""Train EfficientNet-B0 on clean dataset_real/ and export optimized ONNX (FP32 + Static QDQ INT8)."""
import glob
import json
import os
import time
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import datasets, models, transforms
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers import float16

DATA_DIR = "dataset_real"
IMG = 224
BS = 32
EPOCHS_HEAD = 3
EPOCHS_MID = 5
EPOCHS_FT = 2
LR_HEAD = 2e-3
LR_MID = 3e-4
LR_FT = 8e-5
SEED = 42
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

torch.manual_seed(SEED)
np.random.seed(SEED)


def preprocess_center_crop(img: Image.Image) -> np.ndarray:
    w, h = img.size
    scale = 256.0 / min(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    img = img.resize((nw, nh), Image.BILINEAR)
    left = (nw - IMG) // 2
    top = (nh - IMG) // 2
    img = img.crop((left, top, left + IMG, top + IMG))
    a = np.asarray(img, np.float32) / 255.0
    return ((a - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


class RealCalibReader(CalibrationDataReader):
    def __init__(self, image_paths: list[str], input_name: str):
        self.input_name = input_name
        self.items = []
        for p in image_paths:
            img = Image.open(p).convert("RGB")
            self.items.append({self.input_name: preprocess_center_crop(img)})
        self.it = iter(self.items)

    def get_next(self):
        return next(self.it, None)


def eval_onnx(onnx_path: str, classes: list[str]) -> tuple[float, list[int], list[int]]:
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].name
    y_true, y_pred = [], []
    for idx, cls in enumerate(classes):
        for p in sorted(glob.glob(f"{DATA_DIR}/test/{cls}/*")):
            arr = preprocess_center_crop(Image.open(p).convert("RGB"))
            logits = sess.run(None, {inp: arr})[0][0]
            y_true.append(idx)
            y_pred.append(int(np.argmax(logits)))
    return float(np.mean(np.array(y_true) == np.array(y_pred))), y_true, y_pred


def main():
    os.makedirs("models", exist_ok=True)
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_tr = transforms.Compose([
        transforms.RandomResizedCrop(IMG, scale=(0.6, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.03),
        transforms.ToTensor(),
        norm,
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12)),
    ])
    tf_ev = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG),
        transforms.ToTensor(),
        norm,
    ])

    ds = {s: datasets.ImageFolder(os.path.join(DATA_DIR, s), tf_tr if s == "train" else tf_ev) for s in ["train", "val", "test"]}
    dl = {s: torch.utils.data.DataLoader(ds[s], batch_size=BS, shuffle=(s == "train"), num_workers=0) for s in ds}
    classes = ds["train"].classes
    for p in ("classes.json", "models/classes.json"):
        with open(p, "w") as f:
            json.dump(classes, f)

    counts = np.bincount(ds["train"].targets)
    weights = counts.sum() / (len(counts) * counts)
    weights = weights / weights.mean()
    crit = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32), label_smoothing=0.05)

    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    in_feat = model.classifier[1].in_features
    model.classifier = nn.Sequential(nn.Dropout(0.35), nn.Linear(in_feat, len(classes)))

    @torch.no_grad()
    def evaluate(split: str):
        model.eval()
        P, Y = [], []
        for x, y in dl[split]:
            P += model(x).argmax(1).tolist()
            Y += y.tolist()
        return float(np.mean(np.array(P) == np.array(Y))), Y, P

    best_acc, best_state = -1.0, None
    total_batches = len(dl["train"])

    def run_phase(epochs: int, params, lr: float, tag: str):
        nonlocal best_acc, best_state
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            running_loss = 0.0
            for bi, (x, y) in enumerate(dl["train"], 1):
                opt.zero_grad()
                loss = crit(model(x), y)
                loss.backward()
                opt.step()
                running_loss += float(loss.item())
                if bi % 35 == 0 or bi == total_batches:
                    print(f"  [{tag}] ep {ep}/{epochs} batch {bi}/{total_batches} loss={running_loss/bi:.4f}", flush=True)
            sch.step()
            val_acc, _, _ = evaluate("val")
            dt = time.perf_counter() - t0
            print(f"[{tag}] ep {ep:02d}/{epochs} | val_acc={val_acc:.4f} | {dt:.1f}s", flush=True)
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                torch.save(best_state, "models/best_efficientnet.pt")

    # Phase 1: Train classifier head
    for p in model.features.parameters():
        p.requires_grad = False
    run_phase(EPOCHS_HEAD, model.classifier.parameters(), LR_HEAD, "head")

    # Phase 2: Fine-tune mid+high features (freeze early stem features[:3] for speed & generalization)
    for idx, mod in enumerate(model.features):
        req = idx >= 3
        for p in mod.parameters():
            p.requires_grad = req
    run_phase(EPOCHS_MID, [p for p in model.parameters() if p.requires_grad], LR_MID, "mid")

    # Phase 3: Gentle full fine-tune
    for p in model.parameters():
        p.requires_grad = True
    run_phase(EPOCHS_FT, model.parameters(), LR_FT, "full")

    model.load_state_dict(best_state)
    test_acc, Y, P = evaluate("test")
    print(f"\nTEST acc (PyTorch FP32): {test_acc:.4f}", flush=True)
    print(classification_report(Y, P, target_names=classes, digits=4), flush=True)
    print("Confusion Matrix:\n", confusion_matrix(Y, P), flush=True)

    # Export ONNX FP32 + pre-process
    model.eval().cpu()
    raw_fp32 = "models/skin_model_raw.onnx"
    fp32_path = "models/skin_model_fp32.onnx"
    qdq_path = "models/skin_model_int8.onnx"
    fp16_path = "models/skin_model_fp16.onnx"
    final_path = "models/skin_model.onnx"

    torch.onnx.export(
        model,
        torch.randn(1, 3, IMG, IMG),
        raw_fp32,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
        dynamo=False,
    )
    quant_pre_process(raw_fp32, fp32_path)
    if os.path.exists(raw_fp32):
        os.remove(raw_fp32)

    # Static INT8 QDQ quantization with real validation calibration images
    calib_paths = []
    for cls in classes:
        calib_paths.extend(sorted(glob.glob(f"{DATA_DIR}/val/{cls}/*"))[:30])
    quantize_static(
        fp32_path,
        qdq_path,
        RealCalibReader(calib_paths, "image"),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )

    # Also build Float16 for comparison
    m_fp16 = float16.convert_float_to_float16(onnx.load(fp32_path), keep_io_types=True)
    onnx.save(m_fp16, fp16_path)

    acc_fp32, _, _ = eval_onnx(fp32_path, classes)
    acc_qdq, y_t, y_q = eval_onnx(qdq_path, classes)
    acc_fp16, _, _ = eval_onnx(fp16_path, classes)

    print(f"\nONNX FP32: acc={acc_fp32:.4f}, size={os.path.getsize(fp32_path)/1024:.1f} KB")
    print(f"ONNX INT8 QDQ: acc={acc_qdq:.4f}, size={os.path.getsize(qdq_path)/1024:.1f} KB")
    print(f"ONNX FP16: acc={acc_fp16:.4f}, size={os.path.getsize(fp16_path)/1024:.1f} KB")

    # Select QDQ INT8 if accuracy drop <= 1.5%, else Float16
    if acc_fp32 - acc_qdq <= 0.015:
        import shutil
        shutil.copy2(qdq_path, final_path)
        print("Selected INT8 QDQ -> models/skin_model.onnx")
        print(classification_report(y_t, y_q, target_names=classes, digits=4))
    else:
        import shutil
        shutil.copy2(fp16_path, final_path)
        print("Selected FP16 (preserved accuracy) -> models/skin_model.onnx")


if __name__ == "__main__":
    main()
