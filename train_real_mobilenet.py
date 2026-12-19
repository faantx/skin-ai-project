"""Transfer-learning MobileNetV2 on dataset_real/ and export FP32 + INT8 quantized ONNX."""
import json
import os
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report
from onnxruntime.quantization import quantize_dynamic, QuantType

DATA_DIR = "dataset_real"
IMG = 224
BS = 32
EPOCHS_HEAD = 4
EPOCHS_FT = 6
LR = 1e-3
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


def main():
    os.makedirs("models", exist_ok=True)
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_tr = transforms.Compose([
        transforms.RandomResizedCrop(IMG, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(0.15, 0.15, 0.15, 0.02),
        transforms.RandomRotation(20),
        transforms.ToTensor(),
        norm,
    ])
    tf_ev = transforms.Compose([
        transforms.Resize((IMG, IMG)),
        transforms.ToTensor(),
        norm,
    ])

    ds = {s: datasets.ImageFolder(os.path.join(DATA_DIR, s), tf_tr if s == "train" else tf_ev) for s in ["train", "val", "test"]}
    dl = {s: torch.utils.data.DataLoader(ds[s], batch_size=BS, shuffle=(s == "train"), num_workers=0) for s in ds}
    classes = ds["train"].classes
    with open("classes.json", "w") as f:
        json.dump(classes, f)
    with open("models/classes.json", "w") as f:
        json.dump(classes, f)

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.last_channel, len(classes)))
    crit = nn.CrossEntropyLoss()

    @torch.no_grad()
    def evaluate(split: str):
        model.eval()
        P, Y = [], []
        for x, y in dl[split]:
            P += model(x).argmax(1).tolist()
            Y += y.tolist()
        return float(np.mean(np.array(P) == np.array(Y))), Y, P

    best_acc, best_state = -1.0, None

    def run_phase(epochs: int, params, lr: float, tag: str):
        nonlocal best_acc, best_state
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for ep in range(1, epochs + 1):
            model.train()
            for x, y in dl["train"]:
                opt.zero_grad()
                crit(model(x), y).backward()
                opt.step()
            sch.step()
            val_acc = evaluate("val")[0]
            print(f"[{tag}] ep {ep:02d}/{epochs} | val_acc={val_acc:.4f}", flush=True)
            if val_acc > best_acc:
                best_acc = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    for p in model.features.parameters():
        p.requires_grad = False
    run_phase(EPOCHS_HEAD, model.classifier.parameters(), LR, "head")

    for p in model.features.parameters():
        p.requires_grad = True
    run_phase(EPOCHS_FT, model.parameters(), LR / 15, "finetune")

    model.load_state_dict(best_state)
    test_acc, Y, P = evaluate("test")
    print(f"\nTEST acc (PyTorch FP32): {test_acc:.4f}")
    print(classification_report(Y, P, target_names=classes, digits=4))

    model.eval().cpu()
    fp32_path = "models/skin_model_fp32.onnx"
    int8_path = "models/skin_model.onnx"
    torch.onnx.export(
        model,
        torch.randn(1, 3, IMG, IMG),
        fp32_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=13,
        dynamo=False,
    )
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QUInt8)

    fp32_kb = os.path.getsize(fp32_path) / 1024
    int8_kb = os.path.getsize(int8_path) / 1024
    print(f"Saved {fp32_path} ({fp32_kb:.1f} KB) -> {int8_path} ({int8_kb:.1f} KB, -{100*(1-int8_kb/fp32_kb):.1f}%)")


if __name__ == "__main__":
    main()
