"""Train lightweight Depthwise-Separable CNN (CPU-friendly) and export FP32 + INT8 quantized ONNX."""
import glob
import json
import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from onnxruntime.quantization import quantize_dynamic, QuantType

IMG = 224
BS = 32
EPOCHS = 10
LR = 2e-3
SEED = 42
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

torch.manual_seed(SEED)
np.random.seed(SEED)


class SkinDataset(Dataset):
    def __init__(self, split: str, classes: list[str], augment: bool = False):
        self.samples = []
        self.augment = augment
        for idx, cls in enumerate(classes):
            for p in sorted(glob.glob(f"dataset/{split}/{cls}/*")):
                self.samples.append((p, idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        img = Image.open(p).convert("RGB").resize((IMG, IMG), Image.BILINEAR)
        arr = np.asarray(img, np.float32) / 255.0
        if self.augment:
            if np.random.rand() < 0.5:
                arr = arr[:, ::-1, :].copy()
            if np.random.rand() < 0.5:
                arr = arr[::-1, :, :].copy()
        arr = ((arr - MEAN) / STD).transpose(2, 0, 1).astype(np.float32)
        return torch.from_numpy(arr), y


class DWBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_in, 3, stride=stride, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.ReLU6(inplace=True),
            nn.Conv2d(c_in, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU6(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class SkinCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU6(inplace=True),
            DWBlock(16, 32, stride=2),
            DWBlock(32, 64, stride=2),
            DWBlock(64, 128, stride=2),
            DWBlock(128, 192, stride=2),
            DWBlock(192, 256, stride=1),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU6(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def eval_split(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            pred = model(x).argmax(1)
            correct += int((pred == y).sum())
            total += len(y)
    return correct / max(total, 1)


def main():
    os.makedirs("models", exist_ok=True)
    classes = sorted([d for d in os.listdir("dataset/train") if os.path.isdir(f"dataset/train/{d}")])
    with open("classes.json", "w") as f:
        json.dump(classes, f)

    ds_tr = SkinDataset("train", classes, augment=True)
    ds_va = SkinDataset("val", classes, augment=False)
    ds_te = SkinDataset("test", classes, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=BS, shuffle=True)
    dl_va = DataLoader(ds_va, batch_size=BS)
    dl_te = DataLoader(ds_te, batch_size=BS)

    model = SkinCNN(len(classes))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    crit = nn.CrossEntropyLoss()

    best_acc, best_state = -1.0, None
    for ep in range(1, EPOCHS + 1):
        model.train()
        for x, y in dl_tr:
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
        sch.step()
        val_acc = eval_split(model, dl_va)
        print(f"ep {ep:02d}/{EPOCHS} | val_acc={val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    test_acc = eval_split(model, dl_te)
    print(f"Test acc (PyTorch FP32): {test_acc:.4f}")

    model.eval().cpu()
    fp32_path = "models/skin_model_fp32.onnx"
    int8_path = "models/skin_model.onnx"
    dummy = torch.randn(1, 3, IMG, IMG)
    torch.onnx.export(
        model,
        dummy,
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
