"""Training CNN (MobileNetV2 transfer learning) + export ONNX & TFLite. Jalankan di Google Colab (GPU) / PC dengan PyTorch.
  pip install torch torchvision onnx onnxruntime tensorflow onnx2tf   (TFLite opsional)
Struktur data: dataset/{train,val,test}/<kelas>/*.jpg  -> bisa diganti dataset asli (HAM10000, ISIC, DermNet, dll)
"""
import torch, torch.nn as nn, numpy as np, json
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report

DEV = "cuda" if torch.cuda.is_available() else "cpu"
IMG, BS, EPOCHS_HEAD, EPOCHS_FT, LR = 224, 32, 5, 10, 1e-3     # <- hyperparameter untuk tuning
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_tr = transforms.Compose([transforms.RandomResizedCrop(IMG, (0.7, 1)), transforms.RandomHorizontalFlip(),
                            transforms.RandomVerticalFlip(), transforms.ColorJitter(.2, .2, .2, .02),
                            transforms.RandomRotation(25), transforms.ToTensor(), norm])
tf_ev = transforms.Compose([transforms.Resize((IMG, IMG)), transforms.ToTensor(), norm])
ds = {s: datasets.ImageFolder(f"dataset/{s}", tf_tr if s == "train" else tf_ev) for s in ["train", "val", "test"]}
dl = {s: torch.utils.data.DataLoader(ds[s], BS, shuffle=(s == "train"), num_workers=2) for s in ds}
classes = ds["train"].classes; json.dump(classes, open("classes.json", "w"))

model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
model.classifier = nn.Sequential(nn.Dropout(.3), nn.Linear(model.last_channel, len(classes)))
model.to(DEV)
# class weight untuk dataset tidak seimbang (umum di data kulit)
cnt = np.bincount(ds["train"].targets); w = torch.tensor(cnt.sum() / (len(cnt) * cnt), dtype=torch.float32).to(DEV)
crit = nn.CrossEntropyLoss(weight=w)

def run(epochs, params, lr):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs); best = 0
    for ep in range(epochs):
        model.train()
        for x, y in dl["train"]:
            x, y = x.to(DEV), y.to(DEV); opt.zero_grad(); crit(model(x), y).backward(); opt.step()
        sch.step(); acc = evaluate("val")[0]; print(f"ep{ep+1} val_acc={acc:.4f}")
        if acc > best: best = acc; torch.save(model.state_dict(), "best.pt")

@torch.no_grad()
def evaluate(split):
    model.eval(); P, Y = [], []
    for x, y in dl[split]: P += model(x.to(DEV)).argmax(1).cpu().tolist(); Y += y.tolist()
    return float(np.mean(np.array(P) == np.array(Y))), Y, P

# Fase 1: latih head saja -> Fase 2: fine-tune semua layer (LR kecil)
for p in model.features.parameters(): p.requires_grad = False
run(EPOCHS_HEAD, model.classifier.parameters(), LR)
for p in model.features.parameters(): p.requires_grad = True
run(EPOCHS_FT, model.parameters(), LR / 20)

model.load_state_dict(torch.load("best.pt")); acc, Y, P = evaluate("test")
print("TEST acc:", acc); print(classification_report(Y, P, target_names=classes, digits=3))

# ---- Konversi ONNX ----
model.eval().cpu()
torch.onnx.export(model, torch.randn(1, 3, IMG, IMG), "skin_model.onnx", input_names=["image"], output_names=["logits"],
                  dynamic_axes={"image": {0: "batch"}}, opset_version=13)
print("Saved skin_model.onnx")
# ---- Konversi TFLite (opsional): ONNX -> TF SavedModel -> TFLite ----
#   pip install onnx2tf ; lalu di terminal:
#   onnx2tf -i skin_model.onnx -o tf_model -oiqt     # hasil: tf_model/skin_model_float16.tflite, dll.
