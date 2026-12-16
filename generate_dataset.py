"""Generator dataset SINTETIS lesi kulit (untuk uji pipeline, BUKAN data medis asli).
Struktur output:
  dataset/train/<kelas>/*.png
  dataset/val/<kelas>/*.png
  dataset/test/<kelas>/*.png        (berlabel, untuk evaluasi)
  test_raw/img_0001.png ...         (data mentah tanpa label) + test_raw_labels.csv (kunci jawaban)
"""
import numpy as np, os, csv, sys
from PIL import Image, ImageFilter
from scipy import ndimage as ndi

CLASSES = ["normal", "acne", "eczema", "psoriasis", "melanoma"]
S = 128
rng = np.random.default_rng(42)

def skin_base():
    tone = np.array([rng.integers(150, 235), rng.integers(110, 190), rng.integers(80, 160)], float)
    img = np.ones((S, S, 3)) * tone
    img += ndi.gaussian_filter(rng.normal(0, 14, (S, S)), 8)[..., None]   # variasi pencahayaan
    img += rng.normal(0, 4, (S, S, 3))                                      # tekstur pori
    return img

def yy_xx():
    return np.mgrid[0:S, 0:S]

def blob_mask(cx, cy, r, irregular=0.0):
    y, x = yy_xx()
    ang = np.arctan2(y - cy, x - cx)
    wob = 1 + irregular * (np.sin(3 * ang + rng.uniform(0, 6)) * .5 + np.sin(5 * ang + rng.uniform(0, 6)) * .3
                           + np.sin(7 * ang + rng.uniform(0, 6)) * .2)
    d = np.hypot(x - cx, y - cy) / (r * wob)
    return np.clip(1.5 - d, 0, 1)

def blend(img, mask, color, a=1.0):
    return img * (1 - mask[..., None] * a) + np.array(color, float) * mask[..., None] * a

def make(cls):
    img = skin_base()
    if cls == "acne":
        for _ in range(rng.integers(6, 20)):
            cx, cy = rng.integers(10, S - 10, 2); r = rng.uniform(2.5, 6)
            m = blob_mask(cx, cy, r)
            img = blend(img, ndi.gaussian_filter(m, 1.5) * 1.4, (200, 50, 50), .75)
            if rng.random() < .4:  # pustula (titik putih/kuning)
                img = blend(img, blob_mask(cx, cy, r * .35), (250, 240, 200), .9)
    elif cls == "eczema":
        for _ in range(rng.integers(1, 4)):
            m = blob_mask(rng.integers(25, S - 25), rng.integers(25, S - 25), rng.uniform(20, 38), .5)
            m = ndi.gaussian_filter(m, 4) * (0.7 + 0.5 * ndi.gaussian_filter(rng.random((S, S)), 1.2))
            img = blend(img, np.clip(m, 0, 1), (190, 75, 70), .65)
        img += rng.normal(0, 9, (S, S, 3)) * (img[..., 0:1] > 0) * .6        # kulit kasar
    elif cls == "psoriasis":
        for _ in range(rng.integers(1, 3)):
            cx, cy, r = rng.integers(30, S - 30), rng.integers(30, S - 30), rng.uniform(18, 32)
            m = blob_mask(cx, cy, r, .15)
            img = blend(img, m, (205, 70, 75), .85)
            scale = (rng.random((S, S)) > .55) * ndi.gaussian_filter(m, 1)
            img = blend(img, scale, (245, 245, 240), .85)                       # sisik perak
    elif cls == "melanoma":
        cx, cy, r = rng.integers(40, S - 40), rng.integers(40, S - 40), rng.uniform(14, 28)
        m = blob_mask(cx, cy, r, rng.uniform(.3, .6))
        mix = ndi.gaussian_filter(rng.random((S, S)), 3); mix = (mix - mix.min()) / (np.ptp(mix) + 1e-6)
        img = blend(img, m, (70, 40, 25), .95)
        img = blend(img, m * (mix > .6), (20, 12, 10), .9)                      # warna tidak merata
        img = blend(img, m * (mix < .25), (130, 70, 60), .7)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.6))

def build(n_train=250, n_val=50, n_test=50):
    for split, n in [("train", n_train), ("val", n_val), ("test", n_test)]:
        for c in CLASSES:
            d = f"dataset/{split}/{c}"; os.makedirs(d, exist_ok=True)
            for i in range(n):
                make(c).save(f"{d}/{c}_{i:04d}.png")
    # data mentah (tanpa label di nama file) untuk uji akhir
    os.makedirs("test_raw", exist_ok=True)
    rows, k = [], 0
    order = [c for c in CLASSES for _ in range(20)]; rng.shuffle(order)
    for c in order:
        k += 1; fn = f"img_{k:04d}.png"
        make(c).save(f"test_raw/{fn}"); rows.append((fn, c))
    with open("test_raw_labels.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["filename", "label"]); w.writerows(rows)

if __name__ == "__main__":
    build(); print("Dataset selesai dibuat.")
