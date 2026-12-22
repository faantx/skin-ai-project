"""Build clean, deduplicated, zero-leakage 5-class dataset in dataset_real/ from local HF caches."""
import glob
import hashlib
import io
import os
import random
import shutil
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

OUT_DIR = "dataset_real"
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

TMP_CACHE = os.path.join(os.environ["TEMP"], "skin_hf_cache")
HF_HUB = os.path.join(os.environ["USERPROFILE"], ".cache", "huggingface", "hub")

VAL_TARGET = 100
TEST_TARGET = 100
MAX_TRAIN_PER_CLASS = 800


def compute_dhash(img: Image.Image) -> int:
    g = img.convert("L").resize((9, 8), Image.BILINEAR)
    arr = np.asarray(g, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    h = 0
    for bit in diff.flatten():
        h = (h << 1) | int(bit)
    return h


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def hf_path_to_url(hf_path: str) -> str:
    rest = hf_path[len("hf://datasets/"):]
    repo, rest2 = rest.split("@", 1)
    rev, subpath = rest2.split("/", 1)
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(subpath)}"


def fetch_raw(img_obj, cache_dir: str) -> bytes | None:
    if isinstance(img_obj, dict):
        raw = img_obj.get("bytes")
        if raw is not None:
            return raw
        p = img_obj.get("path", "")
        if p.startswith("hf://datasets/"):
            key = hashlib.md5(p.encode()).hexdigest() + ".bin"
            cached = os.path.join(cache_dir, key)
            if os.path.exists(cached):
                return open(cached, "rb").read()
            try:
                raw = urllib.request.urlopen(hf_path_to_url(p), timeout=15).read()
                with open(cached, "wb") as f:
                    f.write(raw)
                return raw
            except Exception:
                return None
    elif isinstance(img_obj, bytes):
        return img_obj
    return None


def validate_image(raw: bytes) -> tuple[bytes, int, str] | None:
    try:
        img = Image.open(io.BytesIO(raw))
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        if min(w, h) < 80 or max(w / h, h / w) > 3.0:
            return None
        dhash = compute_dhash(img)
        md5 = hashlib.md5(raw).hexdigest()
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=92)
        return buf.getvalue(), dhash, md5
    except Exception:
        return None


def collect_dermnet(parquet_name: str, split_hint: str) -> dict[str, list]:
    t = pq.read_table(os.path.join(TMP_CACHE, parquet_name), columns=["image", "label"])
    out = {c: [] for c in ["acne", "eczema", "melanoma", "psoriasis"]}
    for img_obj, lbl in zip(t["image"].to_pylist(), t["label"].to_pylist()):
        fn = (img_obj.get("path") or "").lower()
        raw = img_obj.get("bytes")
        if raw is None:
            continue
        if lbl == 0 and "acne" in fn and "histology" not in fn and "scar" not in fn:
            out["acne"].append((raw, f"dermnet_{split_hint}_{fn}"))
        elif lbl == 5 and ("eczema" in fn or "dyshidrosis" in fn) and not any(b in fn for b in ("vulva", "areola", "penis", "histology")):
            out["eczema"].append((raw, f"dermnet_{split_hint}_{fn}"))
        elif lbl == 11 and ("malignant-melanoma" in fn or "lentigo-maligna" in fn):
            out["melanoma"].append((raw, f"dermnet_{split_hint}_{fn}"))
        elif lbl == 14 and "psoriasis" in fn and not any(b in fn for b in ("nail", "penis", "anus", "histology", "treatment", "light", "inversus")):
            out["psoriasis"].append((raw, f"dermnet_{split_hint}_{fn}"))
    return out


def collect_neperl(parquet_name: str, url_cache: str, split_hint: str) -> dict[str, list]:
    t = pq.read_table(os.path.join(TMP_CACHE, parquet_name), columns=["image", "label"])
    jobs = []
    for img_obj, lbl in zip(t["image"].to_pylist(), t["label"].to_pylist()):
        if lbl in (0, 1):
            jobs.append((img_obj, lbl))

    def _resolve(item):
        img_obj, lbl = item
        raw = fetch_raw(img_obj, url_cache)
        if raw is None:
            return None
        cls = "acne" if lbl == 0 else "normal"
        return cls, raw, f"neperl_{split_hint}_{os.path.basename(img_obj.get('path',''))}"

    out = {"acne": [], "normal": []}
    with ThreadPoolExecutor(max_workers=16) as pool:
        for res in pool.map(_resolve, jobs):
            if res is not None:
                cls, raw, tag = res
                out[cls].append((raw, tag))
    return out


def collect_fitzpatrick() -> dict[str, list]:
    files = sorted(glob.glob(os.path.join(HF_HUB, "datasets--Layered-Labs--Fitzpatrick17k/snapshots/*/data/train-*.parquet")))
    out = {c: [] for c in ["acne", "eczema", "melanoma", "psoriasis"]}
    for fp in files:
        t = pq.read_table(fp, columns=["image", "label", "qc", "in_fitzpatrick17k_c"])
        for img_obj, lbl, qc, clean_c in zip(
            t["image"].to_pylist(), t["label"].to_pylist(), t["qc"].to_pylist(), t["in_fitzpatrick17k_c"].to_pylist()
        ):
            if not clean_c or qc in ("3 Wrongly labelled", "4 Other"):
                continue
            raw = img_obj.get("bytes")
            if raw is None:
                continue
            if lbl in ("acne", "acne vulgaris"):
                out["acne"].append((raw, f"fitz_{lbl}"))
            elif lbl in ("eczema", "dyshidrotic eczema"):
                out["eczema"].append((raw, f"fitz_{lbl}"))
            elif lbl in ("melanoma", "malignant melanoma", "superficial spreading melanoma ssm"):
                out["melanoma"].append((raw, f"fitz_{lbl}"))
            elif lbl in ("psoriasis", "pustular psoriasis"):
                out["psoriasis"].append((raw, f"fitz_{lbl}"))
    return out


def collect_ahmed_melanoma(pattern: str, split_hint: str) -> list:
    files = sorted(glob.glob(os.path.join(HF_HUB, f"datasets--ahmed-ai--skin-lesions-classification-dataset/snapshots/*/data/{pattern}")))
    out = []
    for fp in files:
        t = pq.read_table(fp, columns=["image", "label"])
        for img_obj, lbl in zip(t["image"].to_pylist(), t["label"].to_pylist()):
            if lbl != 10:
                continue
            raw = img_obj.get("bytes")
            if raw is None:
                continue
            try:
                arr = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB").resize((64, 64)))
                corners = [arr[2, 2].mean(), arr[2, -3].mean(), arr[-3, 2].mean(), arr[-3, -3].mean()]
                if np.mean(corners) > 35:
                    out.append((raw, f"ahmed_{split_hint}"))
            except Exception:
                continue
    return out


def dedup_and_add(items: list[tuple[bytes, str]], seen_md5: set, seen_dhash: list[int]) -> list[bytes]:
    kept = []
    for raw, _tag in items:
        res = validate_image(raw)
        if res is None:
            continue
        jpg_bytes, dh, md5 = res
        if md5 in seen_md5:
            continue
        if any(hamming(dh, prev) <= 3 for prev in seen_dhash):
            continue
        seen_md5.add(md5)
        seen_dhash.append(dh)
        kept.append(jpg_bytes)
    return kept


def main():
    url_cache = os.path.join(TMP_CACHE, "neperl_raw_cache")
    os.makedirs(url_cache, exist_ok=True)

    print("1/4 Reading DermNet train & test...")
    dn_tr0 = collect_dermnet("dermnet_tr_0.parquet", "tr")
    dn_tr1 = collect_dermnet("dermnet_tr_1.parquet", "tr")
    dn_te = collect_dermnet("dermnet_te_0.parquet", "te")

    print("2/4 Reading Neperl train & test (acne + normal)...")
    np_tr = collect_neperl("normal_tr_0.parquet", url_cache, "tr")
    np_te = collect_neperl("normal_te_0.parquet", url_cache, "te")

    print("3/4 Reading Fitzpatrick17k-C...")
    fitz = collect_fitzpatrick()

    print("4/4 Reading ahmed-ai non-vignette Melanoma...")
    ah_tr = collect_ahmed_melanoma("train-00020*.parquet", "tr")
    ah_va = collect_ahmed_melanoma("validation-00002*.parquet", "va")
    ah_te = collect_ahmed_melanoma("test-00002*.parquet", "te")

    raw_pools = {
        "acne": {
            "test": dn_te["acne"] + np_te["acne"],
            "pool": dn_tr0["acne"] + np_tr["acne"] + fitz["acne"],
        },
        "eczema": {
            "test": dn_te["eczema"],
            "pool": dn_tr0["eczema"] + fitz["eczema"],
        },
        "melanoma": {
            "test": dn_te["melanoma"] + ah_te,
            "pool": dn_tr1["melanoma"] + fitz["melanoma"] + ah_tr + ah_va,
        },
        "psoriasis": {
            "test": dn_te["psoriasis"],
            "pool": dn_tr1["psoriasis"] + fitz["psoriasis"],
        },
        "normal": {
            "test": np_te["normal"],
            "pool": np_tr["normal"],
        },
    }

    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)

    for cls, splits in raw_pools.items():
        seen_md5 = set()
        seen_dhash = []

        # Process test split first so duplicates never leak into train/val
        random.shuffle(splits["test"])
        random.shuffle(splits["pool"])

        test_imgs = dedup_and_add(splits["test"], seen_md5, seen_dhash)
        pool_imgs = dedup_and_add(splits["pool"], seen_md5, seen_dhash)

        if len(test_imgs) < TEST_TARGET:
            need = TEST_TARGET - len(test_imgs)
            test_imgs.extend(pool_imgs[:need])
            pool_imgs = pool_imgs[need:]
        elif len(test_imgs) > TEST_TARGET:
            test_imgs = test_imgs[:TEST_TARGET]

        val_imgs = pool_imgs[:VAL_TARGET]
        train_imgs = pool_imgs[VAL_TARGET : VAL_TARGET + MAX_TRAIN_PER_CLASS]

        for sp_name, img_list in [("train", train_imgs), ("val", val_imgs), ("test", test_imgs)]:
            d = os.path.join(OUT_DIR, sp_name, cls)
            os.makedirs(d, exist_ok=True)
            for idx, b in enumerate(img_list):
                with open(os.path.join(d, f"{cls}_{idx:04d}.jpg"), "wb") as f:
                    f.write(b)

        print(f"  {cls:10s} -> train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)}")


if __name__ == "__main__":
    main()
