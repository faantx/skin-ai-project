"""Download real clinical skin images from HuggingFace Parquet files into dataset_real/."""
import io
import json
import os
import tempfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
import pyarrow.parquet as pq
from PIL import Image

OUT_DIR = "dataset_real"
MAX_TRAIN_VAL = 220
VAL_COUNT = 40
MAX_TEST = 60

# (target_class, hf_dataset, label_id)
DERMNET_CLASSES = {
    0: "acne",
    5: "eczema",
    11: "melanoma",
    14: "psoriasis",
}


def get_parquet_urls(dataset: str, split: str) -> list[str]:
    u = f"https://huggingface.co/api/datasets/{dataset}/parquet/default/{split}"
    return json.loads(urllib.request.urlopen(u, timeout=20).read())


def download_parquet(url: str, dest: str):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return
    print(f"  Downloading {os.path.basename(dest)}...")
    urllib.request.urlretrieve(url, dest)


def save_img_bytes(raw: bytes, out_path: str):
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.save(out_path, format="JPEG", quality=92)


def hf_path_to_url(hf_path: str) -> str:
    rest = hf_path[len("hf://datasets/"):]
    repo, rest2 = rest.split("@", 1)
    rev, subpath = rest2.split("/", 1)
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(subpath)}"


def extract_from_parquets(urls: list[str], cache_prefix: str, label_map: dict[int, str], limit_per_cls: int, split_mode: str):
    counts = {cls: 0 for cls in label_map.values()}
    tmp_dir = os.path.join(tempfile.gettempdir(), "skin_hf_cache")
    os.makedirs(tmp_dir, exist_ok=True)

    for i, url in enumerate(urls):
        if all(c >= limit_per_cls for c in counts.values()):
            break
        local_pq = os.path.join(tmp_dir, f"{cache_prefix}_{i}.parquet")
        download_parquet(url, local_pq)
        table = pq.read_table(local_pq, columns=["image", "label"])
        labels = table["label"].to_pylist()
        images = table["image"].to_pylist()
        for lbl, img_obj in zip(labels, images):
            if lbl not in label_map:
                continue
            cls = label_map[lbl]
            if counts[cls] >= limit_per_cls:
                continue
            idx = counts[cls]
            if split_mode == "train_val":
                sp = "val" if idx < VAL_COUNT else "train"
            else:
                sp = "test"
            out_dir = os.path.join(OUT_DIR, sp, cls)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"{cls}_{idx:04d}.jpg")
            if not os.path.exists(out_path):
                raw = img_obj.get("bytes") if isinstance(img_obj, dict) else img_obj
                if raw is None and isinstance(img_obj, dict) and img_obj.get("path", "").startswith("hf://datasets/"):
                    url_img = hf_path_to_url(img_obj["path"])
                    try:
                        raw = urllib.request.urlopen(url_img, timeout=15).read()
                    except Exception:
                        continue
                try:
                    save_img_bytes(raw, out_path)
                except Exception:
                    continue
            counts[cls] += 1
    return counts


def main():
    print("Extracting DermNet (acne, eczema, melanoma, psoriasis)...")
    c1 = extract_from_parquets(get_parquet_urls("exper1ment/dermnet", "train"), "dermnet_tr", DERMNET_CLASSES, MAX_TRAIN_VAL, "train_val")
    print("  train+val:", c1)
    c2 = extract_from_parquets(get_parquet_urls("exper1ment/dermnet", "test"), "dermnet_te", DERMNET_CLASSES, MAX_TEST, "test")
    print("  test:", c2)

    print("Extracting Normal skin...")
    c3 = extract_from_parquets(get_parquet_urls("Neperl/skin-disease-acne-rosacea-normal", "train"), "normal_tr", {1: "normal"}, MAX_TRAIN_VAL, "train_val")
    print("  train+val:", c3)
    c4 = extract_from_parquets(get_parquet_urls("Neperl/skin-disease-acne-rosacea-normal", "test"), "normal_te", {1: "normal"}, MAX_TEST, "test")
    print("  test:", c4)


if __name__ == "__main__":
    main()
