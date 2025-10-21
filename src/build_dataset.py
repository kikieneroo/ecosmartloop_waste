"""
build_dataset.py
----------------
Merge and map multiple Kaggle waste datasets into a unified
4-bin dataset: compost, landfill, recycle, unknown.

- Resizes all images to 224x224
- Writes metadata.csv (provenance log)
- Writes labels.json (class index → name)
"""

import os, csv, json
from pathlib import Path
from PIL import Image
from tqdm import tqdm

TARGET_BINS = ["compost", "landfill", "recycle", "unknown"]
OUT_DIR = Path("data/4bin_raw")
META_CSV = OUT_DIR / "metadata.csv"
IMG_SIZE = (224, 224)

# (source_dataset, class_folder) -> target bin
MAPPING = {
    ("kaggle_org_vs_recycle", "organic"): "compost",
    ("kaggle_org_vs_recycle", "recyclable"): "recycle",
    ("kaggle_recycle_vs_landfill", "recyclable"): "recycle",
    ("kaggle_recycle_vs_landfill", "household-waste"): "landfill",
    ("kaggle_garbage12", "biological"): "compost",
    ("kaggle_garbage12", "cardboard"): "recycle",
    ("kaggle_garbage12", "paper"): "recycle",
    ("kaggle_garbage12", "plastic"): "recycle",
    ("kaggle_garbage12", "metal"): "recycle",
    ("kaggle_garbage12", "brown-glass"): "recycle",
    ("kaggle_garbage12", "green-glass"): "recycle",
    ("kaggle_garbage12", "white-glass"): "recycle",
    ("kaggle_garbage12", "trash"): "landfill",
    ("kaggle_garbage12", "battery"): "unknown",
    ("kaggle_garbage12", "clothes"): "unknown",
    ("kaggle_garbage12", "shoes"): "unknown",
    ("trashnet", "cardboard"): "recycle",
    ("trashnet", "glass"): "recycle",
    ("trashnet", "metal"): "recycle",
    ("trashnet", "paper"): "recycle",
    ("trashnet", "plastic"): "recycle",
    ("trashnet", "trash"): "landfill",
}

SOURCES = {
    "kaggle_org_vs_recycle": Path("data/raw/kaggle_org_vs_recycle"),
    "kaggle_recycle_vs_landfill": Path("data/raw/kaggle_recycle_vs_landfill"),
    "kaggle_garbage12": Path("data/raw/kaggle_garbage12"),
    "trashnet": Path("data/raw/trashnet"),
}

def ensure_dirs():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for b in TARGET_BINS:
        (OUT_DIR / b).mkdir(parents=True, exist_ok=True)

def is_image(p: Path):
    return p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

def find_class_dirs(root: Path):
    out = []
    for d in root.rglob("*"):
        if d.is_dir():
            imgs = [p for p in d.glob("*") if p.is_file() and is_image(p)]
            if len(imgs) >= 5:
                out.append((d, d.name))
    return out

def main():
    ensure_dirs()
    rows = []
    for src_name, root in SOURCES.items():
        if not root.exists():
            continue
        class_dirs = find_class_dirs(root)
        for class_dir, class_name in class_dirs:
            key = (src_name, class_name)
            if key not in MAPPING:
                continue
            target_bin = MAPPING[key]
            for img_path in tqdm(list(class_dir.glob("*")), desc=f"{src_name}/{class_name}"):
                if not img_path.is_file() or not is_image(img_path):
                    continue
                rel_name = f"{src_name}__{class_name}__{img_path.name}"
                out_path = OUT_DIR / target_bin / rel_name
                try:
                    with Image.open(img_path) as im:
                        im = im.convert("RGB").resize(IMG_SIZE)
                        im.save(out_path, format="JPEG", quality=90)
                    rows.append([str(out_path.relative_to(OUT_DIR)), src_name, class_name, target_bin])
                except Exception:
                    continue

    with open(META_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_path","source_dataset","source_class","mapped_bin"])
        w.writerows(rows)

    labels = {str(i): name for i, name in enumerate(TARGET_BINS)}
    (OUT_DIR / "labels.json").write_text(json.dumps(labels, indent=2))

    print(f"✅ Merged {len(rows)} images into {OUT_DIR}")
    print(f"✅ Metadata: {META_CSV}")
    print(f"✅ Labels: {OUT_DIR / 'labels.json'}")

if __name__ == "__main__":
    main()
