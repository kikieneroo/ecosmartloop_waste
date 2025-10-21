"""
split_dataset.py
----------------
Split the merged 4-bin dataset into train/val/test folders
with proportions 70/15/15.
"""

import os, random, shutil
from pathlib import Path

SRC = Path("data/4bin_raw")
DST = Path("data/4bin_split")
BINS = ["compost", "landfill", "recycle", "unknown"]
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}

def copy_split(files, dest_dir):
    for p in files:
        shutil.copy2(p, dest_dir / p.name)

def main():
    if DST.exists():
        shutil.rmtree(DST)
    for s in SPLITS:
        for b in BINS:
            (DST / s / b).mkdir(parents=True, exist_ok=True)

    for b in BINS:
        imgs = sorted((SRC / b).glob("*.*"))
        random.shuffle(imgs)
        n = len(imgs)
        n_train = int(n * SPLITS["train"])
        n_val = int(n * SPLITS["val"])
        train = imgs[:n_train]
        val = imgs[n_train:n_train+n_val]
        test = imgs[n_train+n_val:]

        copy_split(train, DST / "train" / b)
        copy_split(val, DST / "val" / b)
        copy_split(test, DST / "test" / b)

    if (SRC / "labels.json").exists():
        shutil.copy2(SRC / "labels.json", DST / "labels.json")
    print(f"✅ Split written to {DST}")

if __name__ == "__main__":
    random.seed(42)
    main()
