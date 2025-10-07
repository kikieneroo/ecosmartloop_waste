# EcoSmartLoop — Weeks 5–8 (AI Model Development)

This project implements the **AI waste classification module** for the EcoSmartLoop system.  
It covers dataset preparation, model training, evaluation, and serving as an API.

# Project Structure
ecosmartloop_ai/
├── api/
│   ├── app.py              # FastAPI backend for serving predictions
│   └── model_server.py     # Alternative entry for uvicorn
├── data/
│   ├── raw/                  # Original downloaded Kaggle datasets (unzipped here)
│   │   ├── kaggle_recycle_vs_landfill/
│   │   ├── kaggle_org_vs_recycle/
│   │   ├── kaggle_garbage12/
│   │   └── trashnet/         # optional
│   ├── 4bin_raw/             # Merged + resized into 4 categories
│   │   ├── compost/
│   │   ├── landfill/
│   │   ├── recycle/
│   │   ├── unknown/
│   │   ├── metadata.csv      # provenance log
│   │   └── labels.json       # {"0":"compost","1":"landfill","2":"recycle","3":"unknown"}
│   └── 4bin_split/           # Final train/val/test splits
│       ├── train/
│       │   ├── compost/
│       │   ├── landfill/
│       │   ├── recycle/
│       │   └── unknown/
│       ├── val/
│       │   ├── compost/
│       │   ├── landfill/
│       │   ├── recycle/
│       │   └── unknown/
│       ├── test/
│       │   ├── compost/
│       │   ├── landfill/
│       │   ├── recycle/
│       │   └── unknown/
│       └── labels.json
├── models/
│   └── transfer_4bin/        # Trained MobileNetV2 model & outputs
│       ├── transfer_model.keras
│       ├── best_model_phase1.keras
│       ├── best_model.keras
│       ├── best_model_phase2.keras
│       └── labels.json
├── eval/
│   └── transfer_4bin/        # Evaluation results
│       ├── classification_report.csv
│       └── confusion_matrix.png
├── src/
│   ├── build_dataset.py    # Merge & clean raw datasets
│   ├── split_dataset.py    # Create train/val/test splits
│   ├── train_transfer.py   # Transfer learning with MobileNetV2
│   ├── evaluate.py         # Model evaluation
│   └── predict_image.py    # Predict a single image (CLI tool)
├── sample_images/                # Images to test model predictions
│   ├── test_bottle.jpg
│   ├── test_food.jpg
│   └── test_chipbag.jpg
└── README.md                     # Project guide & run instructions


---

## 🚀 Setup Instructions

```bash
# Create virtual environment
# from your project root
python3.10 -m venv venv310
source venv310/bin/activate
pip install --upgrade pip setuptools wheel

# Install dependencies
pip install tensorflow-macos==2.15.1 tensorflow-metal==1.2.0
pip install numpy==1.26.4 protobuf==3.20.3
pip install pandas scikit-learn pillow matplotlib seaborn tqdm fastapi uvicorn pyyaml


# Kaggle CLI for downloads
pip install kaggle
```

# Set up Kaggle API (needed for downloads):
# 1. Create a Kaggle account → get your API Token (kaggle.json) from Account → Create New Token.

# 2. Save it to ~/.kaggle/kaggle.json and lock perms:
```bash
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```
---

# Download datasets
# Create folders:
```bash
mkdir -p data/raw/{kaggle_recycle_vs_landfill,kaggle_org_vs_recycle,kaggle_garbage12,trashnet}

# 1) Recyclable vs Household Waste (recycle vs landfill)
kaggle datasets download -d alistairking/recyclable-and-household-waste-classification -p data/raw/kaggle_recycle_vs_landfill --unzip
# Source: Kaggle dataset page. :contentReference[oaicite:5]{index=5}

# 2) Organic vs Recyclable (compost vs recycle)
kaggle datasets download -d techsash/waste-classification-data -p data/raw/kaggle_org_vs_recycle --unzip
# Source: Kaggle dataset page. :contentReference[oaicite:6]{index=6}

# 3) Garbage 12 classes (for extra recycle/landfill + unknown)
kaggle datasets download -d mostafaabla/garbage-classification -p data/raw/kaggle_garbage12 --unzip
# Source: Kaggle dataset page. :contentReference[oaicite:7]{index=7}

# 4) (Optional) TrashNet – use any Kaggle mirror or original repo
kaggle datasets download -d feyzazkefe/trashnet -p data/raw/trashnet --unzip
# or clone original repo images and place them under data/raw/trashnet
# Sources: :contentReference[oaicite:8]{index=8}
```

## 📂 Project Workflow (Step by Step)

## 1. Build unified dataset
Merge multiple Kaggle + TrashNet datasets into 4 bins: compost, landfill, recycle, unknown.
```bash
python src/build_dataset.py
```

## 2. Split dataset
Split dataset into train/, val/, test/ with 70/15/15 ratio.
```bash
python src/split_dataset.py
```

## 3. Train transfer learning model
Fine-tune MobileNetV2 on the cleaned dataset.
```bash
#python src/train_transfer.py --data data/4bin_split --out models/transfer_raw --epochs 10 --batch 32

python src/train_transfer.py --data data/4bin_split --out models/transfer_4bin --epochs 30 --batch 32

```

### 4. Evaluate Model
Run classification report + confusion matrix on test set
```bash
python src/evaluate.py --model models/transfer_4bin/transfer_model.keras --data data/4bin_split/test --labels models/transfer_4bin/labels.json --out eval/transfer_4bin

```

### 5 Optional Single-image CLI tester
```bash
python src/predict_single_image.py --model models/transfer_4bin/transfer_model.keras --labels models/transfer_4bin/labels.json --img sample_images/test_bottle.jpg

#python src/predict_image.py --model models/transfer_4bin/transfer_model.keras --labels models/transfer_4bin/labels.json --img sample_images/test_bottle.jpg

```

### 6. Serve model with FASTAPI
Start the FastAPI server to classify uploaded images:
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

uvicorn api.app:app --reload
```

# Server URLs

API Root (FastAPI app):
http://127.0.0.1:8000/

If you visit this right now you’ll get a {"detail":"Not Found"} because you don’t have a / endpoint — only /predict.

Swagger UI (interactive docs, GET/POST testing):
http://127.0.0.1:8000/docs

ReDoc (alternative documentation):
http://127.0.0.1:8000/redoc
---

## 📌 Notes
- The default classes are: **Recycle, Compost, Landfill, Unknown** (edit `config/labels.json` to expand).
- All raw datasets (TrashNet, SF Gov, custom photos) go under `data/raw/`.
- Processed images will be stored under `data/cleaned/`.
- Trained models are saved in `models/`.
- Evaluation outputs (reports and confusion matrix) go into `reports/`.

---
