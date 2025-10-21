#!/usr/bin/env python3
"""
EcoSmartLoop Automated Retraining Pipeline
------------------------------------------
Fine-tunes the waste classification model using low-confidence predictions
stored in Supabase and AWS S3.

Improvements:
- Clear env validation & early prints
- Robust console+file logging
- Optional CLI flags: --min, --limit, --dry-run, --verbose
- Automatic Supabase model_registry update (register_model_in_registry)
"""

import os
import sys
import io
import json
import shutil
import random
import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Dict, Optional, Tuple

from dotenv import load_dotenv
load_dotenv()  # Load .env early

# Silence TensorFlow spam before importing
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf  # noqa: E402
tf.get_logger().setLevel("ERROR")

import boto3  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from supabase import create_client, Client  # noqa: E402
from tensorflow.keras.optimizers import Adam  # noqa: E402
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, CSVLogger  # noqa: E402


# ----------------------------
# Directories / constants
# ----------------------------
BASE_RETRAIN_DIR = Path("retraining")
MERGED_DATASET_DIR = BASE_RETRAIN_DIR / "merged_dataset"
LOGS_DIR = BASE_RETRAIN_DIR / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_MODEL_PATH = "models/transfer_4bin/transfer_model.keras"
LABELS_LOCAL_PATH = "models/transfer_4bin/labels.json"
CLASSES = ["compost", "landfill", "recycle", "unknown"]

AWS_REGION = os.getenv("AWS_REGION", "us-west-1")
S3_BUCKET = os.getenv("S3_BUCKET", "ecosmartloop-artifacts-prod")
SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY", "")

BATCH_SIZE = int(os.getenv("RETRAIN_BATCH_SIZE", 16))
EPOCHS = int(os.getenv("RETRAIN_EPOCHS", 8))
FINE_TUNE_LAYERS = int(os.getenv("RETRAIN_FINE_TUNE_LAYERS", 30))
LEARNING_RATE = float(os.getenv("RETRAIN_LEARNING_RATE", 1e-5))
VAL_SPLIT = float(os.getenv("RETRAIN_VAL_SPLIT", 0.2))
MIN_IMAGES_TO_TRAIN_DEFAULT = int(os.getenv("RETRAIN_MIN_IMAGES", 20))


# ----------------------------
# Logger setup
# ----------------------------
def setup_retrain_logger(verbose: bool = False) -> Tuple[logging.Logger, Path]:
    utc_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
    log_path = LOGS_DIR / f"retrain_{utc_stamp}.log"

    logger = logging.getLogger("retrain")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    logger.addHandler(console)

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.DEBUG)
    logger.addHandler(file_handler)

    logger.propagate = False
    logger.info(f"🚀 Retraining job started — log file: {log_path}")
    return logger, log_path


# ----------------------------
# Env / client init
# ----------------------------
def validate_env(logger: logging.Logger) -> bool:
    ok = True
    required = {
        "AWS_REGION": AWS_REGION,
        "S3_BUCKET": S3_BUCKET,
        "SUPABASE_URL": SUPABASE_URL,
        "SUPABASE_SERVICE_KEY": SUPABASE_SERVICE_KEY,
        "AWS_ACCESS_KEY_ID": os.getenv("AWS_ACCESS_KEY_ID"),
        "AWS_SECRET_ACCESS_KEY": os.getenv("AWS_SECRET_ACCESS_KEY"),
    }
    for key, val in required.items():
        if not val:
            logger.error(f"❌ Missing required env var: {key}")
            ok = False
    if not Path(LOCAL_MODEL_PATH).exists():
        logger.error(f"❌ Base model missing at {LOCAL_MODEL_PATH}")
        ok = False
    if not Path(LABELS_LOCAL_PATH).exists():
        logger.warning(f"⚠️ Labels file missing at {LABELS_LOCAL_PATH} (continuing)")
    return ok


def init_clients() -> Tuple[boto3.client, Client]:
    s3 = boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    )
    supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
    return s3, supabase


# ----------------------------
# Helpers
# ----------------------------
def ensure_dirs():
    for split in ["train", "val"]:
        for c in CLASSES:
            (MERGED_DATASET_DIR / split / c).mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)


def load_base_model(logger: logging.Logger) -> tf.keras.Model:
    logger.info(f"📥 Loading base model from {LOCAL_MODEL_PATH}")
    return tf.keras.models.load_model(LOCAL_MODEL_PATH)


def fetch_low_conf_rows(
    logger: logging.Logger, supabase: Client, limit: Optional[int] = None
) -> List[Dict]:
    q = supabase.table("waste_classifications").select("*").eq("flag", "low_confidence")
    if limit:
        q = q.limit(limit)
    res = q.execute()
    rows = res.data or []
    logger.info(f"🔎 Found {len(rows)} low-confidence records.")
    return rows


def s3_download_to(logger: logging.Logger, s3: boto3.client, key: str, dest_path: Path) -> bool:
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "wb") as f:
            s3.download_fileobj(S3_BUCKET, key, f)
        return True
    except Exception as e:
        logger.warning(f"⚠️ Failed to download s3://{S3_BUCKET}/{key} → {dest_path} ({e})")
        return False


def build_dataset_from_rows(
    logger: logging.Logger, s3: boto3.client, rows: List[Dict]
) -> Tuple[int, int]:
    ensure_dirs()
    # clear old splits
    for subdir in (MERGED_DATASET_DIR / "train", MERGED_DATASET_DIR / "val"):
        if subdir.exists():
            shutil.rmtree(subdir)
    ensure_dirs()

    random.shuffle(rows)
    split_idx = int(len(rows) * (1 - VAL_SPLIT))
    train_rows, val_rows = rows[:split_idx], rows[split_idx:]

    def place(rows_set, subset_name):
        placed = 0
        for r in rows_set:
            label = (r.get("verifiedLabel") or r.get("prediction") or "unknown").lower()
            label = label if label in CLASSES else "unknown"
            key = r.get("imagePath")
            if not key:
                continue
            dest = MERGED_DATASET_DIR / subset_name / label / Path(key).name
            if s3_download_to(logger, s3, key, dest):
                placed += 1
        return placed

    n_train = place(train_rows, "train")
    n_val = place(val_rows, "val")

    logger.info(f"🧱 Dataset built → {MERGED_DATASET_DIR} | Train: {n_train}, Val: {n_val}")
    return n_train, n_val


def prepare_tf_datasets() -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    img_size = (224, 224)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        MERGED_DATASET_DIR / "train",
        labels="inferred",
        label_mode="int",
        class_names=CLASSES,
        image_size=img_size,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        MERGED_DATASET_DIR / "val",
        labels="inferred",
        label_mode="int",
        class_names=CLASSES,
        image_size=img_size,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    AUTOTUNE = tf.data.AUTOTUNE
    return train_ds.cache().prefetch(AUTOTUNE), val_ds.cache().prefetch(AUTOTUNE)


def compile_for_finetune(model: tf.keras.Model) -> tf.keras.Model:
    for layer in model.layers[-FINE_TUNE_LAYERS:]:
        if not isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = True
    model.compile(
        optimizer=Adam(LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def versioned_model_key() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"models/transfer_4bin/transfer_model_retrained_{stamp}.keras"


def upload_model_to_s3(logger: logging.Logger, s3: boto3.client, local_path: Path, key: str):
    with open(local_path, "rb") as f:
        s3.put_object(Bucket=S3_BUCKET, Key=key, Body=f, ContentType="application/octet-stream")
    logger.info(f"☁️ Uploaded model → s3://{S3_BUCKET}/{key}")


def mark_rows_used(logger: logging.Logger, supabase: Client, rows: List[Dict], model_key: str):
    for row in rows:
        supabase.table("waste_classifications").update({
            "flag": "used_for_retraining",
            "modelVersion": model_key,
            "retrainedAt": datetime.utcnow().isoformat()
        }).eq("id", row["id"]).execute()
    logger.info(f"✅ Marked {len(rows)} rows as used_for_retraining.")


def register_model_in_registry(logger: logging.Logger, supabase: Client, model_key: str, accuracy: float):
    """Register retrained model in Supabase model_registry table."""
    try:
        # Deactivate all older models
        supabase.table("model_registry").update({"is_active": False}).eq("is_active", True).execute()

        # Insert new active model record
        supabase.table("model_registry").insert({
            "model_key": model_key,
            "accuracy": accuracy,
            "loaded_at": datetime.now(timezone.utc).isoformat(),
            "is_active": True
        }).execute()

        logger.info(f"🪵 Registered model in Supabase registry → {model_key} (accuracy={accuracy:.4f})")
    except Exception as e:
        logger.warning(f"⚠️ Failed to register model in registry: {e}")


# ----------------------------
# CLI
# ----------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EcoSmartLoop Retraining")
    p.add_argument("--min", type=int, default=MIN_IMAGES_TO_TRAIN_DEFAULT,
                   help=f"Minimum low-confidence images required (default: env RETRAIN_MIN_IMAGES or {MIN_IMAGES_TO_TRAIN_DEFAULT})")
    p.add_argument("--limit", type=int, default=None,
                   help="Limit number of low-confidence rows fetched")
    p.add_argument("--dry-run", action="store_true",
                   help="Plan only: fetch and build dataset, but skip training/upload/update")
    p.add_argument("--verbose", action="store_true",
                   help="Verbose logging")
    return p.parse_args()


# ----------------------------
# Main
# ----------------------------
def main():
    print("🟢 EcoSmartLoop retraining starting...\n")
    args = parse_args()
    logger, _ = setup_retrain_logger(verbose=args.verbose)

    # Env validation
    if not validate_env(logger):
        print("❌ Missing configuration. See errors above.", file=sys.stderr)
        sys.exit(1)

    # Clients
    s3, supabase = init_clients()

    try:
        ensure_dirs()
        rows = fetch_low_conf_rows(logger, supabase, limit=args.limit)
        if len(rows) < args.min:
            logger.warning(f"⚠️ Only {len(rows)} low-confidence images (need ≥ {args.min}). Aborting.")
            return

        # Build dataset
        n_train, n_val = build_dataset_from_rows(logger, s3, rows)
        if n_train == 0 or n_val == 0:
            logger.error("❌ Not enough files on S3 to create train/val splits. Aborting.")
            return

        if args.dry_run:
            logger.info("🧪 Dry-run complete. Skipping training/upload/DB updates.")
            return

        # Train
        train_ds, val_ds = prepare_tf_datasets()
        model = compile_for_finetune(load_base_model(logger))

        utc_stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        log_csv = LOGS_DIR / f"retrain_log_{utc_stamp}.csv"
        summary_txt = LOGS_DIR / f"retrain_summary_{utc_stamp}.txt"
        out_model_path = Path(f"models/transfer_4bin/retrained_{utc_stamp}.keras")

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            ModelCheckpoint(str(out_model_path), save_best_only=True, monitor="val_loss"),
            CSVLogger(str(log_csv), append=True),
        ]

        logger.info("🧠 Fine-tuning model...")
        history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)

        # Upload + mark rows
        model_key = versioned_model_key()
        upload_model_to_s3(logger, s3, out_model_path, model_key)
        mark_rows_used(logger, supabase, rows, model_key)

        # Summary
        final_acc = float(history.history["val_accuracy"][-1])
        metrics = {
            "timestamp": utc_stamp,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "epochs": len(history.history["loss"]),
            "final_val_accuracy": final_acc,
            "model_key": model_key,
        }
        with open(summary_txt, "w") as f:
            json.dump(metrics, f, indent=2)

        # Register in Supabase model_registry
        register_model_in_registry(logger, supabase, model_key, final_acc)

        logger.info(f"🧾 Summary saved → {summary_txt}")
        logger.info("✅ Retraining complete.")

    except Exception as e:
        logger.exception(f"❌ Retraining failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
