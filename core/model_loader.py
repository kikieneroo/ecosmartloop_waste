"""
EcoSmartLoop Model Loader
-------------------------
Loads the most recent retrained model for predictions.
Keeps API serving logic clean and reproducible.
"""

import os
from datetime import datetime, timezone
from pathlib import Path
import tensorflow as tf
import boto3
from supabase import create_client, Client

# --------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------
AWS_REGION = os.getenv("AWS_REGION", "us-west-1")
S3_BUCKET = os.getenv("S3_BUCKET", "ecosmartloop-artifacts-prod")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")

MODEL_DIR = Path("models/transfer_4bin")
LOCAL_FALLBACK = MODEL_DIR / "transfer_model.keras"

# --------------------------------------------------------------------
# Supabase + S3 clients
# --------------------------------------------------------------------
supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

s3 = boto3.client(
    "s3",
    region_name=AWS_REGION,
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
)


# --------------------------------------------------------------------
# Utility helpers
# --------------------------------------------------------------------
def get_latest_local_model() -> Path:
    """Return path to newest retrained model in local directory."""
    retrained = sorted(
        MODEL_DIR.glob("transfer_model_retrained_*.keras"),
        key=os.path.getmtime,
        reverse=True,
    )
    if retrained:
        print(f"📦 Using latest local model: {retrained[0].name}")
        return retrained[0]
    print("⚙️ No retrained model found locally; using base model.")
    return LOCAL_FALLBACK


def get_latest_s3_model_key() -> str | None:
    """Return S3 key for newest retrained model (if any)."""
    prefix = "models/transfer_4bin/transfer_model_retrained_"
    objs = s3.list_objects_v2(Bucket=S3_BUCKET, Prefix=prefix)
    if "Contents" not in objs:
        print("⚙️ No retrained models in S3.")
        return None
    latest = max(objs["Contents"], key=lambda x: x["LastModified"])
    return latest["Key"]


def sync_latest_model_from_s3() -> Path:
    """Ensure the newest retrained model from S3 is available locally."""
    key = get_latest_s3_model_key()
    if not key:
        return LOCAL_FALLBACK

    local_path = Path(key)
    if local_path.exists():
        print(f"✅ Latest model already present → {local_path.name}")
        return local_path

    local_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"⬇️ Downloading latest retrained model from S3: {key}")
    s3.download_file(S3_BUCKET, key, str(local_path))
    print(f"✅ Downloaded model → {local_path}")
    return local_path


def register_active_model_in_supabase(model_path: Path):
    """
    Record the currently active model in Supabase.
    This logs which model version is loaded by the API service.
    """
    try:
        model_name = model_path.name
        timestamp = datetime.now(timezone.utc).isoformat()

        # Try to get accuracy if retrain logged it
        accuracy = None
        summary_file = next(
            (LOGS_DIR / f for f in os.listdir(LOGS_DIR)
             if f.startswith("retrain_summary") and model_name.replace(".keras", "") in f),
            None
        )
        if summary_file and Path(summary_file).exists():
            with open(Path(summary_file)) as f:
                metrics = json.load(f)
                accuracy = metrics.get("final_val_accuracy")

        supabase.table("model_registry").upsert({
            "model_key": model_name,
            "loaded_at": timestamp,
            "is_active": True,
            "accuracy": accuracy
        }, on_conflict="model_key").execute()

        print(f"🪵 Recorded active model in Supabase → {model_name} (acc={accuracy})")

    except Exception as e:
        print(f"⚠️ Could not record active model in Supabase: {e}")


# --------------------------------------------------------------------
# Main loader entrypoint
# --------------------------------------------------------------------
def load_latest_model():
    """
    Automatically load the newest model for prediction.
    Priority:
        1. Local retrained model (latest)
        2. Download from S3 if missing
        3. Fall back to base model
    """
    # Step 1. Check local first
    local_latest = get_latest_local_model()

    # Step 2. If no retrained model locally, try syncing from S3
    if local_latest == LOCAL_FALLBACK:
        local_latest = sync_latest_model_from_s3()

    # Step 3. Load the model
    print(f"📥 Loading model from {local_latest}")
    model = tf.keras.models.load_model(local_latest)
    print("✅ Model loaded successfully.")

    # Step 4. Log in Supabase
    try:
        register_active_model_in_supabase(local_latest)
    except Exception as e:
        print(f"⚠️ Could not log model to Supabase: {e}")

    return model
