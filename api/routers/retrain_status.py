from fastapi import APIRouter, HTTPException
from datetime import datetime, timezone
from supabase import create_client, Client
from pathlib import Path
import json, os

router = APIRouter(prefix="/retrain", tags=["Retraining"])

# ---------------------------------------------------------------------
# ✅ Locate retraining logs directory (auto-detect)
# ---------------------------------------------------------------------
CANDIDATE_DIRS = [
    Path(__file__).resolve().parents[1] / "retraining" / "logs",
    Path(__file__).resolve().parents[2] / "retraining" / "logs",
    Path(__file__).resolve().parents[2] / "src" / "retraining" / "logs",
    Path.cwd() / "retraining" / "logs"
]

LOGS_DIR = next((d for d in CANDIDATE_DIRS if d.exists()), None)
if LOGS_DIR:
    print(f"📂 Using retraining logs directory: {LOGS_DIR}")
else:
    print("⚠️ Could not find retraining/logs directory.")
    LOGS_DIR = Path.cwd()  # fallback

# ---------------------------------------------------------------------
# ✅ Supabase setup
# ---------------------------------------------------------------------
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

# ---------------------------------------------------------------------
# 🔍 Utilities
# ---------------------------------------------------------------------
def read_local_accuracy_from_logs(model_key: str):
    """Find a model's accuracy in retrain_summary_*.txt logs."""
    if not LOGS_DIR or not LOGS_DIR.exists():
        print("⚠️ Logs directory not found.")
        return None

    try:
        short_key = model_key.split("/")[-1]
        long_pattern = f"models/transfer_4bin/{short_key}"

        for summary_file in LOGS_DIR.glob("retrain_summary_*.txt"):
            with open(summary_file) as f:
                data = json.load(f)
                mk = data.get("model_key", "")
                if short_key in mk or long_pattern in mk:
                    print(f"✅ Matched {summary_file.name} for {short_key}")
                    return data.get("final_val_accuracy")
    except Exception as e:
        print(f"⚠️ Error reading logs for {model_key}: {e}")
    return None


def log_exists_for(model_key: str) -> bool:
    """Check whether retraining logs reference the given model key."""
    if not LOGS_DIR or not LOGS_DIR.exists():
        print("⚠️ Logs directory not found.")
        return False

    try:
        short_key = model_key.split("/")[-1]
        long_pattern = f"models/transfer_4bin/{short_key}"
        base_id = short_key.replace("transfer_model_retrained_", "").replace(".keras", "")

        for summary_file in LOGS_DIR.glob("retrain_summary_*.txt"):
            text = summary_file.read_text()
            if short_key in text or long_pattern in text or base_id in text:
                print(f"✅ Found log match in {summary_file.name} for {short_key}")
                return True
        print(f"❌ No match for {short_key} in any retrain_summary_*.txt files.")
    except Exception as e:
        print(f"⚠️ Log scan error for {model_key}: {e}")
    return False


def update_model_registry_accuracy(model_key: str, accuracy: float):
    """Update accuracy in model_registry when found locally."""
    try:
        supabase.table("model_registry").update({
            "accuracy": accuracy,
            "updatedAt": datetime.now(timezone.utc).isoformat()
        }).eq("model_key", model_key).execute()
        print(f"✅ Synced accuracy {accuracy:.2f} for {model_key}")
    except Exception as e:
        print(f"⚠️ Failed to update Supabase model_registry: {e}")


def get_loaded_at(record: dict):
    """Get timestamp for model record."""
    return (
        record.get("loaded_at")
        or record.get("timestamp")
        or record.get("createdAt")
        or record.get("created_at")
        or record.get("updatedAt")
    )

# ---------------------------------------------------------------------
# 🧠 ROUTES
# ---------------------------------------------------------------------
@router.get("/status")
def retrain_status():
    """Get currently active model and accuracy."""
    try:
        result = supabase.table("model_registry").select("*").eq("is_active", True).limit(1).execute()
        if not result.data:
            raise HTTPException(status_code=404, detail="No active model found.")
        record = result.data[0]
        return {
            "model_key": record.get("model_key"),
            "accuracy": record.get("accuracy"),
            "loaded_at": get_loaded_at(record),
            "is_active": record.get("is_active", True),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching retrain status: {e}")


@router.get("/compare")
def compare_models(model_a: str, model_b: str):
    """Compare two retrained models using accuracy and local logs."""
    try:
        res = supabase.table("model_registry").select("*").in_("model_key", [model_a, model_b]).execute()
        models = {m["model_key"]: m for m in res.data or []}

        if model_a not in models or model_b not in models:
            raise HTTPException(status_code=404, detail="One or both models not found in registry.")

        def ensure_accuracy(model):
            acc = model.get("accuracy", 0)
            if not acc:
                local_acc = read_local_accuracy_from_logs(model["model_key"])
                if local_acc:
                    update_model_registry_accuracy(model["model_key"], local_acc)
                    model["accuracy"] = local_acc
            return model

        model_A = ensure_accuracy(models[model_a])
        model_B = ensure_accuracy(models[model_b])

        accA, accB = model_A.get("accuracy", 0), model_B.get("accuracy", 0)
        diff = accB - accA
        pct_change = (diff / accA * 100) if accA else 0

        local_logs = {"A": log_exists_for(model_a), "B": log_exists_for(model_b)}

        return {
            "model_A": {
                "model_key": model_A["model_key"],
                "accuracy": round(accA, 4),
                "loaded_at": get_loaded_at(model_A),
                "is_active": model_A.get("is_active", False),
            },
            "model_B": {
                "model_key": model_B["model_key"],
                "accuracy": round(accB, 4),
                "loaded_at": get_loaded_at(model_B),
                "is_active": model_B.get("is_active", False),
            },
            "comparison": {
                "accuracy_diff": round(diff, 4),
                "accuracy_improvement_percent": round(pct_change, 2),
                "winner": model_A["model_key"] if accA > accB else model_B["model_key"],
            },
            "local_logs_found": local_logs,
            "logs_dir_checked": str(LOGS_DIR),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error comparing models: {e}")


@router.get("/metrics")
def retrain_metrics(limit: int = 20):
    """
    📊 Return accuracy trend data for recent retraining sessions.
    Uses the 'loaded_at' column from model_registry (timestamp with timezone).
    """
    try:
        # 1️⃣ Fetch models ordered by loaded_at (most recent first)
        result = (
            supabase.table("model_registry")
            .select("*")
            .order("loaded_at", desc=True)
            .limit(limit)
            .execute()
        )

        if not result.data:
            return {"message": "No retraining data found."}

        metrics = []
        for record in result.data:
            model_key = record.get("model_key")
            accuracy = record.get("accuracy", 0)
            ts = record.get("loaded_at")

            # 2️⃣ Fallback — check local logs if accuracy is missing
            if not accuracy or accuracy == 0:
                local_acc = read_local_accuracy_from_logs(model_key)
                if local_acc:
                    update_model_registry_accuracy(model_key, local_acc)
                    accuracy = local_acc

            metrics.append({
                "model_key": model_key,
                "accuracy": round(accuracy, 4),
                "loaded_at": ts,
                "is_active": record.get("is_active", False)
            })

        # 3️⃣ Sort chronologically (oldest → newest)
        metrics = sorted(metrics, key=lambda m: m["loaded_at"] or "")

        # 4️⃣ Compute accuracy improvement stats
        if len(metrics) >= 2:
            first_acc = metrics[0]["accuracy"]
            last_acc = metrics[-1]["accuracy"]
            improvement = ((last_acc - first_acc) / first_acc * 100) if first_acc else 0
        else:
            improvement = 0
            first_acc = last_acc = metrics[-1]["accuracy"]

        trend_summary = {
            "latest_accuracy": last_acc,
            "improvement_since_start": f"{improvement:+.2f}%",
            "best_model": max(metrics, key=lambda m: m["accuracy"])["model_key"],
            "total_models": len(metrics)
        }

        return {
            "count": len(metrics),
            "timestamp_field_used": "loaded_at",
            "metrics": metrics,
            "trend_summary": trend_summary,
            "logs_dir_checked": str(LOGS_DIR),
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching retraining metrics: {e}")
