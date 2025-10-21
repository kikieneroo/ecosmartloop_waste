from fastapi import APIRouter, UploadFile, File, HTTPException, Form
import tensorflow as tf
import numpy as np
import json, io, os, boto3, uuid
from datetime import datetime, timezone
from PIL import Image
from supabase import create_client, Client
from core.model_loader import load_latest_model

# ======================================================
# 🚀 Load the Latest Model on API Startup
# ======================================================
model = load_latest_model()  # 👈 dynamically loads most recent retrained model

router = APIRouter(prefix="/predict", tags=["AI Model"])

# ======================================================
# 🌍 Environment Variables
# ======================================================
AWS_REGION = os.getenv("AWS_REGION")
S3_BUCKET = os.getenv("S3_BUCKET") or os.getenv("MODEL_S3_BUCKET")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")

# ======================================================
# ☁️ Initialize AWS + Supabase Clients
# ======================================================
s3_client = boto3.client(
    "s3",
    aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
    aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
    region_name=AWS_REGION
)

supabase: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)

# ======================================================
# 🧩 Load Labels (Once)
# ======================================================
LABELS_PATH = "models/transfer_4bin/labels.json"

if not os.path.exists(LABELS_PATH):
    raise RuntimeError(f"❌ Labels file not found: {LABELS_PATH}")

with open(LABELS_PATH, "r") as f:
    raw_labels = json.load(f)

labels = {int(k): v for k, v in raw_labels.items()}
print(f"✅ Loaded {len(labels)} labels: {labels}")

# ======================================================
# 🔮 Prediction Endpoint (Enhanced)
# ======================================================
@router.post("/")
async def predict(
    file: UploadFile = File(...),
    org_id: str = Form(...),
    user_id: str = Form(...)
):
    """
    Run waste classification using the currently active model.
    Routes low-confidence predictions (<80%) to retraining folder.
    """
    try:
        # --------------------------------------------
        # 🧩 Step 1: Preprocess Image
        # --------------------------------------------
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = image.resize((224, 224))
        img_array = np.expand_dims(np.array(image) / 255.0, axis=0)

        # --------------------------------------------
        # 🧠 Step 2: Run Model Prediction
        # --------------------------------------------
        preds = model.predict(img_array)
        label_idx = int(np.argmax(preds))
        label = labels[label_idx]
        confidence = float(np.max(preds))
        all_probs = {labels[i]: float(preds[0][i]) for i in range(len(labels))}

        # --------------------------------------------
        # 📆 Step 3: UTC Timestamp & Folder
        # --------------------------------------------
        created_at = datetime.now(timezone.utc)
        date_folder = created_at.strftime("%Y-%m-%d")

        # --------------------------------------------
        # ⚙️ Step 4: Confidence Routing
        # --------------------------------------------
        if confidence < 0.80:
            s3_folder = f"retraining/low_confidence/{date_folder}/{org_id}/{user_id}"
            flag = "low_confidence"
        else:
            s3_folder = f"uploads/{date_folder}/{org_id}/{user_id}"
            flag = None

        s3_key = f"{s3_folder}/{file.filename}"

        # --------------------------------------------
        # ☁️ Step 5: Upload to AWS S3
        # --------------------------------------------
        s3_client.put_object(
            Bucket=S3_BUCKET,
            Key=s3_key,
            Body=image_bytes,
            ContentType=file.content_type
        )

        s3_url = f"https://{S3_BUCKET}.s3.{AWS_REGION}.amazonaws.com/{s3_key}"
        print(f"☁️ Uploaded to S3: {s3_url}")

        # --------------------------------------------
        # 🗄️ Step 6: Log Metadata to Supabase
        # --------------------------------------------
        data = {
            "id": f"cmf{uuid.uuid4().hex[:10]}",  # Supabase-style short UUID
            "userId": user_id,
            "organizationId": org_id,
            "prediction": label,
            "confidence": round(confidence * 100, 2),
            "allProbabilities": json.dumps(all_probs),
            "imagePath": s3_key,
            "filename": file.filename,
            "originalSize": len(image_bytes),
            "metadata": json.dumps({
                "content_type": file.content_type,
                "model_version": model.name if hasattr(model, "name") else "latest",
                "s3_region": AWS_REGION,
                "flag_reason": "low confidence < 80%" if flag else None
            }),
            "flag": flag,
            "createdAt": created_at.isoformat(),
            "updatedAt": created_at.isoformat(),
        }

        response = supabase.table("waste_classifications").insert(data).execute()
        print(f"🗄️ Logged to Supabase: {response}")

        # --------------------------------------------
        # ✅ Step 7: Return Prediction Summary
        # --------------------------------------------
        return {
            "prediction": label,
            "confidence": round(confidence * 100, 2),
            "confidence_status": "✅ reliable" if confidence >= 0.80 else "⚠️ low-confidence",
            "model_version": model.name if hasattr(model, "name") else "latest",
            "s3_url": s3_url,
            "flag": flag,
            "supabase_record": response.data
        }

    except Exception as e:
        print(f"❌ Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
