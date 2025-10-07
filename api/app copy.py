# api/app.py
import json, numpy as np, io
from pathlib import Path
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image

APP_TITLE = "EcoSmartLoop Waste Classifier API"

# Point to your model directory (folder that contains both .keras and labels.json)
MODEL_DIR = Path("models/transfer_4bin")

MODEL_PATH = MODEL_DIR / "transfer_model.keras"
LABELS_PATH = MODEL_DIR / "labels.json"

app = FastAPI(title=APP_TITLE)

# CORS (allow localhost frontends)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten to ["http://localhost:3000"] for React dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("📥 Loading model...")
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
if not LABELS_PATH.exists():
    raise FileNotFoundError(f"Labels file not found at {LABELS_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, "r") as f:
    labels = json.load(f)  # {"0":"compost","1":"landfill","2":"recycle","3":"unknown"}

@app.get("/")
def root():
    return {
        "message": "EcoSmartLoop API is running 🚀",
        "docs": "/docs",
        "predict_endpoint": "/predict",
        "model": str(MODEL_PATH),
        "labels": str(LABELS_PATH),
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read uploaded image
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB").resize((224, 224))

        # Convert to array
        x = np.array(img) / 255.0
        x = np.expand_dims(x, 0)

        # Predict
        preds = model.predict(x)[0]
        print("🔍 Raw scores:", preds.tolist())  # <-- for debugging

        idx = int(np.argmax(preds))
        name = labels[str(idx)]
        conf = float(preds[idx]) * 100.0

        return JSONResponse({
            "filename": file.filename,
            "prediction": name,
            "confidence": f"{conf:.2f}%",
            "scores": {labels[str(i)]: float(preds[i]) for i in range(len(labels))}
        })

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)
