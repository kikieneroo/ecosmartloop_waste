# ecosmartloop_ai/api/app.py
import json, numpy as np, io, uuid
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, UnidentifiedImageError
import filetype
import tensorflow as tf

# Import our security/deps
from .db import init_db
from .middlewares.logging import RequestIDMiddleware
from .routers import auth, admin
from .deps import require_role
from .config import settings

APP_TITLE = "EcoSmartLoop Waste Classifier API"

# Model directory (trained model + labels.json)
MODEL_DIR = Path("models/transfer_4bin")
MODEL_PATH = MODEL_DIR / "transfer_model.keras"
LABELS_PATH = MODEL_DIR / "labels.json"

# FastAPI app
app = FastAPI(title=APP_TITLE)

# CORS (tighten origins for production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Logging middleware (no PII)
app.add_middleware(RequestIDMiddleware)

# Load ML model & labels once at startup
print("📥 Loading model...")
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
if not LABELS_PATH.exists():
    raise FileNotFoundError(f"Labels file not found at {LABELS_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, "r") as f:
    labels = json.load(f)

# Startup event — init DB
@app.on_event("startup")
def on_startup():
    init_db()

# ------------------------
# Public routes
# ------------------------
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

# ------------------------
# Secure prediction route
# ------------------------
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_SET = set(t.strip().lower() for t in settings.ALLOWED_IMAGE_TYPES.split(","))

def _validate_and_reencode_image(file_bytes: bytes) -> tuple[str, bytes]:
    # Size check
    if len(file_bytes) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large. Max {settings.MAX_UPLOAD_MB} MB.")

    # Magic bytes type check
    kind = filetype.guess(file_bytes)
    if not kind or kind.mime.split("/")[-1].lower() not in ALLOWED_SET:
        raise HTTPException(400, f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_SET))}")

    # Open with Pillow and re-encode (drops EXIF automatically)
    try:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB").resize((224, 224))
    except UnidentifiedImageError:
        raise HTTPException(400, "Invalid image upload")

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)  # normalize to PNG
    safe_bytes = buf.getvalue()
    safe_name = f"{uuid.uuid4().hex}.png"
    return safe_name, safe_bytes, img

### Enforce RBAC
# @app.post("/predict")
# async def predict(
    # file: UploadFile = File(...),
    # _: object = Depends(require_role("student", "admin"))  # RBAC enforcement
# ):

    
@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
):

    try:
        contents = await file.read()
        safe_name, cleaned, img = _validate_and_reencode_image(contents)

        # Convert to model input
        x = np.array(img) / 255.0
        x = np.expand_dims(x, 0)

        preds = model.predict(x)[0]
        idx = int(np.argmax(preds))
        name = labels[str(idx)]
        conf = float(preds[idx]) * 100.0

        # Save sanitized file if needed
        with open(UPLOAD_DIR / safe_name, "wb") as f:
            f.write(cleaned)

        return JSONResponse({
            "filename": safe_name,
            "prediction": name,
            "confidence": f"{conf:.2f}%",
            "scores": {labels[str(i)]: float(preds[i]) for i in range(len(labels))}
        })

    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)

# ------------------------
# Routers for auth & admin
# ------------------------
app.include_router(auth.router)
app.include_router(admin.router)
