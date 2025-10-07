# ecosmartloop_ai/api/routers/predict.py
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlmodel import Session
from io import BytesIO
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import filetype, uuid

from ..deps import require_role
from ..config import settings
from ..schemas import PredictionResponse

# Optional: call your existing predictor
# from .. import something
# Or directly import your CLI helper:
# from ..src.predict_image import predict_image as predict_single_image

router = APIRouter(prefix="/predict", tags=["predict"])

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_SET = set(t.strip().lower() for t in settings.ALLOWED_IMAGE_TYPES.split(","))

def _validate_and_reencode_image(file: UploadFile) -> tuple[str, bytes]:
    # Size check
    raw = file.file.read(settings.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(raw) > settings.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File too large. Max {settings.MAX_UPLOAD_MB} MB.")

    # Magic bytes type check
    kind = filetype.guess(raw)
    if not kind or kind.mime.split("/")[-1].lower() not in ALLOWED_SET:
        raise HTTPException(400, "Unsupported image type. Allowed: " + ", ".join(sorted(ALLOWED_SET)))

    # Open with Pillow and re-encode (strips EXIF by default)
    try:
        img = Image.open(BytesIO(raw))
        img = img.convert("RGB")  # normalized
    except UnidentifiedImageError:
        raise HTTPException(400, "Invalid image")

    buf = BytesIO()
    img.save(buf, format="PNG", optimize=True)  # re-encode to PNG (no EXIF)
    reencoded = buf.getvalue()

    safe_name = f"{uuid.uuid4().hex}.png"
    return safe_name, reencoded

@router.post("", response_model=PredictionResponse)
def predict(
    image: UploadFile = File(...),
    _: object = Depends(require_role("student", "admin"))
):
    safe_name, cleaned = _validate_and_reencode_image(image)

    # Persist the safe file (optional; you can also stream to model without disk)
    path = UPLOAD_DIR / safe_name
    with open(path, "wb") as f:
        f.write(cleaned)

    # TODO: Plug in your real predictor
    # label, confidence = predict_single_image(path)  # Example if you wire it up
    # For MVP, return placeholder (replace with real call)
    label, confidence = "recycle", 0.93

    return PredictionResponse(label=label, confidence=confidence, filename=safe_name)
