# api/routers/status.py
from fastapi import APIRouter
import datetime
import socket
from sqlmodel import Session, text
from ..db import get_session
from ..routers.predict import model, labels

router = APIRouter(prefix="/status", tags=["System Status"])

# Record app start time
START_TIME = datetime.datetime.utcnow()

@router.get("/")
async def get_status():
    """
    Return system-level status including:
    - Model status
    - Database connection
    - Uptime
    - Host metadata
    """
    db_status = "unknown"
    try:
        with next(get_session()) as session:
            session.exec(text("SELECT 1"))
            db_status = "connected ✅"
    except Exception as e:
        db_status = f"error ❌ ({str(e)})"

    model_status = "loaded ✅" if model else "not loaded ❌"
    uptime = datetime.datetime.utcnow() - START_TIME

    return {
        "status": "ok",
        "service": "EcoSmartLoop Waste AI",
        "host": socket.gethostname(),
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z",
        "uptime": str(uptime),
        "model_status": model_status,
        "labels_loaded": len(labels),
        "database_status": db_status
    }
