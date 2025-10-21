# api/routers/health.py
from fastapi import APIRouter
import datetime
import socket

router = APIRouter(prefix="/health", tags=["Health Check"])

@router.get("/")
async def health_check():
    """
    Simple health check endpoint for ECS and monitoring.
    Returns service uptime, host info, and timestamp.
    """
    return {
        "status": "ok",
        "service": "EcoSmartLoop Waste AI",
        "host": socket.gethostname(),
        "timestamp": datetime.datetime.utcnow().isoformat() + "Z"
    }