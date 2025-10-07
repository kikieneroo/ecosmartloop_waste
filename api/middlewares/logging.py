# ecosmartloop_ai/api/middlewares/logging.py
import logging, time, uuid
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response
from logging.handlers import RotatingFileHandler
from pathlib import Path

logger = logging.getLogger("app")
logs_dir = Path("logs")
logs_dir.mkdir(exist_ok=True)
handler = RotatingFileHandler(logs_dir / "app.log", maxBytes=2_000_000, backupCount=5)
formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(message)s"
)
handler.setFormatter(formatter)
logger.setLevel(logging.INFO)
logger.addHandler(handler)

class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        req_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        start = time.time()
        response: Response = await call_next(request)
        duration_ms = int((time.time() - start) * 1000)
        response.headers["X-Request-ID"] = req_id

        # Avoid PII in logs (no tokens, no passwords)
        logger.info(
            f"rid={req_id} method={request.method} path={request.url.path} "
            f"status={response.status_code} dur_ms={duration_ms}"
        )
        return response
