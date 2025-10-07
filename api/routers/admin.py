# ecosmartloop_ai/api/routers/admin.py
from fastapi import APIRouter, Depends
from ..deps import require_role
from ..schemas import AnalyticsSummary

router = APIRouter(prefix="/admin", tags=["admin"])

@router.get("/analytics", response_model=AnalyticsSummary)
def analytics(_: object = Depends(require_role("admin"))):
    # MVP: return aggregate-only (no per-user PII)
    return AnalyticsSummary(
        total_predictions=1234,
        top_labels=["recycle", "landfill", "compost"]
    )
