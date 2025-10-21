# api/routers/admin.py
from fastapi import APIRouter, Depends
from sqlmodel import Session, select, text
from api.db import get_session
from api.models import Organization, User

router = APIRouter(prefix="/admin", tags=["Admin"])

# ---------------------------------------------------------------------
# 📊 Analytics
# ---------------------------------------------------------------------
@router.get("/analytics")
def get_analytics(session: Session = Depends(get_session)):
    """
    Return row counts for key tables to verify DB connectivity and ECS status.
    Uses schema-qualified names to avoid conflicts with Postgres system views.
    """
    try:
        # --- Fully qualified schema references ---
        org_result = session.exec(text('SELECT COUNT(*) FROM public.organization')).first()
        user_result = session.exec(text('SELECT COUNT(*) FROM public."user"')).first()
        pred_result = session.exec(text('SELECT COUNT(*) FROM public.waste_classifications')).first()

        return {
            "database_status": "connected ✅",
            "total_organizations": int(org_result[0]) if org_result else 0,
            "total_users": int(user_result[0]) if user_result else 0,
            "total_predictions": int(pred_result[0]) if pred_result else 0
        }

    except Exception as e:
        return {
            "database_status": f"error ❌ ({e})",
            "total_organizations": "n/a",
            "total_users": "n/a",
            "total_predictions": "n/a"
        }


# ---------------------------------------------------------------------
# 🏢 Organizations
# ---------------------------------------------------------------------
@router.get("/organizations")
def list_organizations(session: Session = Depends(get_session)):
    """
    Return all registered organizations from the Supabase 'organization' table.
    """
    try:
        orgs = session.exec(select(Organization)).all()
        return orgs
    except Exception as e:
        return {"error": f"Unable to fetch organizations: {e}"}


# ---------------------------------------------------------------------
# 👥 Users
# ---------------------------------------------------------------------
@router.get("/users")
def list_users(session: Session = Depends(get_session)):
    """
    Return all registered users from the Supabase 'user' table.
    """
    try:
        users = session.exec(select(User)).all()
        return users
    except Exception as e:
        return {"error": f"Unable to fetch users: {e}"}
