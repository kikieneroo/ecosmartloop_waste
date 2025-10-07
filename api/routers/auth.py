# ecosmartloop_ai/api/routers/auth.py
from fastapi import APIRouter, Depends, HTTPException, status
from sqlmodel import Session, select
from ..db import get_session
from ..models import User
from ..schemas import Token, LoginRequest, UserCreate, UserPublic
from ..security import verify_password, hash_password, create_access_token
from ..deps import get_current_user, require_role

router = APIRouter(prefix="/auth", tags=["auth"])

@router.post("/login", response_model=Token)
def login(body: LoginRequest, session: Session = Depends(get_session)):
    user = session.exec(select(User).where(User.email == body.email)).first()
    if not user or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials")
    token = create_access_token(subject=user.email, role=user.role)
    return Token(access_token=token)

@router.get("/me", response_model=UserPublic)
def me(user: User = Depends(get_current_user)):
    return UserPublic(id=user.id, email=user.email, role=user.role, is_active=user.is_active)

# Admin-only: create user (MVP)
@router.post("/users", response_model=UserPublic)
def create_user(body: UserCreate,
                _: User = Depends(require_role("admin")),
                session: Session = Depends(get_session)):
    exists = session.exec(select(User).where(User.email == body.email)).first()
    if exists:
        raise HTTPException(400, "Email already registered")
    user = User(email=body.email, password_hash=hash_password(body.password), role=body.role)
    session.add(user)
    session.commit()
    session.refresh(user)
    return UserPublic(id=user.id, email=user.email, role=user.role, is_active=user.is_active)

# DEV convenience: seed an admin if none exists (remove in prod)
@router.post("/seed-admin")
def seed_admin(session: Session = Depends(get_session)):
    admin = session.exec(select(User).where(User.role == "admin")).first()
    if admin:
        return {"detail": "Admin already exists"}
    user = User(email="admin@example.com", password_hash=hash_password("AdminPass123"), role="admin")
    session.add(user)
    session.commit()
    return {"detail": "Seeded admin: admin@example.com / AdminPass123"}
