# ecosmartloop_ai/api/schemas.py
from pydantic import BaseModel, EmailStr, field_validator
import re
from typing import Optional

PASSWORD_REGEX = re.compile(
    r"^(?=.*[a-z])(?=.*[A-Z])(?=.*\d).{8,}$"
)

class UserCreate(BaseModel):
    email: EmailStr
    password: str
    role: str = "student"

    @field_validator("password")
    @classmethod
    def strong_password(cls, v: str) -> str:
        if not PASSWORD_REGEX.match(v):
            raise ValueError("Password must be ≥8 chars and include upper, lower, and a digit.")
        return v

class UserPublic(BaseModel):
    id: int
    email: EmailStr
    role: str
    is_active: bool

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"

class TokenPayload(BaseModel):
    sub: str
    role: str
    exp: int

class LoginRequest(BaseModel):
    email: EmailStr
    password: str

class PredictionResponse(BaseModel):
    label: str
    confidence: float
    filename: str

class AnalyticsSummary(BaseModel):
    total_predictions: int
    top_labels: list[str]
