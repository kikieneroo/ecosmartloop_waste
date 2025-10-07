# ecosmartloop_ai/api/models.py
from sqlmodel import SQLModel, Field
from typing import Optional
from datetime import datetime

class User(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    email: str = Field(index=True, unique=True)
    password_hash: str
    role: str = Field(default="student")  # "student" | "admin"
    created_at: datetime = Field(default_factory=datetime.utcnow)
    is_active: bool = Field(default=True)
