from pydantic import BaseModel, EmailStr
from typing import Optional, Dict
from datetime import datetime

class OrganizationCreate(BaseModel):
    name: str
    slug: Optional[str] = None
    description: Optional[str] = None

class OrganizationRead(OrganizationCreate):
    id: str
    created_at: datetime
    updated_at: datetime

class UserCreate(BaseModel):
    name: str
    email: EmailStr
    role: str = "user"
    organization_id: Optional[str] = None

class UserRead(UserCreate):
    id: str
    created_at: datetime
    updated_at: datetime

class WasteClassificationCreate(BaseModel):
    user_id: Optional[str]
    prediction: str
    confidence: float
    image_path: Optional[str] = None

class WasteClassificationRead(WasteClassificationCreate):
    id: str
    created_at: datetime
    updated_at: datetime
