# api/models.py
from sqlmodel import SQLModel, Field
from typing import Optional
from datetime import datetime
import uuid

# ---------------------------------------------------------------------
# 🧱 Base Table - Inherit common fields
# ---------------------------------------------------------------------
class BaseTable(SQLModel):
    """
    Common base table for all models. Provides ID, created_at, and updated_at fields.
    """
    id: str = Field(default_factory=lambda: str(uuid.uuid4()), primary_key=True)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------
# 🏢 Organization Table (public.organization)
# ---------------------------------------------------------------------
class Organization(BaseTable, table=True):
    __tablename__ = "organization"
    __table_args__ = {"schema": "public"}

    name: str = Field(index=True)
    slug: Optional[str] = Field(default=None, index=True)
    description: Optional[str] = None


# ---------------------------------------------------------------------
# 👥 User Table (public."user")
# ---------------------------------------------------------------------
class User(BaseTable, table=True):
    __tablename__ = "user"
    __table_args__ = {"schema": "public"}

    name: str
    email: str = Field(index=True)
    role: str = Field(default="user", description="user, admin, or manager")
    organization_id: Optional[str] = Field(default=None, foreign_key="public.organization.id")


# ---------------------------------------------------------------------
# 🧠 Waste Classification Table (public.waste_classifications)
# ---------------------------------------------------------------------
class WasteClassification(BaseTable, table=True):
    __tablename__ = "waste_classifications"
    __table_args__ = {"schema": "public"}

    user_id: Optional[str] = Field(default=None, foreign_key='public."user".id')
    organization_id: Optional[str] = Field(default=None, foreign_key="public.organization.id")
    prediction: str = Field(description="Predicted label: recycle, compost, landfill, unknown")
    confidence: float = Field(description="Prediction confidence score")
    image_path: Optional[str] = Field(default=None, description="Path or URL to stored image")
