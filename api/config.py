# ecosmartloop_ai/api/config.py
from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    SECRET_KEY: str
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60
    DB_URL: str = "sqlite:///./ecosmartloop.db"
    ALLOWED_IMAGE_TYPES: str = "jpeg,png,webp"   # comma-separated
    MAX_UPLOAD_MB: int = 5

    class Config:
        env_file = ".env"

settings = Settings()
