from pydantic_settings import BaseSettings
from pydantic import Field

class Settings(BaseSettings):
    # Supabase PostgreSQL
    DB_HOST: str = Field(..., description="Database host")
    DB_PORT: int = Field(..., description="Database port")
    DB_NAME: str = Field(..., description="Database name")
    DB_USER: str = Field(..., description="Database user")
    DB_PASSWORD: str = Field(..., description="Database password")

    # Derived database URL
    @property
    def DB_URL(self) -> str:
        return (
            f"postgresql+psycopg2://{self.DB_USER}:{self.DB_PASSWORD}"
            f"@{self.DB_HOST}:{self.DB_PORT}/{self.DB_NAME}"
        )

    # AWS ECS and S3 Config (optional)
    AWS_REGION: str = "us-west-1"
    MODEL_S3_BUCKET: str = "ecosmartloop-artifacts-prod"
    MODEL_S3_KEY: str = "models/transfer_model_legacy.h5"
    LABELS_S3_KEY: str = "models/labels.json"

    # App defaults
    ALLOWED_IMAGE_TYPES: str = "jpeg,png,webp"
    MAX_UPLOAD_MB: int = 5

    class Config:
        env_file = ".env"
        extra = "allow"

settings = Settings()
