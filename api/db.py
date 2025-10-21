from sqlmodel import SQLModel, Session, create_engine
from .config import settings

engine = create_engine(settings.DB_URL, echo=False)

def get_session():
    with Session(engine) as session:
        yield session

def init_db():
    """Initialize database tables."""
    import api.models  # ensure models are registered
    SQLModel.metadata.create_all(engine)
