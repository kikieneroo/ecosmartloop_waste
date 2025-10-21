from fastapi import FastAPI
from dotenv import load_dotenv
import os

# ✅ Load environment variables first
load_dotenv()

from fastapi.middleware.cors import CORSMiddleware
from .db import init_db
from .routers import admin, predict, health, status
from api.routers.retrain_status import router as retrain_status_router


app = FastAPI(title="EcoSmartLoop", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup_event():
    init_db()

# Register routes
app.include_router(health.router)
app.include_router(status.router)
app.include_router(retrain_status_router)
app.include_router(admin.router)
app.include_router(predict.router)

