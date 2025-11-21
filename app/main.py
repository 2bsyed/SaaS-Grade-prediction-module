from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from app.modules.grade_predictor.router import router as grade_predictor_router
from app.core.ml_engine import ml_engine
import os

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load Model
    # We assume the model is in the root directory for this setup, or we could use an env var.
    # Using absolute path relative to CWD is safest for now.
    model_path = "grade_predictor.cbm"
    print(f"Startup: Loading model from {model_path}")
    ml_engine.load_model(model_path)
    yield
    # Shutdown: Clean up if needed
    print("Shutdown: Cleaning up resources")

app = FastAPI(
    title="University Management System - Grade Predictor",
    version="1.0.0",
    lifespan=lifespan
)

# Include Routers
app.include_router(grade_predictor_router)

# Global Exception Handler for 503 (Service Unavailable)
@app.exception_handler(status.HTTP_503_SERVICE_UNAVAILABLE)
async def service_unavailable_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"message": str(exc)},
    )

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": ml_engine.is_loaded()}
