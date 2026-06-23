from fastapi import APIRouter
from app.routes import health, search

api_router = APIRouter()

# Register routes without version prefix
api_router.include_router(health.router, tags=["Health Check"])
api_router.include_router(search.router, tags=["Search Agent"])
