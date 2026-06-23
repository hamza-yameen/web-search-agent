import time
from typing import Dict
from fastapi import APIRouter, status
from pydantic import BaseModel, Field
from app.core.settings import settings
from app.schemas.responses import SuccessResponse

router = APIRouter()


class SystemStatus(BaseModel):
    status: str = Field(..., description="Overall health status of the application")
    app_name: str = Field(..., description="Application name")
    environment: str = Field(..., description="The current running environment")
    timestamp: float = Field(..., description="The current server time (Epoch)")
    checks: Dict[str, str] = Field(
        ..., description="Detailed status of individual components"
    )


@router.get(
    "/health",
    status_code=status.HTTP_200_OK,
    response_model=SuccessResponse[SystemStatus],
    summary="Perform a system health check",
    description="Check system status and evaluate core service dependencies.",
)
async def health_check() -> SuccessResponse[SystemStatus]:
    """Async-first health check endpoint."""
    # In a real application, perform async calls to verify DB or API integrations
    checks = {
        "settings": "healthy",
        "search_service": "healthy",
    }

    status_data = SystemStatus(
        status="healthy",
        app_name=settings.APP_NAME,
        environment=settings.ENVIRONMENT,
        timestamp=time.time(),
        checks=checks,
    )
    return SuccessResponse(
        message="System health checked successfully",
        data=status_data,
    )
