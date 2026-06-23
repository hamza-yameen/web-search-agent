import structlog
from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.schemas.responses import ErrorResponse, ErrorDetails
from app.core.exceptions import APIException

logger = structlog.get_logger()

async def api_exception_handler(request: Request, exc: APIException) -> JSONResponse:
    """Consolidated exception handler for all custom APIException sub-classes."""
    error_details = ErrorDetails(
        code=exc.code,
        message=exc.message,
        details=exc.details,
    )
    error_response = ErrorResponse(error=error_details)
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response.model_dump(),
    )


async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Standard exception handler for FastAPI/Starlette HTTPExceptions (e.g. 404, 405)."""
    error_details = ErrorDetails(
        code="NOT_FOUND" if exc.status_code == 404 else f"HTTP_{exc.status_code}_ERROR",
        message=exc.detail,
    )
    error_response = ErrorResponse(error=error_details)
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response.model_dump(),
    )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Standard exception handler for FastAPI validation validation errors."""
    error_details = ErrorDetails(
        code="VALIDATION_ERROR",
        message="Request validation failed.",
        details=exc.errors(),
    )
    error_response = ErrorResponse(error=error_details)
    return JSONResponse(
        status_code=422,
        content=error_response.model_dump(),
    )


async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all exception handler for unhandled server exceptions (500)."""
    logger.exception("Unhandled server error", error=str(exc))
    error_details = ErrorDetails(
        code="INTERNAL_SERVER_ERROR",
        message="An unexpected server error occurred.",
    )
    error_response = ErrorResponse(error=error_details)
    return JSONResponse(
        status_code=500,
        content=error_response.model_dump(),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register all custom exception handlers to the FastAPI app."""
    app.add_exception_handler(APIException, api_exception_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
    app.add_exception_handler(Exception, generic_exception_handler)
