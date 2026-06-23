import utils.transport
import utils.session
import time
import uuid
from contextlib import asynccontextmanager
from typing import AsyncGenerator
from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
import structlog
from app.routes.router import api_router
from app.core.logger import setup_logging
import httpx
from app.core.settings import settings
from app.schemas.responses import ErrorResponse, ErrorDetails
from app.core.exception_handlers import register_exception_handlers

setup_logging()
logger = structlog.get_logger()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("Starting up FastAPI application", app_name=settings.APP_NAME)
    async with httpx.AsyncClient() as client:
        app.state.http_client = client
        yield
    logger.info("Shutting down FastAPI application")


app = FastAPI(
    title=settings.APP_NAME,
    description="Production-ready FastAPI project structure for a Web Search Agent.",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

register_exception_handlers(app)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def logging_middleware(request: Request, call_next) -> Response:
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())

    structlog.contextvars.clear_contextvars()
    structlog.contextvars.bind_contextvars(request_id=request_id)

    start_time = time.perf_counter()
    logger.info(
        "Received HTTP request",
        method=request.method,
        path=request.url.path,
        query_params=str(request.query_params),
        start_time=start_time
    )

    try:
        response: Response = await call_next(request)
        process_time = time.perf_counter() - start_time
        logger.info(
            "HTTP request completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            duration_ms=round(process_time * 1000, 2),
        )
        response.headers["X-Request-ID"] = request_id
        return response
    except Exception as exc:
        process_time = time.perf_counter() - start_time
        logger.exception(
            "HTTP request failed",
            method=request.method,
            path=request.url.path,
            duration_ms=round(process_time * 1000, 2),
            error=str(exc),
        )
        error_details = ErrorDetails(
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected server error occurred.",
        )
        error_response = ErrorResponse(error=error_details)
        response = JSONResponse(
            status_code=500,
            content=error_response.model_dump(),
        )
        response.headers["X-Request-ID"] = request_id
        return response


@app.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/docs")


# Register routers
app.include_router(api_router, prefix="/api")
