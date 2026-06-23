import logging
import sys
from typing import Any
import structlog
from app.core.settings import settings

# Get a logger for startup routines
logger = structlog.get_logger()


def setup_logging() -> None:
    """Configures structured logging for the application.

    Pipes standard library logging through structlog, enabling clean JSON
    logging in production and formatted console logging in development.
    """
    # Define common processors to run on all log events
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_logger_name,
        structlog.stdlib.ExtraAdder(),
    ]

    if settings.is_dev:
        # Development: console-friendly color rendering
        formatter = structlog.stdlib.ProcessorFormatter(
            processor=structlog.dev.ConsoleRenderer(colors=True),
            foreign_pre_chain=shared_processors,
        )
    else:
        # Production/Staging: structured JSON logs
        formatter = structlog.stdlib.ProcessorFormatter(
            processor=structlog.processors.JSONRenderer(),
            foreign_pre_chain=shared_processors,
        )

    # Create standard stream handler pointing to stdout
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    # Attach handler to root logging
    root_logger = logging.getLogger()
    for existing_handler in root_logger.handlers[:]:
        root_logger.removeHandler(existing_handler)
    root_logger.addHandler(handler)
    root_logger.setLevel(logging.getLevelName(settings.LOG_LEVEL))

    # Configure structlog
    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.filter_by_level,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Intercept and clean up Uvicorn logging so that they flow through the root logger
    for uvicorn_logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access", "fastapi"):
        uvicorn_logger = logging.getLogger(uvicorn_logger_name)
        uvicorn_logger.handlers = []
        uvicorn_logger.propagate = True

    logger.info(
        "Logging configured successfully",
        environment=settings.ENVIRONMENT,
        log_level=settings.LOG_LEVEL,
    )
