import asyncio
from typing import List
from fastapi import Depends
import structlog
from app.schemas.search import SearchResult
from app.services.pipeline import ContextProcessingPipeline, get_context_processing_pipeline

logger = structlog.get_logger()

class ContextReducer:
    def __init__(self, pipeline: ContextProcessingPipeline) -> None:
        self.pipeline = pipeline

    async def reduce_context(
        self, query: str, results: List[SearchResult], k: int = 5
    ) -> str:
        logger.info(
            "Executing context processing pipeline asynchronously",
            query=query,
            document_count=len(results),
        )
        return await asyncio.to_thread(self.pipeline.process, query, results)


def get_context_reducer(
    pipeline: ContextProcessingPipeline = Depends(get_context_processing_pipeline),
) -> ContextReducer:
    return ContextReducer(pipeline=pipeline)
