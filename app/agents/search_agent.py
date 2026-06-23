import asyncio
from typing import Any, Dict, Optional
from fastapi import Depends
import structlog
from app.agents.base import BaseAgent
from app.services.search import SearchService, get_search_service
from app.services.fetcher import WebPageFetcher, get_fetcher_service
from app.services.extractor import ContentExtractor, get_content_extractor
from app.services.gemini import GeminiService, get_gemini_service
from app.services.reducer import ContextReducer, get_context_reducer

logger = structlog.get_logger()


class WebSearchAgent(BaseAgent):

    def __init__(
        self,
        search_service: SearchService,
        fetcher: WebPageFetcher,
        extractor: ContentExtractor,
        gemini_service: GeminiService,
        context_reducer: ContextReducer,
    ) -> None:
        super().__init__(name="WebSearchAgent")
        self.search_service = search_service
        self.fetcher = fetcher
        self.extractor = extractor
        self.gemini_service = gemini_service
        self.context_reducer = context_reducer

    async def run(self, query: str, **kwargs: Any) -> Dict[str, Any]:
        logger.info("WebSearchAgent starting execution", query=query)

        # 1. Retrieve the search results
        results = await self.search_service.search(query)

        async def process_result(result) -> Optional[Any]:
            try:
                # Fetch raw HTML from page (timeout 5s, max 2 retries)
                html = await self.fetcher.fetch(
                    result.url, max_retries=2, timeout_seconds=5.0
                )
                # Clean and extract content using Trafilatura
                extracted = self.extractor.extract(html, result.url)
                if extracted.content and extracted.content.strip():
                    result.content = extracted.content
                    return result
            except Exception as e:
                logger.warning(
                    "Failed to fetch or extract content for result URL",
                    url=result.url,
                    error=str(e),
                )
            return None

        # Concurrently process all results and filter out None (failed/skipped) items
        if results:
            processed_results = await asyncio.gather(
                *(process_result(r) for r in results)
            )
            successful_results = [r for r in processed_results if r is not None]
        else:
            successful_results = []

        # 3. Reduce context using the processing pipeline
        combined_context = ""
        if successful_results:
            try:
                combined_context = await self.context_reducer.reduce_context(
                    query=query, results=successful_results
                )
            except Exception as e:
                logger.error(
                    "Failed to reduce context via pipeline", error=str(e)
                )

        # 4. Generate Q&A answer by calling Gemini API
        answer = None
        if combined_context.strip():
            try:
                answer = await self.gemini_service.generate_answer(
                    query=query, context=combined_context
                )
            except Exception as e:
                logger.error(
                    "Failed to generate answer via GeminiService", error=str(e)
                )
                answer = "Error generating answer from source contexts."
        else:
            answer = "I don't have enough information to answer that."

        logger.info(
            "WebSearchAgent finished execution",
            query=query,
            original_result_count=len(results),
            successful_result_count=len(successful_results),
            has_answer=bool(answer),
        )

        return {
            "urls": [res.url for res in successful_results],
            "query": query,
            "ai_answer": answer,
            "summary": f"Found {len(successful_results)} successful search results matching your query.",
        }


def get_search_agent(
    search_service: SearchService = Depends(get_search_service),
    fetcher: WebPageFetcher = Depends(get_fetcher_service),
    extractor: ContentExtractor = Depends(get_content_extractor),
    gemini_service: GeminiService = Depends(get_gemini_service),
    context_reducer: ContextReducer = Depends(get_context_reducer),
) -> WebSearchAgent:
    return WebSearchAgent(
        search_service=search_service,
        fetcher=fetcher,
        extractor=extractor,
        gemini_service=gemini_service,
        context_reducer=context_reducer,
    )



