from typing import List
import httpx
import structlog
from fastapi import Request, Depends
from app.core.settings import settings
from app.schemas.search import SearchResult
from app.core.exceptions import SearchServiceError, SearchServiceTimeout, SearchServiceRateLimit

logger = structlog.get_logger()


class SearchService:
    def __init__(self, client: httpx.AsyncClient = None) -> None:
        self._client = client

    async def search(
        self,
        query: str,
        limit: int = 10
    ) -> List[SearchResult]:
        if not settings.SERPAPI_API_KEY:
            logger.error("SerpAPI API key is missing in configuration settings")
            raise SearchServiceError("Search service API key is not configured.")

        params = {
            "q": query,
            "api_key": settings.SERPAPI_API_KEY,
            "engine": "google",
            "num": limit,
        }

        logger.info("Search params", params=params)

        client = self._client or httpx.AsyncClient()
        try:
            logger.info("Requesting SearchAPI search", query=query, limit=limit)
            response = await client.get(
                "https://www.searchapi.io/api/v1/search",
                params=params,
                timeout=settings.SERPAPI_TIMEOUT_SECONDS,
            )

            if response.status_code != 200:
                logger.error("SearchAPI request failed", status_code=response.status_code, body=response.text)
                raise SearchServiceError(f"Search API returned unexpected error status: {response.status_code}")

            try:
                data = response.json()
            except ValueError as e:
                logger.error("Failed to parse JSON response from SearchAPI", error=str(e))
                raise SearchServiceError("Search API response could not be parsed as JSON.")

            organic_results = data.get("organic_results", [])
            if not isinstance(organic_results, list):
                logger.error("Invalid response layout from SearchAPI", data_type=type(organic_results))
                raise SearchServiceError("Search API returned an invalid response structure.")

            results = []
            for item in organic_results[:limit]:
                title = item.get("title")
                url = item.get("link")
                snippet = item.get("snippet", "")

                # Skip any results missing mandatory title or link
                if not title or not url:
                    logger.debug("Skipping invalid/incomplete organic search result item", item=item)
                    continue

                results.append(SearchResult(
                    title=title,
                    url=str(url),
                    snippet=snippet
                ))

            logger.info("Successfully completed search request", query=query, count=len(results))
            return results

        except httpx.TimeoutException as e:
            logger.error("SearchAPI connection timed out", error=str(e))
            raise SearchServiceTimeout("SearchAPI search service timed out.")
        except httpx.RequestError as e:
            logger.error("Network error communicating with SearchAPI", error=str(e))
            raise SearchServiceError(f"Failed to communicate with search service: {str(e)}")
        finally:
            # Only close client if it was created locally
            if not self._client:
                await client.aclose()


def get_http_client(request: Request) -> httpx.AsyncClient:
    """Dependency provider for the application-wide HTTP client session."""
    return request.app.state.http_client


def get_search_service(
    client: httpx.AsyncClient = Depends(get_http_client)
) -> SearchService:
    return SearchService(client=client)
