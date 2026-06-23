import asyncio
import random
from urllib.parse import urlparse
import httpx
import structlog
from fastapi import Depends, Request
from app.core.exceptions import FetchError, FetchTimeout, FetchInvalidURL

logger = structlog.get_logger()

# List of common User-Agents to prevent blocking/rate limiting
USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:109.0) Gecko/20100101 Firefox/121.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15"
]


class WebPageFetcher:
    """Service to asynchronously fetch web pages with retry mechanisms,

    redirect handling, timeout management, and user agent rotation.
    Supports dependency injection of a shared HTTP client for connection pooling.
    """

    def __init__(self, client: httpx.AsyncClient = None) -> None:
        self._client = client

    async def fetch(
        self,
        url: str,
        max_retries: int = 3,
        backoff_factor: float = 1.5,
        timeout_seconds: float = 10.0,
    ) -> str:
        
        try:
            parsed_url = urlparse(url)
            if (
                not parsed_url.scheme
                or not parsed_url.netloc
                or parsed_url.scheme not in ("http", "https")
            ):
                raise ValueError("Invalid URL scheme or missing netloc")
        except Exception as e:
            logger.error("Invalid URL provided for page fetching", url=url, error=str(e))
            raise FetchInvalidURL(
                f"The provided URL '{url}' is invalid or does not specify a valid http/https scheme."
            )

        client_to_use = self._client
        local_client = None

        if not client_to_use:
            # Instantiate a local client with pooling configured if not injected
            local_client = httpx.AsyncClient(
                limits=httpx.Limits(max_keepalive_connections=5, max_connections=10)
            )
            client_to_use = local_client

        try:
            headers = {
                "User-Agent": random.choice(USER_AGENTS),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.5",
            }

            attempt = 0
            while True:
                attempt += 1
                try:
                    logger.info("Initiating request to URL", url=url, attempt=attempt)
                    
                    response = await client_to_use.get(
                        url,
                        headers=headers,
                        timeout=timeout_seconds,
                        follow_redirects=True,
                    )

                    # Raise for 4xx/5xx status codes
                    response.raise_for_status()

                    logger.info(
                        "Successfully fetched URL content",
                        url=url,
                        status_code=response.status_code,
                    )
                    return response.text

                except httpx.HTTPStatusError as e:
                    status_code = e.response.status_code
                    logger.warning(
                        "HTTP status error encountered while fetching page",
                        url=url,
                        status_code=status_code,
                        attempt=attempt,
                    )

                    # Only retry on 5xx server errors
                    if status_code >= 500 and attempt < max_retries:
                        sleep_time = backoff_factor**attempt
                        logger.info(
                            "Retrying transient HTTP status error",
                            sleep_time=sleep_time,
                        )
                        await asyncio.sleep(sleep_time)
                        continue

                    # Direct failure for 4xx errors or if retries run out
                    raise FetchError(
                        message=f"HTTP error {status_code} occurred while fetching page.",
                        details=f"Status Code: {status_code}. Response: {e.response.text[:200]}",
                    )

                except httpx.TimeoutException as e:
                    logger.warning(
                        "Timeout exception encountered while fetching page",
                        url=url,
                        attempt=attempt,
                    )
                    if attempt < max_retries:
                        sleep_time = backoff_factor**attempt
                        logger.info(
                            "Retrying after timeout exception",
                            sleep_time=sleep_time,
                        )
                        await asyncio.sleep(sleep_time)
                        continue

                    raise FetchTimeout(
                        message="Request to fetch page timed out.", details=str(e)
                    )

                except (httpx.NetworkError, httpx.RequestError) as e:
                    logger.warning(
                        "Network or request error encountered while fetching page",
                        url=url,
                        attempt=attempt,
                    )
                    if attempt < max_retries:
                        sleep_time = backoff_factor**attempt
                        logger.info("Retrying after network error", sleep_time=sleep_time)
                        await asyncio.sleep(sleep_time)
                        continue

                    raise FetchError(
                        message="Network error occurred while fetching page.",
                        details=str(e),
                    )

                except FetchInvalidURL:
                    raise

                except Exception as e:
                    logger.exception(
                        "Unexpected error occurred during page fetch", url=url
                    )
                    raise FetchError(
                        message="An unexpected error occurred while fetching the page.",
                        details=str(e),
                    )
        finally:
            if local_client:
                await local_client.aclose()


def get_http_client(request: Request) -> httpx.AsyncClient:
    """Dependency provider for the application-wide HTTP client session."""
    return request.app.state.http_client


def get_fetcher_service(
    client: httpx.AsyncClient = Depends(get_http_client),
) -> WebPageFetcher:
    """Dependency provider for WebPageFetcher.

    Injects the active app-wide HTTP client session for connection pooling.
    """
    return WebPageFetcher(client=client)
