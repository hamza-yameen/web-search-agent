import httpx
import structlog
from google import genai
from google.genai import types
from google.genai.errors import APIError
from app.core.settings import settings
from app.core.exceptions import GeminiServiceError, GeminiRateLimitError, GeminiTimeoutError
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception

logger = structlog.get_logger()


def is_transient_gemini_error(exception: Exception) -> bool:
    """Helper function to filter exceptions for tenacity retry logic.

    Retries only on transient API errors (e.g. status code 429 or 5xx) and network issues.
    """
    if isinstance(exception, APIError):
        # 429: Rate Limit, 500+: Server Errors
        return exception.code in (429, 500, 502, 503, 504)
    return isinstance(exception, (httpx.TimeoutException, httpx.RequestError))


def log_retry_attempt(retry_state) -> None:
    """Log hook called by tenacity before sleeping between retry attempts."""
    logger.warning(
        "Retrying Gemini API call due to transient exception",
        attempt_number=retry_state.attempt_number,
        exception=str(retry_state.outcome.exception()),
    )


class GeminiService:
    def __init__(
        self, api_key: str = None, client: genai.Client = None
    ) -> None:
        self._api_key = api_key or settings.GEMINI_API_KEY
        self._client = client

    def _get_client(self) -> genai.Client:
        if self._client:
            return self._client

        if not self._api_key:
            logger.error("Gemini API Key is missing in settings")
            raise GeminiServiceError("Gemini API key is not configured.")

        # Initialize the modern Client from google-genai SDK
        self._client = genai.Client(api_key=self._api_key)
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception(is_transient_gemini_error),
        before_sleep=log_retry_attempt,
        reraise=True,
    )
    async def _execute_with_retry(
        self, client: genai.Client, prompt: str, system_instruction: str
    ):
        return await client.aio.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.0,
            ),
        )

    async def _call_gemini_aio(self, prompt: str, system_instruction: str) -> str:
        client = self._get_client()
        try:
            logger.info("Sending request to Gemini API", model="gemini-2.5-flash")
            response = await self._execute_with_retry(client, prompt, system_instruction)
            return response.text or ""

        except APIError as e:
            if e.code == 429:
                logger.error("Gemini API Rate Limit Exceeded", error=str(e))
                raise GeminiRateLimitError(
                    "Gemini API rate limit exceeded. Please try again later."
                )
            elif e.code in (504, 408):
                logger.error("Gemini API Request Timed Out", error=str(e))
                raise GeminiTimeoutError("Gemini API request timed out.")
            else:
                logger.error("Gemini API Error", status_code=e.code, error=str(e))
                raise GeminiServiceError(f"Gemini API returned an error: {str(e)}")

        except httpx.TimeoutException as e:
            logger.error("Gemini request timed out at HTTP layer", error=str(e))
            raise GeminiTimeoutError("Connection to Gemini API timed out.")

        except Exception as e:
            logger.exception("Unexpected error during Gemini API request")
            raise GeminiServiceError(
                f"Failed to communicate with Gemini service: {str(e)}"
            )


    async def generate_answer(self, query: str, context: str) -> str:
        if not query or not query.strip():
            return "Please provide a valid query."

        if not context or not context.strip():
            return "I don't have enough information to answer that."

        system_instruction = (
            "You are a strict, expert Q&A helper. Your task is to answer the User's Query using ONLY "
            "the text provided in the Context section below.\n\n"
            "Strict Instructions:\n"
            "1. Answer the query relying exclusively on the provided Context. Do NOT use any pre-existing "
            "knowledge, extrapolate, or guess.\n"
            "2. If the answer to the query is not explicitly and directly available in the Context, respond "
            "EXACTLY with the string:\n"
            "\"I don't have enough information to answer that.\"\n"
            "Do not write any other explanation, fallback, or reasoning.\n"
            "3. If the context mentions sources, authors, or URLs, support citations in your response where relevant "
            "by pointing to their URL/source (e.g. '[Source Title](URL)')."
        )

        prompt = f"Context:\n{context}\n\nQuery:\n{query}\n\nAnswer:"

        answer = await self._call_gemini_aio(
            prompt=prompt, system_instruction=system_instruction
        )
        return answer.strip()


def get_gemini_service() -> GeminiService:
    return GeminiService()
