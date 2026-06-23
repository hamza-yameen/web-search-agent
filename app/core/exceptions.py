class APIException(Exception):
    """Base class for all application API exceptions."""
    status_code: int = 500
    code: str = "INTERNAL_SERVER_ERROR"

    def __init__(self, message: str, details: str = None):
        super().__init__(message)
        self.message = message
        self.details = details


class BadRequestException(APIException):
    status_code = 400
    code = "BAD_REQUEST"


class UnauthorizedException(APIException):
    status_code = 401
    code = "UNAUTHORIZED"


class ForbiddenException(APIException):
    status_code = 403
    code = "FORBIDDEN"


class NotFoundException(APIException):
    status_code = 404
    code = "NOT_FOUND"


class InternalServerException(APIException):
    status_code = 500
    code = "INTERNAL_SERVER_ERROR"


# Search Service Exceptions (inherited from APIException)

class SearchServiceError(APIException):
    """Exception raised for general search service failures."""
    status_code = 502
    code = "SEARCH_SERVICE_ERROR"


class SearchServiceTimeout(SearchServiceError):
    """Exception raised when the search service request times out."""
    status_code = 504
    code = "SEARCH_SERVICE_TIMEOUT"


class SearchServiceRateLimit(SearchServiceError):
    """Exception raised when search API rate limits are exceeded."""
    status_code = 429
    code = "SEARCH_SERVICE_RATE_LIMIT"


class FetchError(APIException):
    """Exception raised for general page fetching failures."""
    status_code = 502
    code = "FETCH_ERROR"


class FetchTimeout(FetchError):
    """Exception raised when page fetching times out."""
    status_code = 504
    code = "FETCH_TIMEOUT"


class FetchInvalidURL(FetchError):
    """Exception raised when an invalid URL is provided."""
    status_code = 400
    code = "FETCH_INVALID_URL"


class ContentExtractionError(APIException):
    """Exception raised when content extraction fails."""
    status_code = 422
    code = "CONTENT_EXTRACTION_ERROR"


class GeminiServiceError(APIException):
    """Exception raised for general Gemini service failures."""
    status_code = 502
    code = "GEMINI_SERVICE_ERROR"


class GeminiRateLimitError(GeminiServiceError):
    """Exception raised when Gemini rate limits are exceeded."""
    status_code = 429
    code = "GEMINI_RATE_LIMIT"


class GeminiTimeoutError(GeminiServiceError):
    """Exception raised when Gemini API request times out."""
    status_code = 504
    code = "GEMINI_TIMEOUT"



