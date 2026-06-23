import structlog
import trafilatura
from pydantic import BaseModel, Field
from app.core.exceptions import ContentExtractionError

logger = structlog.get_logger()


class ExtractedDocument(BaseModel):
    """Represents a successfully cleaned and extracted document."""

    title: str = Field(..., description="The extracted title of the webpage")
    url: str = Field(..., description="The original URL of the webpage")
    content: str = Field(
        ..., description="The extracted clean main content of the webpage"
    )


class ContentExtractor:
    def extract(self, html: str, url: str) -> ExtractedDocument:
        if not html or not html.strip():
            logger.error("Empty HTML provided for extraction", url=url)
            raise ContentExtractionError("Cannot extract content from empty HTML.")

        try:
            logger.info("Extracting content from HTML", url=url)

            result = trafilatura.bare_extraction(
                html,
                url=url,
                with_metadata=True,
                include_comments=False,
                include_tables=True,
                include_links=False,
                include_images=False,
            )

            if not result:
                logger.warning(
                    "Trafilatura failed to extract document structure", url=url
                )
                raise ContentExtractionError(
                    "Failed to extract article content from the page."
                )

            content = result.text or ""
            title = result.title or ""

            if not title.strip():
                title = self._fallback_title_extraction(html)

            # Fallback for content: if text is empty but raw_text has content
            if not content.strip() and result.raw_text:
                content = result.raw_text

            if not content.strip():
                logger.warning("Extracted content is empty", url=url)
                raise ContentExtractionError(
                    "No clean content could be extracted from the page."
                )

            logger.info(
                "Successfully extracted content",
                url=url,
                title=title,
                content_len=len(content),
            )
            return ExtractedDocument(
                title=title.strip(), url=url, content=content.strip()
            )

        except ContentExtractionError:
            raise
        except Exception as e:
            logger.exception("Unexpected error during content extraction", url=url)
            raise ContentExtractionError(
                message="An unexpected error occurred during content extraction.",
                details=str(e),
            )

    def _fallback_title_extraction(self, html: str) -> str:
        """Fallback to retrieve title from HTML <title> tag using basic parsing."""
        try:
            tree = trafilatura.load_html(html)
            if tree is not None:
                title_elem = tree.find(".//title")
                if title_elem is not None and title_elem.text:
                    return title_elem.text
        except Exception as e:
            logger.debug("Fallback title extraction failed", error=str(e))
        return "Untitled Page"


def get_content_extractor() -> ContentExtractor:
    """Dependency provider for ContentExtractor."""
    return ContentExtractor()
