from typing import Optional
from pydantic import BaseModel, Field

class SearchResult(BaseModel):
    title: str = Field(..., description="Title of the search result")
    url: str = Field(..., description="Source URL of the search result")
    snippet: str = Field(default="", description="Snippet/description of the search result")
    content: Optional[str] = Field(default=None, description="Extracted content from the page, if successfully fetched")

