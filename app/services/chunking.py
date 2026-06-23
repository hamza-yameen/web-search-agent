from typing import List, Optional
from pydantic import BaseModel, Field
from langchain_text_splitters import RecursiveCharacterTextSplitter
import uuid


class DocumentChunk(BaseModel):
    id: str = Field(
        ..., description="Unique identifier for the document chunk"
    )
    content: str = Field(..., description="Text content of the chunk")
    metadata: dict = Field(
        default_factory=dict,
        description="Metadata associated with the chunk (e.g. source details)",
    )


class ChunkingService:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )

    def split_document(
        self, document: str, metadata: Optional[dict] = None
    ) -> List[DocumentChunk]:
        if not document or not document.strip():
            return []

        splits = self.splitter.split_text(document)
        chunks = []
        meta = metadata or {}

        for idx, split in enumerate(splits):
            # Generate a unique stable chunk ID (using a random UUID to avoid conflicts)
            chunk_id = str(uuid.uuid4())
            chunks.append(
                DocumentChunk(id=chunk_id, content=split, metadata=meta)
            )

        return chunks


def get_chunking_service() -> ChunkingService:
    return ChunkingService()
