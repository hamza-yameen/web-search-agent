from typing import List
import numpy as np
from fastapi import Depends
import structlog
from app.services.embedding import EmbeddingService, get_embedding_service
from app.services.similarity import RankedChunk

logger = structlog.get_logger()


class ChunkDeduplicationService:
    """Service to deduplicate document chunks by comparing their pairwise cosine similarity embeddings."""

    def __init__(
        self, embedding_service: EmbeddingService, threshold: float = 0.90
    ) -> None:
        self.embedding_service = embedding_service
        self.threshold = threshold

    def deduplicate(self, chunks: List[RankedChunk]) -> List[RankedChunk]:
        """Deduplicates a list of RankedChunk objects based on their content embeddings.

        If two chunks are highly similar (exceeding threshold), the one appearing first (higher
        ranked) is kept and the other is removed.
        """
        if not chunks:
            return []

        if len(chunks) == 1:
            return chunks

        logger.info(
            "Running chunk deduplication",
            total_chunks=len(chunks),
            threshold=self.threshold,
        )

        # 1. Embed chunk contents
        texts = [c.content for c in chunks]
        embeddings = self.embedding_service.embed_documents(texts)
        c_arr = np.array(embeddings, dtype=np.float32)

        # 2. Compute similarity matrix (embeddings are normalized, so dot product is cosine similarity)
        similarity_matrix = np.dot(c_arr, c_arr.T)

        keep_indices = []
        is_duplicate = np.zeros(len(chunks), dtype=bool)

        for i in range(len(chunks)):
            if is_duplicate[i]:
                continue

            keep_indices.append(i)

            # Mark highly similar subsequent chunks as duplicates
            for j in range(i + 1, len(chunks)):
                if not is_duplicate[j]:
                    sim = similarity_matrix[i, j]
                    if sim > self.threshold:
                        logger.debug(
                            "Duplicate chunk detected",
                            chunk_i=chunks[i].chunk_id,
                            chunk_j=chunks[j].chunk_id,
                            similarity=float(sim),
                        )
                        is_duplicate[j] = True

        deduplicated = [chunks[idx] for idx in keep_indices]
        logger.info(
            "Chunk deduplication completed",
            original=len(chunks),
            retained=len(deduplicated),
        )
        return deduplicated


def get_deduplication_service(
    embedding_service: EmbeddingService = Depends(get_embedding_service),
) -> ChunkDeduplicationService:
    """Dependency injection provider for ChunkDeduplicationService."""
    return ChunkDeduplicationService(embedding_service=embedding_service)
