from typing import List, Any
import numpy as np
from pydantic import BaseModel, Field


class RankedChunk(BaseModel):
    chunk_id: str = Field(..., description="The identifier of the ranked chunk")
    content: str = Field(..., description="The content of the ranked chunk")
    score: float = Field(
        ..., description="The cosine similarity score of the chunk"
    )
    metadata: dict = Field(
        default_factory=dict, description="Metadata copy from original DocumentChunk"
    )


class SimilaritySearchService:
    def rank_chunks(
        self, query_embedding: Any, chunk_embeddings: Any, chunks: List[Any]
    ) -> List[RankedChunk]:
        if not chunks or chunk_embeddings is None:
            return []

        # Convert inputs to NumPy arrays
        q_arr = np.array(query_embedding, dtype=np.float32)
        c_arr = np.array(chunk_embeddings, dtype=np.float32)

        # Handle single document chunk embedding (convert 1D to 2D if needed)
        if c_arr.ndim == 1:
            c_arr = np.expand_dims(c_arr, axis=0)

        # Calculate cosine similarity: (A . B) / (||A|| * ||B||)
        dot_product = np.dot(c_arr, q_arr)
        norm_q = np.linalg.norm(q_arr)
        norm_c = np.linalg.norm(c_arr, axis=1)

        denominator = norm_c * norm_q

        # Prevent division by zero
        scores = np.zeros_like(dot_product)
        valid_mask = denominator > 0
        scores[valid_mask] = dot_product[valid_mask] / denominator[valid_mask]

        ranked_chunks = []
        for idx, score in enumerate(scores):
            if idx < len(chunks):
                chunk = chunks[idx]
                # Allow chunk to be a DocumentChunk or any object with id and content attributes/keys
                chunk_id = getattr(chunk, "id", None) or chunk.get("id", str(idx))
                content = getattr(chunk, "content", None) or chunk.get("content", "")
                metadata = getattr(chunk, "metadata", None) or chunk.get("metadata", {})
                ranked_chunks.append(
                    RankedChunk(
                        chunk_id=chunk_id, content=content, score=float(score), metadata=metadata
                    )
                )

        # Sort descending by score
        ranked_chunks.sort(key=lambda x: x.score, reverse=True)
        return ranked_chunks


def get_similarity_search_service() -> SimilaritySearchService:
    return SimilaritySearchService()
