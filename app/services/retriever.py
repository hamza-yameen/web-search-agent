from typing import List
from app.services.similarity import RankedChunk


class TopKRetriever:
    """Service to retrieve the top K most semantically relevant chunks."""

    def retrieve(
        self, ranked_chunks: List[RankedChunk], k: int = 5
    ) -> List[RankedChunk]:
        """Retrieves top K chunks, preserving original ranking order.

        Handles edge cases such as empty input, k <= 0, or k exceeding list size.
        """
        if not ranked_chunks:
            return []

        if k <= 0:
            return []

        # Slice the list to return top K elements (since ranked_chunks is already sorted)
        return ranked_chunks[:k]


def get_top_k_retriever() -> TopKRetriever:
    """FastAPI dependency injection provider for TopKRetriever."""
    return TopKRetriever()
