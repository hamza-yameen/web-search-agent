import asyncio
from typing import List
from sentence_transformers import SentenceTransformer
import structlog

logger = structlog.get_logger()


class EmbeddingService:
    _model: SentenceTransformer | None = None
    _lock = asyncio.Lock()  # Ensure thread/async-safe lazy initialization

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name

    def _get_model(self) -> SentenceTransformer:
        """Loads and returns the SentenceTransformer singleton model instance."""
        if EmbeddingService._model is None:
            logger.info(
                "Initializing SentenceTransformer model (singleton)",
                model_name=self.model_name,
            )
            # Load the model locally
            EmbeddingService._model = SentenceTransformer(self.model_name)
            logger.info(
                "SentenceTransformer model loaded successfully",
                model_name=self.model_name,
            )
        return EmbeddingService._model

    def embed_query(self, query: str) -> List[float]:
        """Synchronously embeds a single query.

        Prepend query instruction as recommended for BAAI/bge-small-en-v1.5.
        """
        instruction = "Represent this sentence for searching relevant passages: "
        prefixed_query = f"{instruction}{query}"
        model = self._get_model()
        embeddings = model.encode(
            prefixed_query, normalize_embeddings=True, show_progress_bar=False
        )
        # Convert numpy array to standard python list[float]
        return embeddings.tolist()

    def embed_documents(self, documents: List[str]) -> List[List[float]]:
        """Synchronously embeds a list of documents in batch."""
        if not documents:
            return []
        model = self._get_model()
        # encode handles batch processing internally; normalize_embeddings=True ensures cosine similarity is simple dot product
        embeddings = model.encode(
            documents,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    async def embed_query_async(self, query: str) -> List[float]:
        """Asynchronously embeds a query by offloading CPU execution to a thread pool."""
        return await asyncio.to_thread(self.embed_query, query)

    async def embed_documents_async(self, documents: List[str]) -> List[List[float]]:
        """Asynchronously embeds documents by offloading CPU execution to a thread pool."""
        return await asyncio.to_thread(self.embed_documents, documents)


def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
