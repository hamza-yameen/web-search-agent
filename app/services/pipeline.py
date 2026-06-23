from typing import List, Union, Any
from fastapi import Depends
import structlog
from app.services.embedding import EmbeddingService, get_embedding_service
from app.services.chunking import ChunkingService, get_chunking_service, DocumentChunk
from app.services.similarity import SimilaritySearchService, get_similarity_search_service, RankedChunk
from app.services.retriever import TopKRetriever, get_top_k_retriever
from app.services.deduplication import ChunkDeduplicationService, get_deduplication_service
from app.services.compression import QueryFocusedCompressionService, get_compression_service
from app.services.merger import ContextMergerService, get_merger_service

logger = structlog.get_logger()


class ContextProcessingPipeline:
    def __init__(
        self,
        chunking_service: ChunkingService,
        embedding_service: EmbeddingService,
        similarity_search_service: SimilaritySearchService,
        top_k_retriever: TopKRetriever,
        deduplication_service: ChunkDeduplicationService,
        compression_service: QueryFocusedCompressionService,
        merger_service: ContextMergerService,
    ) -> None:
        self.chunking_service = chunking_service
        self.embedding_service = embedding_service
        self.similarity_search_service = similarity_search_service
        self.top_k_retriever = top_k_retriever
        self.deduplication_service = deduplication_service
        self.compression_service = compression_service
        self.merger_service = merger_service

    def process(
        self, query: str, documents: List[Union[str, dict, Any]]
    ) -> str:

        if not documents:
            return ""

        # Step 1: Chunking (support list[str], list[dict], or list[SearchResult] models)
        all_chunks: List[DocumentChunk] = []
        for idx, doc in enumerate(documents):
            if isinstance(doc, str):
                content = doc
                metadata = {"title": f"Document {idx + 1}", "url": ""}
            elif hasattr(doc, "content") and doc.content:
                content = doc.content
                metadata = {
                    "title": getattr(doc, "title", f"Document {idx + 1}"),
                    "url": getattr(doc, "url", ""),
                }
            elif isinstance(doc, dict):
                content = doc.get("content") or doc.get("text") or ""
                metadata = {
                    "title": doc.get("title", f"Document {idx + 1}"),
                    "url": doc.get("url", ""),
                }
            else:
                continue

            if not content.strip():
                continue

            # Split document using ChunkingService
            doc_chunks = self.chunking_service.split_document(
                content, metadata=metadata
            )
            all_chunks.extend(doc_chunks)

        if not all_chunks:
            logger.info("No text chunks generated during pipeline process.")
            return ""

        # Step 2: Embeddings (synchronous query & document encoding)
        query_embedding = self.embedding_service.embed_query(query)
        chunk_texts = [ch.content for ch in all_chunks]
        chunk_embeddings = self.embedding_service.embed_documents(chunk_texts)

        # Step 3: Similarity Ranking
        ranked_chunks = self.similarity_search_service.rank_chunks(
            query_embedding=query_embedding,
            chunk_embeddings=chunk_embeddings,
            chunks=all_chunks,
        )

        # Copy metadata attributes from origin chunks
        chunk_map = {ch.id: ch for ch in all_chunks}
        for rc in ranked_chunks:
            origin_chunk = chunk_map.get(rc.chunk_id)
            if origin_chunk:
                rc.metadata = origin_chunk.metadata

        # Step 4: Top K Selection (select top 5 chunks)
        top_chunks = self.top_k_retriever.retrieve(
            ranked_chunks=ranked_chunks, k=5
        )

        # Step 5: Deduplication
        unique_chunks = self.deduplication_service.deduplicate(
            chunks=top_chunks
        )

        # Step 6: Query-Focused BM25 Compression
        compressed_chunks = []
        for uc in unique_chunks:
            compressed_text = self.compression_service.compress(
                query, uc.content
            )
            compressed_chunks.append(
                RankedChunk(
                    chunk_id=uc.chunk_id,
                    content=compressed_text,
                    score=uc.score,
                    metadata=uc.metadata,
                )
            )

        # Step 7: Context Merge
        final_context = self.merger_service.merge(
            chunks=compressed_chunks, max_len=2000
        )
        return final_context


def get_context_processing_pipeline(
    chunking_service: ChunkingService = Depends(get_chunking_service),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    similarity_search_service: SimilaritySearchService = Depends(
        get_similarity_search_service
    ),
    top_k_retriever: TopKRetriever = Depends(get_top_k_retriever),
    deduplication_service: ChunkDeduplicationService = Depends(
        get_deduplication_service
    ),
    compression_service: QueryFocusedCompressionService = Depends(
        get_compression_service
    ),
    merger_service: ContextMergerService = Depends(get_merger_service),
) -> ContextProcessingPipeline:
    """Dependency injection provider for ContextProcessingPipeline."""
    return ContextProcessingPipeline(
        chunking_service=chunking_service,
        embedding_service=embedding_service,
        similarity_search_service=similarity_search_service,
        top_k_retriever=top_k_retriever,
        deduplication_service=deduplication_service,
        compression_service=compression_service,
        merger_service=merger_service,
    )
