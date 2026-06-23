from typing import List
from app.services.similarity import RankedChunk


class ContextMergerService:
    """Service to merge compressed chunks into a single formatted string context for LLM ingestion.

    Preserves source attribution, ranking order, and limits overall context length.
    """

    def merge(self, chunks: List[RankedChunk], max_len: int = 2000) -> str:
        """Merges ranked chunks into a single, cohesive context string.

        Ensures source attribution, prevents duplicate content, and respects configurable maximum
        length limits.
        """
        if not chunks:
            return ""

        merged_parts = []
        seen_contents = set()
        current_len = 0
        source_idx = 1

        for rc in chunks:
            # Skip empty chunks
            if not rc.content or not rc.content.strip():
                continue

            # Prevent duplicate content block ingestion
            content_stripped = rc.content.strip()
            if content_stripped in seen_contents:
                continue
            seen_contents.add(content_stripped)

            # Extract source attribution from chunk metadata
            metadata = getattr(rc, "metadata", {}) or {}
            title = metadata.get("title", f"Source {source_idx}")
            url = metadata.get("url", "")

            # Format source header block
            header = f"--- Source [{source_idx}]: {title} ---\n"
            if url:
                header += f"URL: {url}\n"
            header += "Excerpt:\n"

            chunk_block = f"{header}{rc.content}\n"
            block_len = len(chunk_block)

            # Check if adding this chunk exceeds maximum length
            if current_len + block_len > max_len:
                # If we haven't added any sources yet, truncate this first one to fit the limit
                if not merged_parts:
                    available_space = max_len - len(header) - 5
                    if available_space > 0:
                        truncated_content = rc.content[:available_space] + "..."
                        chunk_block = f"{header}{truncated_content}\n"
                        merged_parts.append(chunk_block)
                break

            merged_parts.append(chunk_block)
            current_len += block_len
            source_idx += 1

        return "\n".join(merged_parts).strip()


def get_merger_service() -> ContextMergerService:
    """Dependency injection provider for ContextMergerService."""
    return ContextMergerService()
