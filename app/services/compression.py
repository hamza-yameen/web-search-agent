import re
from typing import List
import numpy as np


class QueryFocusedCompressionService:
    """Service to compress document chunks using a local BM25 scoring algorithm at the sentence level.

    Extracts only query-relevant sentences and filters out unrelated information.
    """

    # Common English stopwords to ignore during keyword extraction
    STOPWORDS = {
        "i",
        "me",
        "my",
        "myself",
        "we",
        "our",
        "ours",
        "ourselves",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "what",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "having",
        "do",
        "does",
        "did",
        "doing",
        "a",
        "an",
        "the",
        "and",
        "but",
        "if",
        "or",
        "because",
        "as",
        "until",
        "while",
        "of",
        "at",
        "by",
        "for",
        "with",
        "about",
        "against",
        "between",
        "into",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "to",
        "from",
        "up",
        "down",
        "in",
        "out",
        "on",
        "off",
        "over",
        "under",
        "again",
        "further",
        "then",
        "once",
        "here",
        "there",
        "when",
        "where",
        "why",
        "how",
        "all",
        "any",
        "both",
        "each",
        "few",
        "more",
        "most",
        "other",
        "some",
        "such",
        "no",
        "nor",
        "not",
        "only",
        "own",
        "same",
        "so",
        "than",
        "too",
        "very",
        "s",
        "t",
        "can",
        "will",
        "just",
        "don",
        "should",
        "now",
    }

    def _extract_keywords(self, text: str) -> List[str]:
        """Tokenizes text, converts to lowercase, and removes punctuation and common stopwords."""
        words = re.findall(r"\b\w+\b", text.lower())
        return [w for w in words if w not in self.STOPWORDS]

    def compress(self, query: str, chunk: str) -> str:
        """Compresses a document chunk to retain only sentences containing query-relevant keywords.

        Uses local BM25 scoring.
        """
        if not chunk or not chunk.strip():
            return ""

        # 1. Segment chunk into sentences
        # Matches punctuation boundaries like . or ? or ! followed by whitespace
        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk) if s.strip()
        ]
        if not sentences:
            return ""

        # 2. Extract query keywords
        keywords = self._extract_keywords(query)
        if not keywords:
            # If no keywords are found (e.g., all stopwords), return original chunk
            return chunk

        # 3. Calculate sentence word lists and average length
        num_sentences = len(sentences)
        sentence_words = [
            re.findall(r"\b\w+\b", s.lower()) for s in sentences
        ]
        sentence_lengths = [len(words) for words in sentence_words]
        avg_sentence_len = (
            sum(sentence_lengths) / num_sentences if num_sentences > 0 else 1
        )

        # 4. Compute Document Frequency (DF) of query keywords across sentences in this chunk
        df = {}
        for kw in keywords:
            df[kw] = sum(1 for words in sentence_words if kw in words)

        # BM25 Hyperparameters
        k1 = 1.5
        b = 0.75

        # 5. Score sentences based on BM25
        scored_sentences = []
        for idx, sentence in enumerate(sentences):
            words = sentence_words[idx]
            doc_len = sentence_lengths[idx]
            score = 0.0

            for kw in keywords:
                if df[kw] == 0:
                    continue

                # Standard BM25 IDF formulation
                idf = np.log(
                    1.0 + (num_sentences - df[kw] + 0.5) / (df[kw] + 0.5)
                )

                # Term Frequency in sentence
                tf = words.count(kw)
                if tf > 0:
                    # BM25 TF adjustment formula
                    tf_component = (tf * (k1 + 1)) / (
                        tf
                        + k1
                        * (1.0 - b + b * (doc_len / avg_sentence_len))
                    )
                    score += idf * tf_component

            scored_sentences.append((idx, sentence, score))

        # Filter sentences: keep only sentences containing query keywords (score > 0)
        relevant = [item for item in scored_sentences if item[2] > 0]
        if not relevant:
            return ""

        # Sort descending by score to identify top sentences (cap at 5 to keep it concise)
        relevant.sort(key=lambda x: x[2], reverse=True)
        top_sentences = relevant[:5]

        # Sort back to original sentence index to preserve readability flow
        top_sentences.sort(key=lambda x: x[0])

        return " ".join([item[1] for item in top_sentences])


def get_compression_service() -> QueryFocusedCompressionService:
    """Dependency injection provider for QueryFocusedCompressionService."""
    return QueryFocusedCompressionService()
