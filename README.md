# Web Search Agent

A production-grade, local RAG-powered web search agent built with FastAPI, Trafilatura, local sentence-transformers embeddings, NumPy similarity ranking, sentence-level BM25 compression, and Gemini 2.5 Flash.

## Core Technologies & Libraries

The system utilizes the following stack of technologies and libraries:

* **FastAPI**: Core framework for constructing high-performance, asynchronous REST API endpoints.
* **Uvicorn**: High-performance ASGI server implementation to run the application locally.
* **google-genai**: Official SDK for integrating Google Gemini 2.5 Flash, leveraging strict context instructions and system prompting.
* **sentence-transformers**: Local deep learning text-embedding models running model weights locally (singleton loading for `BAAI/bge-small-en-v1.5`).
* **langchain-text-splitters**: Used `RecursiveCharacterTextSplitter` to perform overlapping semantic chunking.
* **NumPy**: Powering vectorized array manipulations to compute cosine similarity rankings.
* **Trafilatura**: Advanced HTML text extraction and content mining library to fetch clean body texts.
* **Httpx**: Fast, asynchronous HTTP client to fetch web content from external sources concurrently.
* **Structlog**: High-performance, structured logging to support detailed JSON trace analysis.
* **Tenacity**: Advanced retry utility to handle transient HTTP errors and rate limits gracefully.
* **uv**: Used as the lightning-fast Python package resolver, installer, and workspace compiler.

---

## Project Structure

Below is the directory layout and overview of components in the project:

```text
web-search-agent/
├── .env                     # Local environment configuration file (API keys, etc.)
├── .env.example             # Example environment template
├── pyproject.toml           # Python dependencies and project package configuration
├── uv.lock                  # UV package lock file
├── README.md                # Project documentation (this file)
└── app/                     # Main application directory
    ├── main.py              # FastAPI application entry point, lifecycle events, and logging middleware
    ├── agents/              # Autonomous agent definitions
    │   ├── base.py          # Base agent class definition
    │   └── search_agent.py  # WebSearchAgent executing search, extraction, and Q&A steps
    ├── core/                # Core configurations
    │   ├── settings.py      # Environment variables and configurations loader via Pydantic
    │   ├── logger.py        # Structured log configuration
    │   └── exceptions.py    # Custom domain exceptions
    ├── routes/              # HTTP routers and endpoint definitions
    │   ├── router.py        # Root endpoint router coordinator
    │   └── search.py        # Main POST /search API router
    ├── schemas/             # Request/Response validation schemas
    │   ├── responses.py     # Generic API Success/Error schema wrappers
    │   └── search.py        # Search input and output schemas
    └── services/            # Pipeline and RAG business logic services
        ├── chunking.py      # Splits documents using RecursiveCharacterTextSplitter
        ├── embedding.py     # Singleton sentence-transformers local model embeddings
        ├── similarity.py    # NumPy vectorized cosine similarity search
        ├── retriever.py     # Slices and returns top-K ranked chunks
        ├── deduplication.py # Checks pairwise similarity and drops redundant chunks
        ├── compression.py   # Sentence-level BM25 query keyword text compressor
        ├── merger.py        # Merges chunks with source attribution headers
        ├── pipeline.py      # ContextProcessingPipeline orchestrator
        ├── reducer.py       # Asynchronous thread wrapper executing context processing
        ├── search.py        # Upstream Google Search API provider wrapper
        ├── fetcher.py       # Concurrent web page downloader
        └── extractor.py     # Article core content extraction
```

---

## Architecture Overview

```mermaid
graph TD
    Client[Client POST /api/search] --> Route[FastAPI Search Router]
    Route --> Agent[WebSearchAgent]
    Agent --> Search[SearchAPI.io Service]
    Search --> Fetcher[Concurrent Web Page Fetcher]
    Fetcher --> Extractor[Content Extractor]
    Extractor --> Pipeline[Context Processing Pipeline]
    
    subgraph Context Processing Pipeline
        Pipeline --> Chunking[1. Chunking: RecursiveCharacterTextSplitter]
        Chunking --> Embeddings[2. Embeddings: BAAI/bge-small-en-v1.5]
        Embeddings --> Similarity[3. Similarity Ranking: Cosine Similarity]
        Similarity --> TopK[4. Top-K Selection: Retrieve Top 5 Chunks]
        TopK --> Deduplication[5. Deduplication: Filter Chunks > 0.90 Similarity]
        Deduplication --> BM25[6. Compression: Sentence-level BM25 Filtering]
        BM25 --> Merger[7. Merger: Attributed Context Assembler]
    end
    
    Pipeline --> Gemini[Gemini Service: 2.5 Flash]
    Gemini --> Client
```

---

## How the Agent Works: Step-by-Step Workflow

The end-to-end execution flow of the search agent is structured into 12 logical steps:

### Phase 1: Request & Ingestion
1. **Query Ingestion**: The client sends a `POST` request to the `/api/search` endpoint containing the search `query` string.
2. **FastAPI Routing**: The FastAPI router maps the request to `run_search_post` and resolves dependencies via class injection.

### Phase 2: Retrieval & Content Extraction
3. **Web Search**: The `SearchService` executes a Google Search query via searchapi.io and returns the raw search results (metadata, titles, and URLs).
4. **Concurrent Page Fetching**: The `WebPageFetcher` initiates concurrent HTTP requests using `httpx` to retrieve the raw HTML content of the target URLs.
5. **Main Text Extraction**: The `ContentExtractor` cleans the retrieved HTML using Trafilatura, stripping out navigation menus, footers, scripts, and sidebars, returning the core article text.

### Phase 3: The Context Processing Pipeline
6. **Structured Chunking**: The `ChunkingService` splits the extracted texts into overlapping chunks using `RecursiveCharacterTextSplitter` (default size: `1000`, overlap: `200`) and outputs `DocumentChunk` objects tracking source metadata.
7. **Semantic Embedding**: The `EmbeddingService` loads the `BAAI/bge-small-en-v1.5` model locally via `sentence-transformers` and computes dense vector representations for the query and all chunks.
8. **Similarity Ranking**: The `SimilaritySearchService` calculates cosine similarity scores between the query vector and chunk vectors using NumPy matrix operations, sorting them descending.
9. **Top-K Retrieval**: The `TopKRetriever` slices the ranked results to select the top 5 chunks.
10. **Semantic Deduplication**: The `ChunkDeduplicationService` computes a pairwise similarity matrix across the top 5 chunks and filters out redundant/overlapping text segments (similarity threshold > `0.90`), keeping the higher ranked chunks.
11. **Query-Focused BM25 Compression**: The `QueryFocusedCompressionService` tokenizes query keywords and computes sentence-level BM25 scores on the chunks locally, filtering out sentences that lack query relevance (score = 0).
12. **Context Merger & Attribution**: The `ContextMergerService` groups the compressed excerpts by source URL, appends structured Markdown headers, checks maximum context length limit (default `2000` characters), and assembles the final prompt context.

### Phase 4: Answer Generation
13. **Gemini Invocation**: The `GeminiService` receives the query and the final optimized context, utilizing `gemini-2.5-flash` with strict system instructions to generate a factual, citation-referenced answer.
14. **Structured API Response**: The router returns the final response JSON containing exactly `urls`, `query`, `ai_answer`, and `summary`.

---

## Local Setup & Configuration

### Prerequisites
- Python 3.13+
- [uv](https://github.com/astral-sh/uv) (fast Python package installer and manager)

### Environment Variables
Configure the following keys in a `.env` file in the root directory:
```env
# Server
ENVIRONMENT="development"
LOG_LEVEL="INFO"

# Upstream search key
SERPAPI_API_KEY="your-searchapi-io-api-key"

# Generative AI model key
GEMINI_API_KEY="your-google-gemini-api-key"
```

### Run Server
Start the local FastAPI development server:
```bash
uv run uvicorn app.main:app --reload
```

---

## Running Tests

Verify the services and pipeline using the local unit and integration tests:

### Context Pipeline Tests
```bash
PYTHONPATH=. uv run python .gemini/antigravity-ide/brain/ee25066b-8357-4e39-9119-05283b494d37/scratch/test_pipeline.py
```

### Endpoints Integration Tests
```bash
PYTHONPATH=. uv run python .gemini/antigravity-ide/brain/ee25066b-8357-4e39-9119-05283b494d37/scratch/test_endpoints.py
```

---

## Author

Created by **Hamza Yameen**. Connect with me:

* **Website**: [hamzayameen.com](https://www.hamzayameen.com/)
* **LinkedIn**: [linkedin.com/in/hamza-yameen](https://www.linkedin.com/in/hamza-yameen/)
* **GitHub**: [github.com/hamza-yameen](https://github.com/hamza-yameen)

