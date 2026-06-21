# Project Overview

The Corrective Retrieval Augmented Generation (CRAG) Academic Paper Analyzer is an advanced AI agent designed to answer queries based on academic papers. It solves the problem of hallucinations and insufficient context in naive RAG systems by implementing a corrective feedback loop (evaluating relevance and falling back to web searches). It is intended for researchers and students. The project appears to be a robust MVP or portfolio project demonstrating advanced LangGraph and RAG orchestration patterns.

## 1. Executive Summary

The CRAG Academic Analyzer is a specialized RAG system that ingests academic papers and uses a LangGraph-based state machine to accurately answer user questions. Unlike naive RAG systems, it evaluates the relevance of retrieved documents (using a Grader node) and can dynamically rewrite queries or trigger a Tavily web search if the local knowledge base is insufficient.

The main workflow involves data ingestion via PyMuPDF and FAISS, followed by a LangGraph pipeline that retrieves, grades, routes, generates, and checks for hallucinations. The backend is built with FastAPI, providing Server-Sent Events (SSE) for real-time streaming, and the frontend is a Streamlit application.

The most important engineering decisions include using LangGraph for stateful workflow orchestration instead of standard LangChain chains, and decoupling the vector store (FAISS) from the LLM generation step to allow for dynamic web fallback. 

Current strengths include a well-structured pipeline, robust error handling, and a clear separation of concerns. The most important limitations are the reliance on local FAISS (which may not scale horizontally without a dedicated vector database) and the synchronous blocking nature of the current document parsing script.

## 2. Problem Statement

Naive RAG systems often suffer from hallucinations when retrieved documents do not contain the answer, or when retrieval fails due to poorly phrased queries. The CRAG analyzer solves this by evaluating retrieved context *before* generation. If the context is poor, it corrects the retrieval process by either rewriting the query or fetching external information via a web search.

This matters because academic researchers require high-fidelity, grounded answers; hallucinations in academic contexts destroy trust. The project assumes users are asking domain-specific questions related to the ingested arXiv papers.

## 3. Target Users and Use Cases

**Primary Users:** Academic researchers, students, and professionals needing to query dense scientific literature.
**Admin/Operational Users:** (Inferred) System administrators who trigger the ingestion pipeline to update the local FAISS index.

**Main Use Cases:**
- Querying local academic papers for specific methodology details.
- Automatically falling back to web search when a paper doesn't cover a recent development.
- Visualizing the reasoning graph of the agent to understand *why* it gave a specific answer.

## 4. Core User Journey

```mermaid
sequenceDiagram
    participant User
    participant Streamlit (UI)
    participant FastAPI (API)
    participant LangGraph (Pipeline)
    participant FAISS (Vector DB)
    participant Tavily (Web)
    participant Gemini (LLM)

    User->>Streamlit (UI): Submits query
    Streamlit (UI)->>FastAPI (API): POST /chat/stream
    FastAPI (API)->>LangGraph (Pipeline): Invokes graph with query
    LangGraph (Pipeline)->>FAISS (Vector DB): Retrieves documents
    FAISS (Vector DB)-->>LangGraph (Pipeline): Returns text chunks
    LangGraph (Pipeline)->>Gemini (LLM): Grades documents (Relevant/Irrelevant)
    alt Irrelevant Context
        LangGraph (Pipeline)->>Tavily (Web): Performs web search
        Tavily (Web)-->>LangGraph (Pipeline): Returns web context
    end
    LangGraph (Pipeline)->>Gemini (LLM): Generates answer
    LangGraph (Pipeline)->>Gemini (LLM): Checks for hallucinations
    LangGraph (Pipeline)-->>FastAPI (API): Streams SSE updates
    FastAPI (API)-->>Streamlit (UI): Yields chunks
    Streamlit (UI)-->>User: Displays real-time answer
```

- The user submits a question in the Streamlit UI.
- The UI calls the FastAPI SSE endpoint (`/chat/stream`).
- The LangGraph pipeline retrieves chunks from FAISS.
- A Grader node uses Gemini to evaluate chunk relevance.
- If irrelevant/ambiguous, a Rewriter node modifies the query or a Web Search node queries Tavily.
- The Generator node uses Gemini to produce the final answer.
- The Hallucination node verifies grounding.
- Results are streamed back to the user.

## 5. Feature Breakdown

- **Document Ingestion (Implemented):** `arxiv_downloader.py`, `pdf_parser.py`, and `chunker.py` handle fetching and preparing text. Fits into the admin journey for setting up the knowledge base.
- **Stateful CRAG Pipeline (Implemented):** The core `graph.py` orchestrates Retriever, Grader, Rewriter, Web Search, Generator, and Hallucination checker.
- **SSE Streaming (Implemented):** `server.py` uses asynchronous generators to stream node updates to the UI, improving perceived latency.
- **Evaluation (Partially Implemented/Stubbed):** The `src/evaluation/` directory uses `deepeval` and `ragas` for benchmarking, though exact test coverage isn't fully visible without running the suite.

## 6. Technology Stack

| Layer | Technology | Where It Is Used | Why It Fits | Trade-Offs |
| ----- | ---------- | ---------------- | ----------- | ---------- |
| Frontend | Streamlit | `ui/app.py` | Rapid prototyping for AI apps | Harder to customize heavily compared to React/Next.js |
| Backend | FastAPI | `src/api/server.py` | High performance, native async for SSE | Requires careful event loop management |
| Orchestration | LangGraph | `src/pipeline/graph.py` | Cyclic graphs and state management | Steeper learning curve than standard chains |
| LLM | Google Gemini | Grader, Generator, etc. | Fast, high quality, large context | Vendor lock-in (though LangChain abstracts it) |
| Vector DB | FAISS (CPU) | `src/vectorstore/` | Fast, local, easy to setup | Not distributed; state is stored locally |
| Web Search | Tavily API | `src/pipeline/nodes/web_search.py` | Optimized for LLM RAG pipelines | Additional third-party dependency |

## 7. High-Level Architecture

```mermaid
flowchart LR
    User -->|Queries| StreamlitUI
    StreamlitUI -->|SSE Stream| FastAPI
    FastAPI -->|State| LangGraph
    LangGraph -->|Retrieve| FAISS
    LangGraph -->|Evaluate/Generate| GeminiAPI
    LangGraph -->|Fallback| TavilyAPI
    
    subgraph Ingestion
    ArXiv --> PyMuPDF
    PyMuPDF --> Chunker
    Chunker --> SentenceTransformers
    SentenceTransformers --> FAISS
    end
```

## 8. Module and Folder Map

| Path | Responsibility | Important Notes |
| ---- | -------------- | --------------- |
| `src/pipeline/graph.py` | Core LangGraph state machine | The most important file. Defines routing logic. |
| `src/api/server.py` | FastAPI backend | Handles SSE streaming and rate limiting. |
| `src/ingestion/` | Data pipeline | Independent scripts for downloading and chunking. |
| `src/vectorstore/` | FAISS integration | Manages local index and `sentence-transformers`. |
| `ui/` | Streamlit frontend | Consumes the FastAPI stream. |

## 9. Data Model

- **CRAGState:** The central state dictionary passed between LangGraph nodes.
  - `query` (str): The current query.
  - `documents` (list): Retrieved chunks.
  - `grade` (str): Output of the grader ('relevant', 'ambiguous', 'irrelevant').
  - `retry_count` (int): Number of times the query has been rewritten.
  - `generation` (str): The final generated answer.
  - `hallucination` (bool): Flag indicating if the answer is grounded.

## 10. API and Interface Design

- **Endpoint:** `POST /chat/stream`
- **Payload:** `{"query": "string", "thread_id": "string", "force_web_search": bool}`
- **Response:** `text/event-stream` (SSE) yielding JSON payloads like `{"event": "node_update", "node": "grader", "state_updates": {...}}`.
- **Rate Limiting:** 10 requests per minute implemented via `slowapi`.

## 11. Authentication and Authorization

- **Current State:** The repository does not implement user authentication (no JWTs, sessions, or roles). 
- **Missing Safeguards:** Anyone with network access to the FastAPI server can invoke the LLM, potentially exhausting API quotas. Production readiness requires adding API keys or OAuth2 to the FastAPI routes.

## 12. Important Engineering Decisions

### Decision: Using LangGraph over linear LangChain LCEL
- **Evidence:** `src/pipeline/graph.py`
- **Likely Reason:** CRAG requires cyclical routing (e.g., rewriting the query and returning to the retriever). LCEL is linear; LangGraph allows state machines.
- **Trade-Off:** Introduces complexity in state management and node definition.

### Decision: Local FAISS vs Managed Vector DB
- **Evidence:** `faiss-cpu` in `pyproject.toml` and `src/vectorstore/`
- **Likely Reason:** Zero infrastructure dependency. Runs immediately locally for MVP.
- **Trade-Off:** Cannot scale across multiple backend pods; index is local to the filesystem.

### Decision: Streaming Node Updates via SSE
- **Evidence:** `generate_stream()` in `src/api/server.py`
- **Likely Reason:** RAG pipelines are slow (multiple LLM calls). SSE provides UX feedback ("Grading...", "Searching Web...") while waiting for the final answer.
- **Trade-Off:** Requires careful parsing on the Streamlit frontend.

### Decision: Separating Ingestion from the API
- **Evidence:** `src/ingestion/` scripts run independently from FastAPI.
- **Likely Reason:** Ingestion is a slow, batch process. Keeping it out of the API avoids blocking requests.
- **Trade-Off:** Requires manual execution or a separate cron job.

## 13. Reliability and Failure Handling

- **Failure points:** Gemini API rate limits, Tavily downtime, FAISS index corruption.
- **Handling:** `server.py` wraps graph execution in a `try/except` block, yielding an error event to the client rather than crashing the server. `graph.py` short-circuits to the generator if an error is present in the state.
- **Missing:** Automatic retries for rate-limited API calls to Gemini (assuming LangChain's default retry isn't strictly configured here).

## 14. Performance and Scalability

- **Bottlenecks:** The critical path is sequential: Retrieve -> LLM Grade -> LLM Generate -> LLM Hallucination Check. This results in high latency.
- **Concurrency:** FastAPI's `async for` handles concurrent users well, but FAISS and local `sentence-transformers` inference might block the thread if not carefully offloaded to thread pools.
- **Scalability Constraint:** The local FAISS index prevents horizontal scaling of the API.

## 15. Security and Privacy Review

- **Weaknesses:** No authentication. API endpoints are completely open.
- **Injection Risks:** Standard prompt injection is possible since user input is passed directly to the LLM.
- **Data Exposure:** Ingested papers are stored locally; if the machine is compromised, the data is compromised.
- **Rate Limiting:** Implemented correctly via `slowapi` to prevent basic abuse.

## 16. Testing and Quality Strategy

- **Strategy:** `tests/` directory exists with `pytest` in `pyproject.toml`. 
- **Evaluation:** The use of `deepeval` and `ragas` in `src/evaluation/` is excellent for quantitatively measuring RAG performance (faithfulness, context relevance).
- **Missing:** End-to-end tests involving the frontend, or mocked LLM calls for CI/CD pipelines.

## 17. Deployment and Operations

- **Current State:** Designed for local execution (`uvicorn src.api.server:app`).
- **Missing:** No Dockerfile or `docker-compose.yml` visible in the immediate list. No CI/CD pipelines (e.g., GitHub Actions).

## 18. Current Strengths

- **Clear Architecture boundaries:** `api/`, `pipeline/`, `vectorstore/`, and `ingestion/` are strictly separated.
- **Advanced UX:** Utilizing SSE to surface agent reasoning steps to the user via Streamlit.
- **Robust Pipeline:** The graph explicitly handles ambiguous edge cases with a retry counter (`MAX_RETRIES`).

## 19. Current Limitations and Technical Debt

- **Critical:** Lack of authentication means it cannot be deployed publicly without quota exhaustion risks.
- **High:** FAISS is local, making cloud deployment difficult without persistent volume claims.
- **Medium:** Sequential LLM calls create high latency. 
- **Low:** Ingestion is manual via scripts.

## 20. Production Readiness Gap

To reach production, the system needs:
1. **Dockerization:** A `Dockerfile` and `docker-compose.yml`.
2. **Auth:** API key validation or OAuth middleware in FastAPI.
3. **Cloud Vector DB:** Migrating from FAISS to Pinecone, Qdrant, or Weaviate.
4. **Asynchronous Ingestion:** A Celery or Redis Queue for processing new PDFs in the background.

## 21. Improvement Roadmap

### Immediate: Next 1–2 Weeks
- Dockerize the application.
- Add basic API Key authentication to FastAPI.

### Near Term: Next 1–2 Months
- Migrate to a managed Vector DB (e.g., Pinecone or Qdrant) for scalable deployments.
- Implement streaming for the final generation token-by-token, not just node updates.

### Medium Term: Next 3–6 Months
- Implement a user-facing document upload endpoint with Celery background tasks for ingestion.
- Parallelize Grader nodes if multiple documents are retrieved.

## 22. Metrics That Should Be Tracked

- **Latency:** Time-to-first-token and total pipeline execution time.
- **Routing Metrics:** Percentage of queries routed to Tavily web search vs local retrieval.
- **Quality (Ragas):** Hallucination rates caught by the hallucination node.
- **Cost:** API token usage per query.

## 23. Key Project Stories for Interviews

1. **The Orchestration Decision:** Choosing LangGraph over LCEL to handle the cyclical nature of query rewriting and grading, allowing for a dynamic fallback loop.
2. **UX Engineering:** Implementing SSE in FastAPI to stream node updates so the user isn't staring at a loading spinner for 10 seconds during the multi-step LLM process.
3. **Quality vs Latency:** The trade-off of introducing Grader and Hallucination nodes. It increases accuracy significantly but at the cost of 2-3 extra LLM calls, increasing overall latency.

## 24. Facts, Inferences, and Assumptions

### Verified from the Repository
- Uses FastAPI, LangGraph, Streamlit, FAISS, Tavily, Gemini.
- Implements SSE streaming in the `/chat/stream` endpoint.
- Contains a 6-node LangGraph pipeline (Retriever, Grader, Rewriter, Web Search, Generator, Hallucination Checker).

### Strongly Inferred
- The system is currently an MVP/Portfolio project run locally, due to the lack of Dockerfiles and local FAISS dependency.

### Assumptions Requiring Confirmation
- Assumes that the evaluation scripts (`ragas`/`deepeval`) are passing and that hallucination rates are actually lowered in practice.
- Assumes Gemini API context windows are sufficiently large for the chunk sizes configured in `chunker.py`.
