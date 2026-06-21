# Three-Minute Project Introduction

## Why

Naive Retrieval-Augmented Generation (RAG) systems have a major flaw: they blindly trust retrieved documents. If the vector database returns irrelevant context, the LLM hallucinates an answer. For academic researchers and students relying on scientific papers, hallucinations destroy trust. I built the Corrective RAG (CRAG) Academic Analyzer to solve this by introducing an evaluation step that grades context *before* generation, falling back to dynamic web searches if the local knowledge base falls short.

## What

The system is a fully autonomous AI research agent. The user asks a question via a Streamlit interface. Under the hood, the system queries a local FAISS database of parsed arXiv papers. Instead of immediately generating an answer, an LLM "Grader" evaluates the relevance of the retrieved chunks. If the context is ambiguous, it rewrites the query and tries again. If it’s entirely irrelevant, it triggers a Tavily web search to fetch external data. Finally, a hallucination checker ensures the generated response is strictly grounded in the context provided.

## How

At a high level, the architecture separates ingestion from serving. I used PyMuPDF and `sentence-transformers` to build a local FAISS index. The core API is built with FastAPI, but the most important engineering decision was orchestrating the agent using **LangGraph**. Standard LangChain chains are linear, but CRAG requires a cyclical state machine to allow for retries and conditional routing. 

One meaningful technical challenge was managing user experience during long response times. Because the pipeline makes three to four sequential LLM calls, latency is high. I solved this by implementing Server-Sent Events (SSE) in FastAPI, streaming LangGraph node updates in real-time so the frontend can display the agent's reasoning steps ("Grading...", "Searching Web...") while the user waits. 

A major trade-off I made was using local FAISS instead of a managed vector database. This prioritized speed of development and zero infrastructure dependencies, but it inherently limits horizontal scalability.

## What Now

The project is currently a robust MVP. Its largest limitation is the lack of authentication and its reliance on local file storage for the vector index, meaning it cannot easily be deployed to a multi-pod cloud environment. The most valuable next improvement would be migrating to a managed vector database like Qdrant and Dockerizing the stack. Ultimately, the project could evolve into a multi-tenant SaaS platform where research teams maintain distinct, isolated knowledge graphs.

---

## Thirty-Second Version

I built an AI research agent that implements the Corrective RAG framework. It prevents hallucinations by evaluating retrieved academic papers *before* generating answers. If the local FAISS vector database returns irrelevant context, the LangGraph state machine dynamically rewrites the query or falls back to a Tavily web search. The backend is a FastAPI server that streams the agent's internal reasoning steps to a Streamlit frontend via Server-Sent Events, providing a transparent, highly accurate research assistant.

## Key Points to Remember

- **LangGraph over LCEL:** Used for cyclical routing and state management.
- **Grader Node:** The core differentiator from naive RAG; prevents garbage-in, garbage-out.
- **SSE Streaming:** Masks high pipeline latency by showing reasoning steps.
- **Local FAISS Trade-off:** Great for MVP speed, bad for horizontal scaling.
- **Tavily Fallback:** Ensures the agent can answer questions beyond its local knowledge base.
