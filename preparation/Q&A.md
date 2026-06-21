## 1. Question

Why did you choose LangGraph for this project instead of standard LangChain Expression Language (LCEL) or a simple script?

### What the Interviewer Is Testing

Understanding of orchestration tools, state machines, and the architectural differences between linear execution and cyclical workflows.

### Strong Answer

I chose LangGraph because the Corrective RAG architecture is fundamentally non-linear. Standard LCEL is excellent for Directed Acyclic Graphs (DAGs)—like retrieving documents, passing them to a prompt, and generating an answer. 

However, CRAG requires conditional routing and cycles. For example, if the Grader node determines the retrieved documents are ambiguous, the pipeline routes to a Rewriter node, which rewrites the query, and then routes *back* to the Retriever node. You can't easily model that retry loop in a linear chain. LangGraph allowed me to define a clear state object (`CRAGState`) and explicitly map out conditional edges based on that state, making the complex flow highly readable and predictable.

The trade-off is that LangGraph introduces more boilerplate and a slightly steeper learning curve. If the project were just naive RAG, it would be over-engineered, but for agentic workflows, it was the right choice.

### Likely Follow-Up

How does LangGraph manage state between these nodes, and what happens if a node fails?

### Strong Follow-Up Direction

Explain the `CRAGState` dictionary/schema. Mention how each node receives the state, mutates it, and returns the update. Discuss wrapping node logic in `try/except` blocks to update an `error` key in the state, which the routing function can use to short-circuit the graph.

### Red Flags to Avoid

Claiming LangGraph is "faster" (it's orchestration, not performance) or failing to articulate the difference between a cyclic graph and a DAG.

---

## 2. Question

The current implementation uses a local FAISS index for vector storage. Why was this acceptable for the initial version, and what architecture would you use when document size and traffic increase?

### What the Interviewer Is Testing

Understanding of stateful versus stateless architecture, horizontal scalability, and database trade-offs.

### Strong Answer

Local FAISS was acceptable for the MVP because it has zero infrastructure dependencies, making it incredibly fast to set up and iterate on. I didn't need to provision cloud resources just to test the LangGraph logic.

However, the major trade-off is that FAISS stores the index locally on disk. If I need to scale the FastAPI backend horizontally across multiple pods to handle high traffic, each pod would have a disjointed, out-of-sync vector index. 

To make this production-ready for increased traffic and document size, I would migrate to a managed, distributed vector database like Qdrant, Pinecone, or Weaviate. This allows the FastAPI servers to remain completely stateless, meaning they can scale horizontally behind a load balancer, while the vector DB handles concurrent read/write operations independently.

### Likely Follow-Up

If you migrate to a managed vector DB, how do you handle vector DB latency?

### Strong Follow-Up Direction

Mention asynchronous database clients in FastAPI, caching frequent queries with Redis, and embedding the query concurrently with other preprocessing steps if possible.

### Red Flags to Avoid

Suggesting that we just put FAISS on an NFS drive (which leads to lock contention) or ignoring the stateless requirement of modern web backends.

---

## 3. Question

Your pipeline makes multiple sequential calls to the LLM (Grader, Rewriter, Generator, Hallucination Checker). This introduces high latency. How did you mitigate the user experience impact, and how could you optimize the backend latency itself?

### What the Interviewer Is Testing

Awareness of LLM latency constraints, asynchronous programming, and UX engineering.

### Strong Answer

To mitigate the UX impact, I implemented Server-Sent Events (SSE) via an asynchronous generator in the FastAPI backend (`generate_stream`). Instead of making the user wait 10 seconds staring at a blank screen, the API yields `node_update` events every time the LangGraph state transitions. The Streamlit frontend uses these events to show the agent's reasoning steps, like "Grading documents..." or "Searching the web...". This dramatically improves perceived latency.

To reduce actual backend latency, I would look at parallelization. Currently, if the Retriever fetches three documents, the Grader might evaluate them sequentially or in one giant prompt. We could use `asyncio.gather` to evaluate chunks concurrently. Additionally, utilizing faster, smaller LLMs (like Gemini Flash) for the Grader and Hallucination nodes, while reserving the larger, slower model (Gemini Pro) strictly for the final Generation step, would cut latency significantly.

### Likely Follow-Up

How exactly does FastAPI handle SSE, and what happens if a client disconnects mid-stream?

### Strong Follow-Up Direction

Explain that FastAPI returns a `StreamingResponse` wrapping an `async for` loop. If the client disconnects, `asyncio.CancelledError` is raised, allowing the server to gracefully halt execution and save LLM token costs.

### Red Flags to Avoid

Suggesting that caching will solve all latency (most queries are unique). 

---

## 4. Question

What happens in your system if the Tavily Web Search API goes down?

### What the Interviewer Is Testing

Understanding of failure handling, external dependencies, and system resilience.

### Strong Answer

Currently, the `web_search_node` relies directly on the Tavily API. If Tavily goes down or times out, that specific node will throw an exception. In the `graph.py` routing logic, I have an error fallback: if an error populates in the state, it short-circuits directly to the `generator_node`. 

The trade-off here is that the LLM will generate an answer based purely on its internal knowledge (or lack thereof) without the web context. It ensures the application doesn't completely crash for the user, but it compromises the "groundedness" guarantee of the system. 

To improve this for production, I would wrap the Tavily call in a retry mechanism with exponential backoff (e.g., using `tenacity`). If it ultimately fails, I would update the state to explicitly inform the Generator node that web search failed, so the LLM can apologize to the user rather than guessing the answer.

### Likely Follow-Up

How would you monitor external API failures like this?

### Strong Follow-Up Direction

Discuss implementing structured logging, injecting correlation IDs, and using APM tools (like Datadog or Sentry) to alert on high failure rates for the specific web search function.

### Red Flags to Avoid

Saying "the app crashes" (ignoring the try/except blocks) or suggesting building an entirely custom web scraper as a fallback.

---

## 5. Question

How do you evaluate whether the CRAG pipeline is actually performing better than a naive RAG system?

### What the Interviewer Is Testing

Understanding of LLM evaluation frameworks (Evals), metrics, and continuous testing.

### Strong Answer

I utilize tools like `deepeval` and `ragas` located in the `src/evaluation/` directory. You can't rely on vibes to test RAG. 

Specifically, I measure two main metrics: **Contextual Relevance** (are the retrieved documents actually useful?) and **Faithfulness** (is the final answer grounded in the retrieved context without hallucinations?). By running a golden dataset of test queries through both a naive linear RAG chain and my CRAG graph, I can quantitatively compare them. 

CRAG should show higher Contextual Relevance scores because the Grader filters out noise, and higher Faithfulness scores because the Hallucination checker acts as a final guardrail.

### Likely Follow-Up

What do you do when an evaluation metric regression is detected in CI/CD?

### Strong Follow-Up Direction

Explain that a regression indicates a prompt change, model drift, or a chunking strategy flaw. You would block the deployment, inspect the tracing logs (via LangSmith or similar), and isolate which node (Grader vs Generator) is failing.

### Red Flags to Avoid

Claiming you just read the outputs manually, or focusing entirely on unit tests for Python functions rather than LLM evals.

---

## 6. Question

Your `pdf_parser.py` and `chunker.py` scripts run as standalone processes. How would you integrate document ingestion into the core application to allow users to upload their own papers?

### What the Interviewer Is Testing

System design, asynchronous background processing, and separating API responsiveness from heavy compute workloads.

### Strong Answer

Currently, ingestion is an offline batch process, which is fine for an MVP with static data. If users upload PDFs via the FastAPI backend, we cannot parse and embed those documents synchronously in the HTTP request handler—it would block the server and result in a timeout.

I would implement an asynchronous queue architecture. The FastAPI endpoint would accept the PDF upload, save it to object storage (like AWS S3), publish an "UploadEvent" to a message broker (like Redis or RabbitMQ), and immediately return a `202 Accepted` with a task ID. 

A separate pool of background workers (e.g., Celery) would listen to the queue, download the PDF, run `PyMuPDF`, chunk the text, generate embeddings, and upsert them into the vector database. The frontend could then poll the API (or use WebSockets) to notify the user when the document is ready to be queried.

### Likely Follow-Up

How do you handle chunking failures or corrupted PDFs in that background worker?

### Strong Follow-Up Direction

Discuss implementing Dead Letter Queues (DLQ) for failed tasks, recording the failure state in a relational database, and surfacing that error back to the user via the API.

### Red Flags to Avoid

Suggesting processing the PDF directly inside the FastAPI route using `await` (it blocks the event loop for CPU-bound tasks).

---

## 7. Question

The Hallucination Checker node evaluates the generated answer. What does it actually do if it detects a hallucination?

### What the Interviewer Is Testing

Understanding of graph edge cases, guardrails, and user trust management.

### Strong Answer

Based on the `graph.py` logic, the hallucination node evaluates the generation against the retrieved context. However, rather than discarding the answer entirely or looping back infinitely, it annotates the state with a `hallucination: True` flag and provides reasoning. The graph then proceeds to `END`.

This was a deliberate trade-off to prevent infinite LLM loops and to control latency and costs. If the system fails to ground the answer, it’s better to pass the generated answer to the user along with a strict warning (e.g., a UI alert saying "Warning: This answer could not be fully verified against the source text") rather than returning an empty string. 

If strict compliance was required (e.g., in medical research), I would change the graph logic to route back to the Generator with explicit instructions to admit it doesn't know the answer.

### Likely Follow-Up

Is using the same LLM to check its own hallucinations effective?

### Strong Follow-Up Direction

Acknowledge that self-correction has limits. Recommend using a different, stricter model for the evaluator, or lowering the temperature specifically for the Hallucination node to make it more deterministic.

### Red Flags to Avoid

Claiming the LLM can perfectly detect its own hallucinations 100% of the time.

---

## 8. Question

You have an endpoint `POST /chat/stream` that is currently completely open. How would you secure this for a production deployment?

### What the Interviewer Is Testing

API security, authentication, authorization, and protecting costly LLM endpoints.

### Strong Answer

Currently, the endpoint is vulnerable to abuse, which could quickly drain Gemini and Tavily API quotas. 

For production, the immediate fix is implementing Authentication. I would integrate OAuth2 with JWTs (using a provider like Auth0 or Clerk) or issue dedicated API keys. I would add FastAPI dependency injection (e.g., `Depends(get_current_user)`) to validate the token on every request.

Furthermore, I would tie the rate limiting (currently handled globally by `slowapi` on IP addresses) to the authenticated user ID. This prevents a single malicious user from overwhelming the system, while ensuring that users sharing an IP address aren't unfairly blocked.

### Likely Follow-Up

How would you ensure that a user can only query their *own* uploaded documents?

### Strong Follow-Up Direction

Explain metadata filtering in the Vector Database. When embedding chunks, attach a `user_id` or `tenant_id` to the metadata. At query time, hardcode a metadata filter in the Retriever node so it only fetches vectors matching the authenticated user's ID.

### Red Flags to Avoid

Relying entirely on CORS for security, or suggesting that IP rate limiting is sufficient for billing/security.

---

## 9. Question

Explain the data model for `CRAGState`. Why are specific fields included, and how do they prevent state corruption during graph execution?

### What the Interviewer Is Testing

Data structures, state management in agentic workflows, and immutability.

### Strong Answer

`CRAGState` is a `TypedDict` that acts as the single source of truth passed between LangGraph nodes. It includes the `query`, retrieved `documents`, the `grade` from the evaluator, a `retry_count`, the final `generation`, and `hallucination` flags.

The inclusion of `retry_count` is critical. When the query is ambiguous, the graph routes to the Rewriter and back to the Retriever. Without `retry_count`, the graph could enter an infinite loop, exhausting API tokens. By incrementing this counter in the Rewriter node and checking it in the routing function, we enforce a strict circuit breaker.

To prevent state corruption, LangGraph manages state updates via reducers. When a node returns a dict, LangGraph merges it into the existing state. For fields like `documents`, it replaces the old list, ensuring that an updated query only operates on freshly retrieved context.

### Likely Follow-Up

What happens if multiple users query the system simultaneously? Does state bleed?

### Strong Follow-Up Direction

Explain that each request to FastAPI instantiates a fresh `initial_state` and executes the graph independently. Additionally, the `thread_id` config allows LangGraph to sandbox memory per conversation.

### Red Flags to Avoid

Confusing LangGraph state with global application state or database persistence.

---

## 10. Question

How does the API handle Cross-Origin Resource Sharing (CORS), and what is the risk of the current configuration?

### What the Interviewer Is Testing

Web security fundamentals, FastAPI middleware configuration.

### Strong Answer

In `server.py`, the `CORSMiddleware` is configured with `allow_origins=["*"]`. This is a classic MVP configuration that allows the Streamlit frontend running on any port (or any other client) to communicate with the FastAPI backend without browser security blocking it.

The risk in production is that any arbitrary domain can host a script that makes requests to this API. Since there is currently no authentication, malicious sites could piggyback on the API, burning through API quotas. 

Before deploying, `allow_origins` must be restricted strictly to the specific domain hosting the production frontend (e.g., `["https://my-crag-app.com"]`), and `allow_credentials` should be appropriately configured if we transition to cookie-based sessions.

### Likely Follow-Up

Does CORS protect against server-to-server API abuse?

### Strong Follow-Up Direction

No. Clarify that CORS is enforced by the *browser*. A script running via `cURL` or a backend server ignores CORS entirely, which is why API authentication (API keys/JWT) is the actual security boundary.

### Red Flags to Avoid

Believing that configuring CORS securely is a replacement for authentication.

---

## 11. Question

The `chunker.py` script splits PDFs into text chunks before embedding. How did you determine the optimal chunk size, and what happens if a chunk cuts off mid-sentence?

### What the Interviewer Is Testing

Understanding of RAG preprocessing, semantic boundaries, and retrieval precision.

### Strong Answer

Chunking strategy is one of the most critical factors in RAG performance. If chunks are too large, the embeddings become diluted, and the LLM context window gets stuffed with irrelevant text. If they are too small, you lose the semantic meaning required for the Retriever to find them.

While the exact chunk size is defined in the configuration, standard practice is to use LangChain's `RecursiveCharacterTextSplitter`. It mitigates mid-sentence cut-offs by splitting on semantic boundaries in a specific order: double newlines (paragraphs), single newlines, spaces, and finally characters. 

Additionally, we use a `chunk_overlap`. This ensures that if a concept spans across a splitting boundary, the overlap preserves the context in both chunks, preventing the LLM from receiving a fragmented, incomplete thought.

### Likely Follow-Up

If a paper has complex tables, how does standard text chunking handle it?

### Strong Follow-Up Direction

Acknowledge that standard text splitters destroy table formatting. Suggest that a production improvement would involve using vision models or specialized parsers (like Unstructured) to parse tables into Markdown or HTML before chunking.

### Red Flags to Avoid

Claiming that chunk size doesn't matter because Gemini has a massive context window (ignoring cost and retrieval precision issues).

---

## 12. Question

What is the biggest technical debt in the project right now, and how would you prioritize fixing it?

### What the Interviewer Is Testing

Self-awareness, prioritization, and understanding the difference between prototyping and production engineering.

### Strong Answer

The biggest technical debt is the lack of a cohesive, automated deployment strategy. Right now, the system relies on manual execution of ingestion scripts, a local FAISS index on disk, and manual starts for FastAPI and Streamlit. 

I would prioritize this as Critical because it prevents continuous integration and team collaboration. 

My immediate fix would be containerization. I would write a `Dockerfile` for the FastAPI backend and a separate one for the Streamlit UI, orchestrated via `docker-compose.yml`. This ensures environment consistency. Next, I would transition the local FAISS index to a lightweight containerized vector DB like Qdrant running in the same Docker network. This completely eliminates the "it works on my machine" problem.

### Likely Follow-Up

What about the manual ingestion scripts?

### Strong Follow-Up Direction

Classify it as High priority but secondary to Dockerization. Explain you would wrap the ingestion scripts into a CLI tool or a background cron job inside a worker container.

### Red Flags to Avoid

Pointing out minor stylistic code issues (like linting) while ignoring massive structural deployment blockers.

---

## 13. Question

If the user submits the query "What is the capital of France?", how will your CRAG pipeline process it?

### What the Interviewer Is Testing

Understanding of pipeline routing logic, domain constraints, and fallback mechanisms.

### Strong Answer

Because this is a general knowledge question unrelated to academic papers, the Retriever will query FAISS and return chunks that have low semantic similarity, or random chunks that happen to contain words like "capital" or "France".

The Grader node evaluates these documents against the query. It will recognize the documents do not answer the question and grade them as `irrelevant`. 

According to the `graph.py` routing logic, `grade=irrelevant` triggers the `web_search_node`. The agent will use Tavily to search the web for "What is the capital of France?", retrieve the correct context, pass it to the Generator, and output "Paris". 

This highlights the strength of CRAG: instead of hallucinating based on academic papers, it elegantly falls back to general web knowledge.

### Likely Follow-Up

Is it efficient to use a complex RAG pipeline for simple general knowledge queries?

### Strong Follow-Up Direction

Acknowledge it is inefficient. Suggest adding a lightweight "Query Router" node at the very beginning (before retrieval) to determine if a query requires local academic context or can be answered directly by the LLM.

### Red Flags to Avoid

Assuming the pipeline will fail or that FAISS will somehow return the right answer.

---

## 14. Question

What design patterns did you use to keep the FastAPI application clean and maintainable?

### What the Interviewer Is Testing

Backend engineering best practices, separation of concerns, and framework proficiency.

### Strong Answer

I heavily emphasized separation of concerns. In `server.py`, FastAPI is strictly responsible for HTTP transport, rate limiting, and CORS. It does not contain any business logic or LLM prompts. 

All the AI logic is encapsulated within the `src/pipeline/` module. The API simply invokes the graph via `astream()` and translates the LangGraph state events into Server-Sent Events formatting. 

Furthermore, data validation is handled strictly by Pydantic models (like `ChatRequest`). This ensures the API automatically rejects malformed requests (e.g., missing query strings) before they ever hit the expensive LangGraph pipeline. Finally, I initialized the graph object once at startup to avoid recompiling the state machine on every request.

### Likely Follow-Up

You mentioned initializing the graph once at startup. Are there memory leak risks with that?

### Strong Follow-Up Direction

Clarify that the *compiled graph definition* is cached globally, not the user state. User state is created per-request and garbage collected after the stream ends. 

### Red Flags to Avoid

Claiming FastAPI is an MVC framework, or putting LLM initialization logic inside the route handler.

---

## 15. Question

How does the query Rewriter node work, and why is it necessary?

### What the Interviewer Is Testing

Understanding of retrieval failure modes, prompt engineering, and iterative problem-solving.

### Strong Answer

Retrieval relies heavily on semantic similarity. If a user asks a poorly phrased question, or uses terminology different from the academic papers, FAISS might return documents that are tangentially related but ultimately unhelpful (graded as `ambiguous` by the Grader).

Instead of immediately falling back to web search, the Rewriter node gives the local knowledge base a second chance. It takes the original query and the context of the failure, and uses an LLM to generate a clearer, better-optimized search query. It then routes back to the Retriever to try again.

This is necessary because academic jargon is highly specific. A user might query "cancer meds," and the Rewriter can expand this to "oncology therapeutics" to pull better matches from the vector database.

### Likely Follow-Up

How do you prevent the Rewriter from changing the user's core intent?

### Strong Follow-Up Direction

Discuss careful prompt engineering in the Rewriter node, instructing it to expand terminology but strictly maintain original intent. Also, testing this edge case heavily using `ragas` metrics.

### Red Flags to Avoid

Assuming the Rewriter rewrites the *documents* rather than the *query*.

---

## 16. Question

What happens if the Gemini API changes its response format or experiences an outage? How brittle is your pipeline?

### What the Interviewer Is Testing

Dependency management, abstraction layers, and defensive programming.

### Strong Answer

Because I am using `langchain-google-genai`, I am somewhat insulated from minor API changes. LangChain acts as an abstraction layer, normalizing the inputs and outputs. 

However, if Gemini goes down completely, the pipeline is currently brittle—it will fail. To mitigate this, a production system should implement LLM fallback routing. Since LangChain provides a unified interface, I could wrap the LLM instantiation in a fallback mechanism. If the Gemini call times out, the system automatically routes the exact same prompt to an OpenAI or Anthropic model. This ensures high availability even during vendor outages.

### Likely Follow-Up

How easy is it to swap Gemini out entirely for a local model like Llama 3?

### Strong Follow-Up Direction

Explain that because of the LangChain abstraction, swapping to a local model via Ollama or vLLM requires changing only the `llm_factory.py` initialization, not the core prompt or graph logic. 

### Red Flags to Avoid

Writing custom `requests.post` calls to the Gemini API instead of using the SDK/LangChain wrappers, which increases brittleness.

---

## 17. Question

The current system appears to have no database other than FAISS. Where are chat histories stored, and how does the agent remember context across messages?

### What the Interviewer Is Testing

State persistence, memory management in conversational AI, and architecture scaling.

### Strong Answer

Currently, the architecture relies on LangGraph's internal memory persistence tied to a `thread_id` provided by the client. However, because there is no persistent backend database (like PostgreSQL or MongoDB) configured for the API, this memory only lives in the server's RAM (or local SQLite checkpoint saver if configured by LangGraph defaults). 

If the server restarts, or if the user hits a different worker process in a scaled deployment, the chat history is lost. 

To solve this for production, I would implement a centralized checkpointer. LangGraph supports external databases. I would configure it to save the `CRAGState` checkpoints to a PostgreSQL database keyed by `thread_id`. This allows the agent to recall conversation history perfectly regardless of which backend pod serves the request.

### Likely Follow-Up

If chat history grows indefinitely, how do you prevent context window exhaustion?

### Strong Follow-Up Direction

Discuss implementing a summarizing memory node that condenses old history, or strictly keeping only the last $K$ messages in the state passed to the LLM.

### Red Flags to Avoid

Claiming FAISS stores the chat history (FAISS only stores embeddings of the academic papers).

---

## 18. Question

How would you measure the cost of running this system in production?

### What the Interviewer Is Testing

FinOps awareness, token management, and understanding operational costs of AI.

### Strong Answer

Cost in an agentic RAG system is highly variable because the number of LLM calls depends on the graph routing. A "perfect" query requires three calls (Grade, Generate, Hallucination Check). A "poor" query triggers rewrites and web searches, consuming far more tokens.

To measure and control this, I would use LangSmith or an observability platform like Helicone. These tools track exact token usage per step in the LangGraph execution. 

I would calculate the average cost per query and monitor the routing distribution (e.g., 60% relevant, 30% rewritten, 10% web search). To optimize costs, I would swap the Grader and Hallucination nodes to a cheaper model, use embedding caching for frequent queries, and implement hard user rate limits.

### Likely Follow-Up

How does the Tavily web search impact cost?

### Strong Follow-Up Direction

Acknowledge Tavily is a separate SaaS cost on top of LLM tokens. Highlight the importance of the Grader node—it acts as a cost-saving gatekeeper, ensuring we only pay for Tavily searches when absolutely necessary.

### Red Flags to Avoid

Only tracking infrastructure costs (servers) while ignoring API token consumption, which is usually the primary expense.

---

## 19. Question

You chose to use Streamlit for the frontend. What are the limitations of this choice, and when would you migrate to a dedicated frontend framework like React?

### What the Interviewer Is Testing

Frontend vs backend boundaries, UI framework trade-offs, and scaling user experience.

### Strong Answer

Streamlit is incredible for rapidly prototyping AI applications. It allowed me to build a chat interface and parse Server-Sent Events with just a few lines of Python, perfectly complementing the FastAPI backend. 

However, Streamlit is fundamentally a server-side rendered application that relies on WebSockets for state updates. This results in heavy overhead, difficult UI customization, and a poor experience on mobile devices or slow networks. 

I would migrate to a dedicated frontend framework like React (Next.js) when the product requires complex state management (like distinct user workspaces, saved chat sessions, and fine-grained authentication flows), or when custom styling and custom interactive components become necessary for the brand experience.

### Likely Follow-Up

How would consuming the SSE stream differ in React compared to Streamlit?

### Strong Follow-Up Direction

In React, you would use the native browser `EventSource` API or a fetch stream reader inside a `useEffect` hook to parse the `data: {}` chunks, updating local component state to drive the UI.

### Red Flags to Avoid

Saying Streamlit is "just as good" as React for production consumer apps, or claiming Streamlit runs on the client-side.

---

## 20. Question

If you had an extra month to work on this project before launch, what specific architectural changes would you make?

### What the Interviewer Is Testing

Vision, architectural maturity, and the ability to critique one's own work objectively.

### Strong Answer

With an extra month, I would focus entirely on "Day 2 Operations" and scalability. 

First, I would rip out local FAISS and integrate a managed vector database like Qdrant to decouple storage from the application server. Second, I would add a PostgreSQL database to permanently store chat histories (via LangGraph checkpoints) and user accounts. Third, I would secure the API with JWT authentication. 

Finally, I would overhaul the ingestion pipeline. Instead of running standalone scripts, I would build a Celery worker architecture. Users could drop PDFs into an S3 bucket, which triggers an event that queues a background job to parse, chunk, and embed the document asynchronously, reporting progress back to the user via WebSockets.

### Likely Follow-Up

Which of those improvements presents the most risk?

### Strong Follow-Up Direction

The asynchronous ingestion pipeline. Managing background queues introduces challenges with distributed tracing, dead letter queues, and handling corrupted PDFs gracefully without crashing the worker pool.

### Red Flags to Avoid

Proposing adding more AI features (like voice or agents) instead of addressing fundamental reliability and scalability gaps.
