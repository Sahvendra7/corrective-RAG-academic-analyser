import sys, traceback
with open("latency_output.txt", "w") as f:
    f.write("Starting script\n")

try:
    import time
    from src.vectorstore.faiss_store import FAISSStore

    def run_benchmark():
        with open("latency_output.txt", "a") as f:
            f.write("Loading FAISS store...\n")
        store = FAISSStore(load_existing=True)
        if store.index is None:
            with open("latency_output.txt", "a") as f:
                f.write("FAISS index not found. Building it now...\n")
            store.build()
        
        with open("latency_output.txt", "a") as f:
            f.write("Warming up...\n")
        store.search("what is corrective RAG?", top_k=5)
        
        queries = [
            "How does corrective RAG improve retrieval quality?",
            "What are the best practices for prompt engineering?",
            "Explain the architecture of a vision transformer.",
            "How is FAISS used for vector search?",
            "Can you describe the process of L2 normalization?",
            "What is the impact of hybrid search on recall?",
            "Provide a summary of the latest advancements in LLMs.",
            "How do you evaluate a RAG system?",
            "What is the role of BM25 in this architecture?",
            "Are there any memory leaks associated with this?"
        ]
        
        with open("latency_output.txt", "a") as f:
            f.write(f"Running benchmark on {len(queries)} queries...\n")
        latencies = []
        
        for q in queries:
            start = time.perf_counter()
            store.search(q, top_k=5)
            end = time.perf_counter()
            latencies.append((end - start) * 1000)
            
        avg_latency = sum(latencies) / len(latencies)
        
        with open("latency_output.txt", "a") as f:
            f.write("\n--- Results ---\n")
            for i, latency in enumerate(latencies):
                f.write(f"Query {i+1}: {latency:.2f} ms\n")
            f.write(f"\nAverage Retrieval Latency: {avg_latency:.2f} ms\n")

    run_benchmark()
except Exception as e:
    with open("latency_output.txt", "a") as f:
        f.write(f"Exception: {e}\n")
        traceback.print_exc(file=f)
