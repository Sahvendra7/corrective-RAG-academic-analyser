"""
naive_rag_eval.py
--------------
Evaluates a baseline "Naive RAG" pipeline using RAGAS metrics.

RAGAS Metrics:
    - Faithfulness       : Is the answer grounded in retrieved context?
    - Answer Relevance   : Does the answer actually address the question?
    - Context Precision  : Are retrieved chunks relevant to the question?

Runs each question from eval_dataset.json through Naive RAG
(Retrieve -> Generate directly, without grading or web search),
collects the answers + retrieved contexts, then scores them with RAGAS.

Output:
    data/evaluation/naive_rag_results.json   — per-question scores
    data/evaluation/naive_rag_summary.json   — aggregate metrics
"""

import os
import sys
import types

# Add project root to sys.path so we can import src.*
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# 1. Segfault and Tracing protections
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 2. Surgical Patch for RAGAS internal Vertex bug
dummy_module = types.ModuleType('langchain_community.chat_models.vertexai')
class DummyVertexAI: pass
dummy_module.ChatVertexAI = DummyVertexAI
sys.modules['langchain_community.chat_models.vertexai'] = dummy_module

import json
import logging
import time
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

EVAL_DIR      = Path("data/evaluation")
DATASET_FILE  = Path("data/processed/eval_dataset.json")
RESULTS_FILE  = EVAL_DIR / "naive_rag_results.json"
SUMMARY_FILE  = EVAL_DIR / "naive_rag_summary.json"

DELAY_BETWEEN_QUESTIONS = 12   # Seconds between API calls for generation
DELAY_BETWEEN_GRADES    = 15   # Seconds between API calls for RAGAS grading

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data/evaluation/naive_rag_eval.log"),
    ],
)
logger = logging.getLogger(__name__)


# ── Load Eval Dataset ─────────────────────────────────────────────────────────

def load_eval_dataset() -> list[dict]:
    """Load the evaluation dataset prepared by prepare_qasper.py."""
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Eval dataset not found: {DATASET_FILE}\n"
            "Run prepare_qasper.py first."
        )
    with open(DATASET_FILE, "r") as f:
        dataset = json.load(f)
        
    # Cap the dataset at 30 questions as requested
    dataset = dataset[:30]
        
    logger.info(f"Loaded {len(dataset)} evaluation questions")
    return dataset


def load_existing_results() -> dict:
    """Load existing results to allow resuming interrupted evaluation."""
    if RESULTS_FILE.exists():
        with open(RESULTS_FILE, "r") as f:
            results = json.load(f)
        logger.info(f"Loaded {len(results)} existing results — will skip these")
        return results
    return {}


def save_results(results: dict):
    """Save per-question results to disk."""
    with open(RESULTS_FILE, "w") as f:
        json.dump(results, f, indent=2)


# ── Run Naive RAG Pipeline ────────────────────────────────────────────────────

def run_naive_rag_on_question(question: str) -> dict:
    try:
        from src.pipeline.state import CRAGState, SOURCE_FAISS
        from src.pipeline.nodes.retriever import retriever_node
        from src.pipeline.nodes.generator import generator_node

        state: CRAGState = {
            "query": question,
            "rewritten_query": "",
            "documents": [],
            "relevant_documents": [],
            "grade": "",
            "document_grades": [],
            "generation": "",
            "hallucination": False,
            "hallucination_reasoning": "",
            "retry_count": 0,
            "web_search_used": False,
            "source": "",
            "error": "",
        }

        # 1. Retrieve
        retriever_res = retriever_node(state)
        state.update(retriever_res)

        # 2. Naive: assume all are relevant
        state["relevant_documents"] = state.get("documents", [])

        # 3. Generate
        generator_res = generator_node(state)
        state.update(generator_res)

        answer = state.get("generation", "")
        documents = state.get("documents", [])
        contexts  = [doc["text"] for doc in documents if doc.get("text")]

        if not contexts:
            contexts = ["No context retrieved"]

        return {
            "answer"       : answer,
            "contexts"     : contexts,
            "source"       : SOURCE_FAISS,
            "grade"        : "naive",
            "hallucination": False,
            "retry_count"  : 0,
            "web_search"   : False,
            "error"        : "",
        }

    except Exception as e:
        logger.error(f"Naive RAG pipeline error: {e}")
        return {
            "answer"       : "",
            "contexts"     : ["Pipeline error"],
            "source"       : "error",
            "grade"        : "error",
            "hallucination": False,
            "retry_count"  : 0,
            "web_search"   : False,
            "error"        : str(e),
        }


# ── Collect Pipeline Outputs ──────────────────────────────────────────────────

def collect_pipeline_outputs(
    dataset: list[dict],
    existing_results: dict,
) -> dict:
    results  = dict(existing_results)
    total    = len(dataset)
    done     = len(existing_results)
    errors   = 0

    if total - done <= 0:
        logger.info("All questions already processed. Skipping generation.")
        return results

    logger.info(f"Running {total - done} questions through Naive RAG pipeline...")
    logger.info(f"(Skipping {done} already processed)")

    for i, qa in enumerate(dataset):
        question     = qa["question"]
        gold_answer  = qa["ground_truth"]
        paper_title  = qa["paper_title"]

        if question in results:
            continue

        logger.info(f"\n[{i+1}/{total}] {question[:70]}...")

        output = run_naive_rag_on_question(question)

        results[question] = {
            "question"    : question,
            "gold_answer" : gold_answer,
            "answer"      : output["answer"],
            "contexts"    : output["contexts"],
            "paper_title" : paper_title,
            "arxiv_id"    : qa.get("arxiv_id", ""),
            "source"      : output["source"],
            "grade"       : output["grade"],
            "hallucination": output["hallucination"],
            "retry_count" : output["retry_count"],
            "web_search"  : output["web_search"],
            "error"       : output["error"],
        }

        if output["error"]:
            errors += 1
            logger.warning(f"  Error: {output['error'][:80]}")
        else:
            logger.info(f"  Grade: {output['grade'].upper()}")
            logger.info(f"  Answer: {output['answer'][:80]}...")

        save_results(results)
        time.sleep(DELAY_BETWEEN_QUESTIONS)

    logger.info(f"\nPipeline collection complete")
    return results


# ── Build RAGAS Dataset ───────────────────────────────────────────────────────

def build_ragas_dataset(results: dict, eval_dataset: list[dict]) -> Dataset:
    valid_questions = {qa["question"] for qa in eval_dataset}
    questions    = []
    answers      = []
    contexts     = []
    ground_truth = []

    for question, result in results.items():
        if question not in valid_questions:
            continue
        if result.get("error") and not result.get("answer"):
            continue
        if not result.get("answer", "").strip():
            continue

        questions.append(question)
        answers.append(result["answer"])
        contexts.append(result["contexts"])
        ground_truth.append(result["gold_answer"])

    logger.info(f"Built RAGAS dataset with {len(questions)} valid results")

    return Dataset.from_dict({
        "question"    : questions,
        "answer"      : answers,
        "contexts"    : contexts,
        "ground_truth": ground_truth,
    })


# ── Run RAGAS Evaluation ──────────────────────────────────────────────────────

def run_ragas_evaluation(ragas_dataset: Dataset) -> dict:
    logger.info("Initializing Gemini Judge for RAGAS...")
    ragas_model_name = "gemini-3.1-flash-lite"
    
    eval_llm = ChatGoogleGenerativeAI(
        model=ragas_model_name,
        temperature=0.0,
        google_api_key=os.environ["GEMINI_API_KEY"]
    )
    eval_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    ragas_judge      = LangchainLLMWrapper(eval_llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(eval_embeddings)

    safe_answer_relevancy = AnswerRelevancy(strictness=1)
    safe_faithfulness = Faithfulness()
    safe_context_precision = ContextPrecision()
    safe_context_recall = ContextRecall()

    metrics = [safe_faithfulness, safe_answer_relevancy, safe_context_precision, safe_context_recall]

    logger.info(f"Running Naive RAGAS evaluation on {len(ragas_dataset)} questions...")
    
    from ragas.run_config import RunConfig
    run_config = RunConfig(max_workers=1, max_retries=10, max_wait=30)
    
    try:
        result = evaluate(
            dataset=ragas_dataset,
            metrics=metrics,
            llm=ragas_judge,
            embeddings=ragas_embeddings,
            raise_exceptions=False,
            run_config=run_config
        )
        df = result.to_pandas()
        return {
            "faithfulness"      : float(round(df["faithfulness"].mean(), 4)),
            "answer_relevancy"  : float(round(df["answer_relevancy"].mean(), 4)),
            "context_precision" : float(round(df["context_precision"].mean(), 4)),
            "context_recall"    : float(round(df["context_recall"].mean(), 4))
        }
    except Exception as e:
        logger.error(f"RAGAS evaluation failed: {e}")
        return {
            "faithfulness"      : 0.0,
            "answer_relevancy"  : 0.0,
            "context_precision" : 0.0,
            "context_recall"    : 0.0
        }


# ── Save Summary ──────────────────────────────────────────────────────────────

def save_summary(scores: dict, results: dict):
    total         = len(results)
    web_searches  = sum(1 for r in results.values() if r.get("web_search"))
    hallucinations= sum(1 for r in results.values() if r.get("hallucination"))
    errors        = sum(1 for r in results.values() if r.get("error"))
    retries       = sum(r.get("retry_count", 0) for r in results.values())

    grade_counts = {"relevant": 0, "ambiguous": 0, "irrelevant": 0, "error": 0}
    for r in results.values():
        grade = r.get("grade", "error")
        if grade in grade_counts:
            grade_counts[grade] += 1

    summary = {
        "ragas_scores": scores,
        "targets": {
            "faithfulness"      : 0.92,
            "answer_relevancy"  : 0.88,
            "context_precision" : 0.85,
            "context_recall"    : 0.80,
        },
        "targets_met": {
            metric: bool(scores.get(metric, 0) >= target)
            for metric, target in {
                "faithfulness"      : 0.92,
                "answer_relevancy"  : 0.88,
                "context_precision" : 0.85,
                "context_recall"    : 0.80,
            }.items()
        },
        "pipeline_stats": {
            "total_questions"   : total,
            "web_search_rate"   : round(web_searches / max(total, 1), 3),
            "hallucination_rate": round(hallucinations / max(total, 1), 3),
            "error_rate"        : round(errors / max(total, 1), 3),
            "avg_retries"       : round(retries / max(total, 1), 2),
            "grade_distribution": grade_counts,
        },
    }

    with open(SUMMARY_FILE, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Summary saved: {SUMMARY_FILE}")
    return summary


# ── Print Report ──────────────────────────────────────────────────────────────

def print_report(summary: dict):
    scores  = summary["ragas_scores"]
    targets = summary["targets"]
    met     = summary["targets_met"]
    stats   = summary["pipeline_stats"]

    print(f"\n{'='*60}")
    print(f"  NAIVE RAG EVALUATION REPORT")
    print(f"{'='*60}")
    print(f"\n  {'Metric':<25} {'Score':>8}  {'Target':>8}  {'Met?':>6}")
    print(f"  {'─'*53}")

    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        score  = scores.get(metric, 0)
        target = targets.get(metric, 0)
        icon   = "✅" if met.get(metric) else "❌"
        print(f"  {metric:<25} {score:>8.4f}  {target:>8.2f}  {icon:>6}")

    print(f"{'='*60}\n")


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    logger.info("Starting Naive RAG evaluation...")

    dataset          = load_eval_dataset()
    existing_results = load_existing_results()

    results = collect_pipeline_outputs(dataset, existing_results)
    ragas_dataset = build_ragas_dataset(results, dataset)

    if len(ragas_dataset) == 0:
        logger.error("No valid results to evaluate — check pipeline errors above")
        return

    scores = run_ragas_evaluation(ragas_dataset)
    summary = save_summary(scores, results)
    print_report(summary)

    logger.info("Naive RAG evaluation complete.")


if __name__ == "__main__":
    main()
