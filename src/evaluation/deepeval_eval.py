"""
deepeval_eval.py
-----------------
Evaluates the CRAG pipeline using DeepEval metrics.

DeepEval Metrics:
    - Hallucination  : Does the answer contain fabricated claims?
    - Answer Relevancy: Does the answer address the question?
    - Faithfulness   : Is the answer supported by retrieved context?
    - Contextual Relevancy: Are retrieved chunks relevant?

Runs each question from eval_dataset.json through the CRAG pipeline,
collects answers + contexts, then scores with DeepEval.

Output:
    data/evaluation/deepeval_results.json  — per-question scores
    data/evaluation/deepeval_summary.json  — aggregate metrics

Usage:
    cd ~/Desktop/CRAG
    conda activate crag-env
    python src/evaluation/deepeval_eval.py
"""

import json
import logging
import time
import os
from pathlib import Path
from dotenv import load_dotenv

# Load env variables for API keys
load_dotenv()

from deepeval import evaluate as deepeval_evaluate
from deepeval.metrics import (
    HallucinationMetric,
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
)
from deepeval.test_case import LLMTestCase
from deepeval.models.base_model import DeepEvalBaseLLM
from langchain_google_genai import ChatGoogleGenerativeAI

# ── Config ────────────────────────────────────────────────────────────────────

EVAL_DIR      = Path("data/evaluation")
EVAL_DIR.mkdir(parents=True, exist_ok=True)
DATASET_FILE  = Path("data/processed/eval_dataset.json") # Updated path to match existing project structure
RESULTS_FILE  = EVAL_DIR / "deepeval_results.json"
SUMMARY_FILE  = EVAL_DIR / "deepeval_summary.json"

HALLUCINATION_THRESHOLD      = 0.5
ANSWER_RELEVANCY_THRESHOLD   = 0.7
FAITHFULNESS_THRESHOLD       = 0.7
CONTEXTUAL_RELEVANCY_THRESHOLD = 0.7

DELAY_BETWEEN_QUESTIONS = 2   # Seconds between API calls

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data/evaluation/deepeval_eval.log"),
    ],
)
logger = logging.getLogger(__name__)

# ── Custom Gemini Judge ───────────────────────────────────────────────────────

class GeminiJudge(DeepEvalBaseLLM):
    def __init__(self, model_name="gemini-3.1-flash-lite"):
        logger.info(f"Using judge model: {model_name}")
        self.model = ChatGoogleGenerativeAI(
            model=model_name, 
            temperature=0, 
            google_api_key=os.environ.get("GEMINI_API_KEY")
        )

    def load_model(self):
        return self.model

    def generate(self, prompt: str) -> str:
        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        # Retry with exponential backoff for rate limits (429)
        import asyncio
        from google.api_core.exceptions import ResourceExhausted
        
        max_retries = 8
        base_delay = 45 # Extreme backoff for 15 RPM limits

        
        for attempt in range(max_retries):
            try:
                res = await self.model.ainvoke(prompt)
                return res.content
            except ResourceExhausted as e:
                if attempt == max_retries - 1:
                    raise e
                
                # We hit the 15 RPM limit. Back off heavily.
                sleep_time = base_delay * (2 ** attempt)
                logger.warning(f"API Rate limit hit. Retrying in {sleep_time}s (Attempt {attempt+1}/{max_retries})")
                await asyncio.sleep(sleep_time)
            except Exception as e:
                raise e

    def get_model_name(self):
        return "Gemini-3.1-Flash-Lite"


# ── Load Dataset ──────────────────────────────────────────────────────────────

def load_eval_dataset() -> list[dict]:
    """Load evaluation dataset prepared by prepare_qasper.py."""
    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Eval dataset not found: {DATASET_FILE}\n"
            "Run prepare_qasper.py first."
        )
    with open(DATASET_FILE, "r") as f:
        dataset = json.load(f)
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


# ── Run CRAG Pipeline ─────────────────────────────────────────────────────────

def run_crag_on_question(question: str) -> dict:
    """
    Run a single question through the CRAG pipeline.
    """
    try:
        from src.pipeline.graph import run_query

        state    = run_query(question, verbose=False)
        answer   = state.get("generation", "")
        documents= state.get("documents", [])
        contexts = [doc["text"] for doc in documents if doc.get("text")]

        if not contexts:
            contexts = ["No context retrieved"]

        return {
            "answer"       : answer,
            "contexts"     : contexts,
            "source"       : state.get("source", "faiss"),
            "grade"        : state.get("grade", ""),
            "hallucination": state.get("hallucination", False),
            "retry_count"  : state.get("retry_count", 0),
            "web_search"   : state.get("web_search_used", False),
            "error"        : state.get("error", ""),
        }

    except Exception as e:
        logger.error(f"CRAG pipeline error: {e}")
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
    """
    Run all evaluation questions through CRAG pipeline.
    """
    results = dict(existing_results)
    total   = len(dataset)
    done    = len(existing_results)
    errors  = 0

    logger.info(f"Running {total - done} questions through CRAG pipeline...")

    for i, qa in enumerate(dataset):
        question    = qa["question"]
        gold_answer = qa.get("ground_truth", "")

        if question in results:
            continue

        logger.info(f"\n[{i+1}/{total}] {question[:70]}...")

        output = run_crag_on_question(question)

        results[question] = {
            "question"    : question,
            "gold_answer" : gold_answer,
            "answer"      : output["answer"],
            "contexts"    : output["contexts"],
            "paper_title" : qa.get("paper_title", ""),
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

        save_results(results)
        time.sleep(DELAY_BETWEEN_QUESTIONS)

    logger.info(f"\nPipeline collection complete")
    logger.info(f"  Total   : {total}")
    logger.info(f"  Errors  : {errors}")
    logger.info(f"  Success : {total - errors}")

    return results


# ── Build DeepEval Test Cases ─────────────────────────────────────────────────

def build_test_cases(results: dict) -> list[LLMTestCase]:
    """
    Convert pipeline results into DeepEval LLMTestCase objects.
    """
    test_cases = []

    for question, result in results.items():
        if not result.get("answer", "").strip():
            continue
        if result.get("error") and not result.get("answer"):
            continue

        test_case = LLMTestCase(
            input=question,
            actual_output=result["answer"],
            expected_output=result["gold_answer"],
            retrieval_context=result["contexts"],
            context=result["contexts"],
        )
        test_cases.append(test_case)

    logger.info(f"Built {len(test_cases)} DeepEval test cases")
    return test_cases


# ── Run DeepEval Metrics ──────────────────────────────────────────────────────

def run_deepeval_metrics(test_cases: list[LLMTestCase], results: dict) -> dict:
    """
    Run all DeepEval metrics on the test cases using Gemini Judge.
    """
    logger.info(f"Running DeepEval metrics on {len(test_cases)} test cases...")

    gemini_judge = GeminiJudge()

    # Initialize metrics
    metrics = [
        HallucinationMetric(
            threshold=HALLUCINATION_THRESHOLD,
            model=gemini_judge,
        ),
        AnswerRelevancyMetric(
            threshold=ANSWER_RELEVANCY_THRESHOLD,
            model=gemini_judge,
        ),
        FaithfulnessMetric(
            threshold=FAITHFULNESS_THRESHOLD,
            model=gemini_judge,
        ),
        ContextualRelevancyMetric(
            threshold=CONTEXTUAL_RELEVANCY_THRESHOLD,
            model=gemini_judge,
        ),
    ]

    # Run evaluation sequentially to avoid blasting the 15 RPM limit
    try:
        from deepeval.evaluate import evaluate as deepeval_evaluate
        
        # DeepEval 4.x doesn't natively expose a max_concurrency parameter on evaluate().
        # So instead of giving it all 50 test cases at once (which evaluates 200 metrics concurrently),
        # we feed it 1 test case at a time.
        
        for i, test_case in enumerate(test_cases):
            logger.info(f"Evaluating DeepEval Test Case {i+1}/{len(test_cases)}...")
            
            # Skip if already evaluated
            if "deepeval_scores" in results.get(test_case.input, {}):
                logger.info(f"Skipping already evaluated test case {i+1}")
                continue
                
            try:
                deepeval_evaluate(
                    test_cases=[test_case],
                    metrics=metrics,
                )
                
                # Save incrementally
                results = enrich_results_with_scores(results, [test_case])
                save_results(results)
                
            except Exception as e:
                logger.error(f"Failed to evaluate test case {i+1}: {e}")
                
            logger.info("Waiting 60 seconds before next test case to respect 15 RPM limit...")
            time.sleep(60) # Massive hard buffer between test cases to guarantee no 429s

        # Collect per-metric scores from test cases
        metric_scores = {
            "hallucination"        : [],
            "answer_relevancy"     : [],
            "faithfulness"         : [],
            "contextual_relevancy" : [],
        }

        metric_name_map = {
            "HallucinationMetric"       : "hallucination",
            "AnswerRelevancyMetric"     : "answer_relevancy",
            "FaithfulnessMetric"        : "faithfulness",
            "ContextualRelevancyMetric" : "contextual_relevancy",
        }

        for test_case in test_cases:
            for metric in test_case.metrics_data or []:
                metric_name = type(metric).__name__
                key         = metric_name_map.get(metric_name)
                if key and metric.score is not None:
                    metric_scores[key].append(metric.score)

        # Compute averages
        aggregate_scores = {}
        for metric_name, scores in metric_scores.items():
            if scores:
                aggregate_scores[metric_name] = round(
                    sum(scores) / len(scores), 4
                )
            else:
                aggregate_scores[metric_name] = None
                logger.warning(f"No scores collected for: {metric_name}")

        return aggregate_scores

    except Exception as e:
        logger.error(f"DeepEval evaluation error: {e}")
        raise


# ── Save Per-Question Scores ──────────────────────────────────────────────────

def enrich_results_with_scores(
    results: dict,
    test_cases: list[LLMTestCase],
) -> dict:
    """
    Add per-question DeepEval scores back into the results dict.
    """
    # Build lookup by question
    scores_by_question = {}
    for test_case in test_cases:
        question_scores = {}
        for metric in test_case.metrics_data or []:
            metric_name = type(metric).__name__.replace("Metric", "").lower()
            question_scores[metric_name] = {
                "score"  : metric.score,
                "passed" : metric.success,
                "reason" : metric.reason,
            }
        scores_by_question[test_case.input] = question_scores

    # Enrich results
    for question in results:
        if question in scores_by_question:
            results[question]["deepeval_scores"] = scores_by_question[question]

    return results


# ── Save Summary ──────────────────────────────────────────────────────────────

def save_summary(aggregate_scores: dict, results: dict):
    """Save evaluation summary with aggregate scores and pipeline stats."""
    total          = len(results)
    web_searches   = sum(1 for r in results.values() if r.get("web_search"))
    hallucinations = sum(1 for r in results.values() if r.get("hallucination"))
    errors         = sum(1 for r in results.values() if r.get("error"))

    # Compute pass rates from per-question scores
    pass_rates = {
        "hallucination"        : 0,
        "answer_relevancy"     : 0,
        "faithfulness"         : 0,
        "contextual_relevancy" : 0,
    }

    scored = 0
    for result in results.values():
        scores = result.get("deepeval_scores", {})
        if scores:
            scored += 1
            for metric_key in pass_rates:
                metric_data = scores.get(metric_key, {})
                if metric_data.get("passed"):
                    pass_rates[metric_key] += 1

    if scored > 0:
        pass_rates = {k: round(v / scored, 4) for k, v in pass_rates.items()}

    summary = {
        "aggregate_scores" : aggregate_scores,
        "pass_rates"       : pass_rates,
        "thresholds": {
            "hallucination"        : HALLUCINATION_THRESHOLD,
            "answer_relevancy"     : ANSWER_RELEVANCY_THRESHOLD,
            "faithfulness"         : FAITHFULNESS_THRESHOLD,
            "contextual_relevancy" : CONTEXTUAL_RELEVANCY_THRESHOLD,
        },
        "pipeline_stats": {
            "total_questions"   : total,
            "web_search_rate"   : round(web_searches / max(total, 1), 3),
            "hallucination_rate": round(hallucinations / max(total, 1), 3),
            "error_rate"        : round(errors / max(total, 1), 3),
        },
    }

    with open(SUMMARY_FILE, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Summary saved: {SUMMARY_FILE}")
    return summary


# ── Print Report ──────────────────────────────────────────────────────────────

def print_report(summary: dict):
    """Print a formatted DeepEval evaluation report."""
    scores     = summary["aggregate_scores"]
    pass_rates = summary["pass_rates"]
    thresholds = summary["thresholds"]
    stats      = summary["pipeline_stats"]

    print(f"\n{'='*60}")
    print(f"  DEEPEVAL EVALUATION REPORT")
    print(f"{'='*60}")
    print(f"\n  {'Metric':<25} {'Score':>8}  {'Pass Rate':>10}  {'Threshold':>10}")
    print(f"  {'─'*57}")

    for metric in ["hallucination", "answer_relevancy", "faithfulness", "contextual_relevancy"]:
        score     = scores.get(metric)
        pass_rate = pass_rates.get(metric, 0)
        threshold = thresholds.get(metric, 0)
        score_str = f"{score:.4f}" if score is not None else "  N/A  "
        passed    = (score or 0) >= threshold
        icon      = "✅" if passed else "❌"

        print(
            f"  {metric:<25} {score_str:>8}  "
            f"{pass_rate:>9.1%}  {threshold:>9.2f}  {icon}"
        )

    print(f"\n  Pipeline Statistics:")
    print(f"  {'─'*57}")
    print(f"  Total questions      : {stats['total_questions']}")
    print(f"  Web search rate      : {stats['web_search_rate']:.1%}")
    print(f"  Hallucination rate   : {stats['hallucination_rate']:.1%}")
    print(f"  Error rate           : {stats['error_rate']:.1%}")
    print(f"{'='*60}\n")


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    logger.info("Starting DeepEval evaluation...")
    
    # Check if API key is set
    if not os.environ.get("GEMINI_API_KEY"):
        logger.error("GEMINI_API_KEY is missing from environment variables!")
        return

    # Load dataset
    dataset          = load_eval_dataset()
    existing_results = load_existing_results()

    # Run pipeline on all questions
    results = collect_pipeline_outputs(dataset, existing_results)

    # Build DeepEval test cases
    test_cases = build_test_cases(results)

    # Run DeepEval metrics
    aggregate_scores = run_deepeval_metrics(test_cases, results)

    # Note: results are already enriched and saved incrementally inside run_deepeval_metrics
    # but we still do a final save here with the summary.
    results = enrich_results_with_scores(results, test_cases)
    
    # Save final summary
    summary = save_summary(aggregate_scores, results)
    print_report(summary)

    logger.info("DeepEval evaluation complete.")
    logger.info(f"Results : {RESULTS_FILE}")
    logger.info(f"Summary : {SUMMARY_FILE}")


if __name__ == "__main__":
    main()
