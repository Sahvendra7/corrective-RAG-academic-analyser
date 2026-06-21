"""
prepare_qasper.py
------------------
Downloads the QASPER dataset from HuggingFace,
extracts 50 question-answer pairs from papers
that overlap with our arXiv collection, and saves
them as an evaluation dataset JSON.

QASPER: Question Answering on Scientific Papers
- 1,585 NLP papers
- 5,049 annotated questions with gold answers
- Each question is answerable from the paper's full text

Output: data/processed/eval_dataset.json
    List of 50 dicts, each with:
        - question: str
        - ground_truth: str
        - arxiv_id: str (if matched to our collection)
        - paper_title: str
        - context: str (relevant passage from paper)
        - source: "qasper"
        - in_our_collection: bool
"""

import json
import logging
import random
from pathlib import Path
import sys
import requests
import tarfile
import io

# Ensure this can be run from anywhere by adding project root to sys.path
sys.path.append(str(Path(__file__).resolve().parents[2]))



# ── Config ────────────────────────────────────────────────────────────────────

# Use our processed directory instead of evaluation to match existing conventions
PROCESSED_DIR   = Path("data/processed")
META_FILE       = PROCESSED_DIR / "metadata.json"
OUTPUT_FILE     = PROCESSED_DIR / "eval_dataset.json"

NUM_QUESTIONS   = 50    # Number of evaluation questions to extract
RANDOM_SEED     = 42    # For reproducibility
MIN_ANSWER_LEN  = 20    # Skip very short answers (likely unanswerable)
MAX_ANSWER_LEN  = 500   # Skip extremely long answers

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

def setup_dirs():
    """Create evaluation directory."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Directory ready: {PROCESSED_DIR}")


def load_our_metadata() -> dict:
    """
    Load our arXiv paper metadata to find overlapping papers.
    Returns dict of arxiv_id -> metadata.
    """
    if not META_FILE.exists():
        logger.warning(f"Metadata not found: {META_FILE}")
        logger.warning("Proceeding without matching to local collection")
        return {}

    with open(META_FILE, "r") as f:
        metadata = json.load(f)

    logger.info(f"Loaded {len(metadata)} papers from local collection")
    return metadata


# ── QASPER Loading ────────────────────────────────────────────────────────────

def load_qasper() -> list:
    """
    Load QASPER dataset by downloading the raw TGZ archive from Amazon S3.
    """
    logger.info("Downloading QASPER dataset from S3 (TGZ Archive)...")
    url = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-train-dev-v0.3.tgz"
    
    response = requests.get(url)
    response.raise_for_status()
    
    all_papers = []
    
    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as tar:
        for filename in ["qasper-train-v0.3.json", "qasper-dev-v0.3.json"]:
            logger.info(f"  Extracting {filename}...")
            f = tar.extractfile(filename)
            if f:
                data = json.load(f)
                papers = []
                for paper_id, paper_data in data.items():
                    paper_data["id"] = paper_id
                    papers.append(paper_data)
                all_papers.extend(papers)
                logger.info(f"  Loaded {len(papers)} papers from {filename}")

    logger.info(f"Total QASPER papers: {len(all_papers)}")
    return all_papers


# ── Answer Extraction ─────────────────────────────────────────────────────────

def extract_answer_text(answer_data: dict) -> str:
    """
    Extract clean answer text from QASPER's nested answer format.
    """
    answers = answer_data.get("answers", [])
    if not answers:
        return ""

    first_answer = answers[0]
    ans = first_answer.get("answer", {})

    if not ans:
        return ""

    # Try free form answer first
    free_form = ans.get("free_form_answer", "")
    if free_form and free_form.lower() != "unanswerable":
        return free_form.strip()

    # Fall back to extractive answer
    extractive_list = ans.get("extractive_spans", [])
    if extractive_list:
        return " ".join(extractive_list).strip()

    # Fall back to yes/no answer
    yes_no = ans.get("yes_no", None)
    if yes_no is not None:
        return "Yes" if yes_no else "No"

    return ""


def extract_context(paper: dict, question: str) -> str:
    """
    Extract the most relevant context passage from the paper
    for a given question.
    """
    context_parts = []

    abstract = paper.get("abstract", "").strip()
    if abstract:
        context_parts.append(f"Abstract: {abstract}")

    full_text = paper.get("full_text", [])
    if isinstance(full_text, list):
        added = 0
        for section in full_text:
            if added >= 3:
                break
            sec_name = section.get("section_name", "")
            paras = section.get("paragraphs", [])
            if paras:
                section_text = " ".join(paras[:2])
                if section_text.strip():
                    context_parts.append(f"{sec_name}: {section_text[:500]}")
                    added += 1

    return "\n\n".join(context_parts)[:2000]


# ── Question Extraction ───────────────────────────────────────────────────────

def extract_questions_from_paper(paper: dict, our_metadata: dict) -> list[dict]:
    """
    Extract valid question-answer pairs from a single QASPER paper.
    """
    qa_pairs = []
    paper_id    = paper.get("id", "")
    paper_title = paper.get("title", "Unknown")
    qas         = paper.get("qas", [])

    in_our_collection = paper_id in our_metadata

    for qa in qas:
        question    = qa.get("question", "").strip()
        
        if not question:
            continue

        answer = extract_answer_text({"answers": qa.get("answers", [])})

        if not answer:
            continue
        if len(answer) < MIN_ANSWER_LEN:
            continue
        if len(answer) > MAX_ANSWER_LEN:
            continue
        if answer.lower() == "unanswerable":
            continue

        context = extract_context(paper, question)

        qa_pairs.append({
            "question"          : question,
            "ground_truth"      : answer,  # Renamed from gold_answer for compatibility
            "arxiv_id"          : paper_id,
            "paper_title"       : paper_title,
            "context"           : context,
            "source"            : "qasper",
            "in_our_collection" : in_our_collection,
        })

    return qa_pairs


# ── Dataset Builder ───────────────────────────────────────────────────────────

def build_eval_dataset(papers: list, our_metadata: dict) -> list[dict]:
    """
    Build evaluation dataset from QASPER papers.
    """
    random.seed(RANDOM_SEED)

    all_qa_pairs         = []
    our_collection_pairs = []
    other_pairs          = []

    logger.info(f"Extracting QA pairs from {len(papers)} QASPER papers...")

    for i, paper in enumerate(papers):
        qa_pairs = extract_questions_from_paper(paper, our_metadata)
        for qa in qa_pairs:
            if qa["in_our_collection"]:
                our_collection_pairs.append(qa)
            else:
                other_pairs.append(qa)

    logger.info(f"Found {len(our_collection_pairs)} QA pairs from our collection")
    logger.info(f"Found {len(other_pairs)} QA pairs from other papers")

    random.shuffle(our_collection_pairs)
    random.shuffle(other_pairs)

    dataset = []
    dataset.extend(our_collection_pairs[:NUM_QUESTIONS])

    remaining = NUM_QUESTIONS - len(dataset)
    if remaining > 0:
        dataset.extend(other_pairs[:remaining])

    dataset = dataset[:NUM_QUESTIONS]
    random.shuffle(dataset)

    logger.info(f"\nFinal eval dataset: {len(dataset)} questions")
    in_collection = sum(1 for q in dataset if q["in_our_collection"])
    logger.info(f"  From our collection : {in_collection}")
    logger.info(f"  From other papers   : {len(dataset) - in_collection}")

    return dataset


# ── Save Dataset ──────────────────────────────────────────────────────────────

def save_dataset(dataset: list[dict]):
    """Save evaluation dataset to JSON."""
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    logger.info(f"\nEvaluation dataset saved: {OUTPUT_FILE}")


# ── Entry Point ───────────────────────────────────────────────────────────────

def main():
    logger.info("Preparing QASPER evaluation dataset...")
    setup_dirs()

    our_metadata = load_our_metadata()
    papers       = load_qasper()
    dataset      = build_eval_dataset(papers, our_metadata)
    save_dataset(dataset)

    logger.info("\nDone. QASPER dataset is ready to use in evaluation.")

if __name__ == "__main__":
    main()
