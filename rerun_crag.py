import os
import sys
import glob
import pandas as pd
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.evaluation.evaluation import run_evaluation
from src.evaluation.ragas_only_evaluation import evaluate_existing_csv

def main():
    print("--- 1. DELETING OLD CRAG EVALUATION RESULTS ---")
    csv_pattern = 'data/processed/evaluation_results_crag_gemini-3-1-flash-lite.csv'
    for f in glob.glob(csv_pattern):
        print(f"Removing {f}")
        os.remove(f)
        
    print("\n--- 2. RUNNING CRAG GENERATION ---")
    run_evaluation(mode="crag", judge_model="gemini-3.1-flash-lite")
    
    print("\n--- 3. RUNNING RAGAS EVALUATION ---")
    evaluate_existing_csv(mode="crag")
    
    print("\n--- 4. CALCULATING FINAL METRICS ---")
    if os.path.exists(csv_pattern):
        df = pd.read_csv(csv_pattern)
        faithfulness = df['faithfulness'].mean()
        answer_relevancy = df['answer_relevancy'].mean()
        ws_used = df['web_search_used'].fillna(False).astype(bool)
        ws_rate = ws_used.mean() * 100
        
        print(f"Final Faithfulness: {faithfulness:.4f}")
        print(f"Final Answer Relevancy: {answer_relevancy:.4f}")
        print(f"Web Search Trigger Rate: {ws_rate:.2f}%")
    else:
        print("Error: CSV not found after evaluation.")

if __name__ == "__main__":
    main()
