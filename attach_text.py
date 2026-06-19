from pathlib import Path

import ir_datasets
import pandas as pd

RUNS_DIR = Path("./runs")
INPUT_FILE = RUNS_DIR / "bm25_top100.csv"
OUTPUT_FILE = RUNS_DIR / "bm25_top100_with_text.csv"

CORPUS_DATASET = "msmarco-passage"

results = pd.read_csv(INPUT_FILE)
needed_docnos = set(results["docno"].astype(str).tolist())

dataset = ir_datasets.load(CORPUS_DATASET)

doc_text = {}
for doc in dataset.docs_iter():
    docno = str(doc.doc_id)
    if docno in needed_docnos:
        doc_text[docno] = doc.text
    if len(doc_text) == len(needed_docnos):
        break

results["text"] = results["docno"].astype(str).map(doc_text)

missing = results["text"].isna().sum()
print(f"Missing texts: {missing}")

results.to_csv(OUTPUT_FILE, index=False)
print(f"Saved to {OUTPUT_FILE}")