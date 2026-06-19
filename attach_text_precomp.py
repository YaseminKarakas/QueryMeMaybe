from pathlib import Path
import ir_datasets
import pandas as pd

RUNS_DIR = Path("./runs")

# 👉 hardcoded for your partner
INPUT_FILE = RUNS_DIR / "precomputed_impact_champions_top1000_m10000_fast.csv"
OUTPUT_FILE = RUNS_DIR / "precomputed_impact_champions_top1000_m10000_with_text.csv"

CORPUS_DATASET = "msmarco-passage"

print("Loading run file...", flush=True)
results = pd.read_csv(INPUT_FILE)

# Ensure string consistency
results["docno"] = results["docno"].astype(str)

needed_docnos = set(results["docno"].tolist())
print(f"Unique docnos needed: {len(needed_docnos)}", flush=True)

dataset = ir_datasets.load(CORPUS_DATASET)

doc_text = {}

print("Fetching document texts...", flush=True)

for i, doc in enumerate(dataset.docs_iter(), start=1):
    docno = str(doc.doc_id)

    if docno in needed_docnos:
        doc_text[docno] = doc.text

    # Early stop once all found
    if len(doc_text) == len(needed_docnos):
        break

    if i % 1_000_000 == 0:
        print(f"Scanned {i} docs | collected {len(doc_text)} texts", flush=True)

print("Mapping texts...", flush=True)
results["text"] = results["docno"].map(doc_text)

missing = results["text"].isna().sum()
print(f"Missing texts: {missing}")

print("Saving...", flush=True)
results.to_csv(OUTPUT_FILE, index=False)

print(f"Done → {OUTPUT_FILE}")