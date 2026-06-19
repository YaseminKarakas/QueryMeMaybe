from pathlib import Path

import ir_datasets
import pandas as pd
import pyterrier as pt

RUN_FILE = Path("./runs/precomputed_impact_champions_top100_m5000_fast.csv")
EVAL_DATASET = "msmarco-passage/dev/small"

pt.java.init()

dataset = ir_datasets.load(EVAL_DATASET)

qrels = pd.DataFrame(
    [{"qid": qr.query_id, "docno": qr.doc_id, "label": qr.relevance}
     for qr in dataset.qrels_iter()]
)

results = pd.read_csv(RUN_FILE)

results["qid"] = results["qid"].astype(str)
results["docno"] = results["docno"].astype(str)
qrels["qid"] = qrels["qid"].astype(str)
qrels["docno"] = qrels["docno"].astype(str)

run_qids = sorted(results["qid"].unique())

topics = pd.DataFrame({
    "qid": run_qids,
    "query": [""] * len(run_qids)
})

qrels_subset = qrels[qrels["qid"].isin(run_qids)].copy()

print(f"Run queries: {len(run_qids)}")
print(f"Run rows: {len(results)}")
print(f"Qrels rows for run queries: {len(qrels_subset)}")

eval_df = pt.Experiment(
    [results],
    topics,
    qrels_subset,
    eval_metrics=["map", "ndcg_cut_10", "recall_100", "recall_1000"],
    names=["impact_champions_top100_m5000"]
)

print("\nEffectiveness:")
print(eval_df)

if "postings_touched" not in results.columns:
    results["postings_touched"] = results["selected_postings"]

summary = results.groupby("qid").agg(
    candidate_docs=("candidate_docs", "first"),
    selected_postings=("selected_postings", "first"),
    postings_touched=("postings_touched", "first"),
).mean()

print("\nEfficiency proxy averages:")
print(summary)

print("\nRows per query:")
print(results.groupby("qid").size().describe())