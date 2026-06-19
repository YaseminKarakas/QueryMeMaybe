import re
from pathlib import Path

import ir_datasets
import pandas as pd
import pyterrier as pt

INDEX_DIR = "./indices/msmarco_passage/data.properties"
RUNS_DIR = Path("./runs")
RUNS_DIR.mkdir(exist_ok=True)

CORPUS_DATASET = "msmarco-passage"
EVAL_DATASET = "msmarco-passage/dev/small"
TOP_K = 100

pt.java.init()

def safe_tokenize(text: str):
    return re.findall(r"[A-Za-z0-9]+", text.lower())

def make_topics(dataset):
    topics = pd.DataFrame(
        [{"qid": q.query_id, "query": q.text} for q in dataset.queries_iter()]
    )
    topics["query"] = topics["query"].apply(
        lambda text: " ".join(pt.terrier.Retriever.matchop(tok) for tok in safe_tokenize(text))
    )
    return topics

def make_qrels(dataset):
    return pd.DataFrame(
        [{"qid": qr.query_id, "docno": qr.doc_id, "label": qr.relevance}
         for qr in dataset.qrels_iter()]
    )

eval_dataset = ir_datasets.load(EVAL_DATASET)
topics = make_topics(eval_dataset)
qrels = make_qrels(eval_dataset)

bm25 = pt.terrier.Retriever(
    INDEX_DIR,
    wmodel="BM25",
    num_results=TOP_K,
    controls={
        "terrierql": "off",
        "parsecontrols": "off",
        "parseql": "off",
        "matchopql": "on"
    }
)

results = bm25.transform(topics)

print(results.head())
print(f"Retrieved rows: {len(results)}")
print(f"Unique queries: {results['qid'].nunique()}")

results.to_csv(RUNS_DIR / f"bm25_top{TOP_K}.csv", index=False)

eval_df = pt.Experiment(
    [bm25],
    topics,
    qrels,
    eval_metrics=["map", "ndcg_cut_10", "recall_100"],
    names=[f"BM25_top{TOP_K}"]
)

print(eval_df)