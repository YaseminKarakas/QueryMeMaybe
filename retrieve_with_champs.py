import heapq
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path

import ir_datasets
import pandas as pd
import pyterrier as pt

INDEX_DIR = "./indices/msmarco_passage/data.properties"
EVAL_DATASET = "msmarco-passage/dev/small"

CHAMPION_FILE = Path("./runs/impact_champions_m5000.pkl")
OUT_FILE = Path("./runs/precomputed_impact_champions_top100_m5000_fast.csv")

TOP_K = 100

STOPWORDS = {
    "a","an","and","are","as","at","be","by","for","from","has","he",
    "in","is","it","its","of","on","that","the","to","was","were",
    "will","with","what","who","when","where","why","how","s","u"
}

pt.java.init()

from jnius import autoclass
PorterStemmer = autoclass("org.terrier.terms.PorterStemmer")
stemmer = PorterStemmer()

index = pt.IndexFactory.of(INDEX_DIR)
meta = index.getMetaIndex()

with open(CHAMPION_FILE, "rb") as f:
    champions = pickle.load(f)

def tokenize(text):
    toks = re.findall(r"[A-Za-z0-9]+", text.lower())
    return [t for t in toks if t not in STOPWORDS]

def retrieve_one(query):
    terms = [stemmer.stem(t) for t in tokenize(query)]

    scores = defaultdict(float)
    selected_postings = 0

    for term in terms:
        item = champions.get(term)
        if item is None:
            continue

        postings = item["postings"]
        selected_postings += len(postings)

        # IMPORTANT:
        # Use precomputed impact. Do NOT recompute BM25 here.
        for docid, _tf, impact in postings:
            scores[docid] += impact

    ranked = heapq.nlargest(TOP_K, scores.items(), key=lambda x: x[1])

    rows = []
    for rank, (docid, score) in enumerate(ranked):
        rows.append({
            "docid": docid,
            "docno": meta.getItem("docno", docid),
            "rank": rank,
            "score": score,
            "selected_postings": selected_postings,
            "postings_touched": selected_postings,
            "candidate_docs": len(scores),
        })

    return rows

dataset = ir_datasets.load(EVAL_DATASET)
topics = [{"qid": q.query_id, "query": q.text} for q in dataset.queries_iter()]

all_rows = []

retrieval_start = time.perf_counter()

for i, topic in enumerate(topics, start=1):
    rows = retrieve_one(topic["query"])

    for row in rows:
        row["qid"] = topic["qid"]
        row["query"] = topic["query"]
        all_rows.append(row)

    if i % 500 == 0:
        print(f"Processed {i}/{len(topics)} queries", flush=True)

retrieval_elapsed = time.perf_counter() - retrieval_start

print(f"\nRetrieval-only time: {retrieval_elapsed:.4f} sec")
print(f"Retrieval-only avg/query: {retrieval_elapsed / len(topics):.6f} sec")

save_start = time.perf_counter()

results = pd.DataFrame(all_rows)
results.to_csv(OUT_FILE, index=False)

save_elapsed = time.perf_counter() - save_start

print(f"\nSaved to {OUT_FILE}")
print(f"Queries: {len(topics)}")
print(f"Rows: {len(results)}")
print(f"Save/dataframe time: {save_elapsed:.4f} sec")
print(f"Total time: {retrieval_elapsed + save_elapsed:.4f} sec")
print(f"Total avg/query: {(retrieval_elapsed + save_elapsed) / len(topics):.6f} sec")

print(f"Avg candidate docs/query: {results.groupby('qid')['candidate_docs'].first().mean():.2f}")
print(f"Avg selected postings/query: {results.groupby('qid')['selected_postings'].first().mean():.2f}")
print("Online postings touched/query = selected postings only")