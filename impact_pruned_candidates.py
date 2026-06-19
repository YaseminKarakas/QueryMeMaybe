import math
import re
import time
from collections import defaultdict
from pathlib import Path
import heapq

import ir_datasets
import pandas as pd
import pyterrier as pt

INDEX_DIR = "./indices/msmarco_passage/data.properties"
EVAL_DATASET = "msmarco-passage/dev/small"
RUNS_DIR = Path("./runs")
RUNS_DIR.mkdir(exist_ok=True)
PRUNING_METHOD = "impact"
TOP_K = 1000
POSTINGS_PER_TERM = 20000
TERM_CACHE = {}
max_df = 0
K1 = 1.2
B = 0.75

pt.java.init()

from jnius import autoclass

PorterStemmer = autoclass("org.terrier.terms.PorterStemmer")
stemmer = PorterStemmer()

index = pt.IndexFactory.of(INDEX_DIR)
lexicon = index.getLexicon()
posting_index = index.getInvertedIndex()
meta = index.getMetaIndex()
doc_index = index.getDocumentIndex()
coll_stats = index.getCollectionStatistics()

N = coll_stats.getNumberOfDocuments()
AVG_DL = coll_stats.getAverageDocumentLength()

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "what", "who", "when", "where",
    "why", "how", "s"
}

def safe_tokenize(text: str):
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS]

def terrier_stem(term: str):
    return stemmer.stem(term)

def get_doc_len(docid: int):
    return doc_index.getDocumentLength(docid)

def get_top_impact_postings(term: str, max_postings: int):
    global max_df
    indexed_term = terrier_stem(term)

    if indexed_term in TERM_CACHE:
        return TERM_CACHE[indexed_term]

    entry = lexicon.getLexiconEntry(indexed_term)

    if entry is None:
        result = ([], indexed_term, 0, 0)
        TERM_CACHE[indexed_term] = result
        return result

    df = entry.getDocumentFrequency()

    postings = posting_index.getPostings(entry)

    heap = []
    touched = 0
    if max_df < df:
        max_df = df 

    for _ in range(df):
        docid = postings.next()
        tf = postings.getFrequency()
        dl = get_doc_len(docid)
        touched += 1

        impact = bm25_term_score(tf, df, dl)

        item = (impact, docid, tf)

        if len(heap) < max_postings:
            heapq.heappush(heap, item)
        elif item[0] > heap[0][0]:
            heapq.heapreplace(heap, item)

    # Convert from (impact, docid, tf) to (docid, tf), highest impact first
    top_rows = [(docid, tf) for impact, docid, tf in sorted(heap, reverse=True)]

    result = (top_rows, indexed_term, touched, df)
    TERM_CACHE[indexed_term] = result

    return result

def bm25_term_score(tf: int, df: int, doc_len: int):
    idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
    denom = tf + K1 * (1 - B + B * doc_len / AVG_DL)
    return idf * ((tf * (K1 + 1)) / denom)

def retrieve_one(query_text: str):
    terms = safe_tokenize(query_text)

    scores = defaultdict(float)
    postings_touched = 0
    selected_postings = 0

    if not terms:
        return []

    for term in terms:
        #print(f"term={term} stem={terrier_stem(term)}", flush=True)
        top_postings, _, touched, df = get_top_impact_postings(term, POSTINGS_PER_TERM)

        postings_touched += touched
        selected_postings += len(top_postings)

        if not top_postings:
            continue

        for docid, tf in top_postings:
            dl = get_doc_len(docid)
            scores[docid] += bm25_term_score(tf, df, dl)

    if not scores:
        print(f"⚠️ No results for query: {query_text}", flush=True)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:TOP_K]

    rows = []
    for rank, (docid, score) in enumerate(ranked):
        rows.append({
            "docid": docid,
            "docno": meta.getItem("docno", docid),
            "rank": rank,
            "score": score,
            "postings_touched": postings_touched,
            "selected_postings": selected_postings,
            "candidate_docs": len(scores)
        })

    return rows

dataset = ir_datasets.load(EVAL_DATASET)

topics_raw = [
    {"qid": q.query_id, "query": q.text}
    for q in dataset.queries_iter()
]

all_rows = []

start = time.perf_counter()
print(f"Loaded {len(topics_raw)} queries", flush=True)
print("Starting retrieval loop...", flush=True)

for i, topic in enumerate(topics_raw):
    #print(f"\nStarting query {i + 1}: {topic['qid']} | {topic['query']}", flush=True)

    rows = retrieve_one(topic["query"])

    for row in rows:
        row["qid"] = topic["qid"]
        row["query"] = topic["query"]
        all_rows.append(row)

    #print(f"Finished query {i + 1}, rows={len(rows)}", flush=True)

# for i, topic in enumerate(topics_raw):
#     rows = retrieve_one(topic["query"])

#     for row in rows:
#         row["qid"] = topic["qid"]
#         row["query"] = topic["query"]
#         all_rows.append(row)

#     if (i + 1) % 50 == 0:
#         print(f"Processed {i + 1} queries | cached terms: {len(TERM_CACHE)}", flush=True)

elapsed = time.perf_counter() - start

results = pd.DataFrame(all_rows)

if results.empty:
    raise RuntimeError("No rows were produced. Check retrieval loop.")

results = results[[
    "qid", "docid", "docno", "rank", "score", "query",
    "postings_touched", "selected_postings", "candidate_docs"
]]

output_file = RUNS_DIR / f"{PRUNING_METHOD}_pruned_top{TOP_K}_m{POSTINGS_PER_TERM}.csv"
results.to_csv(output_file, index=False)

print(f"Saved to {output_file}")
print(f"Queries: {len(topics_raw)}")
print(f"Rows: {len(results)}")
print(f"Total time: {elapsed:.4f} sec")
print(f"Avg/query: {elapsed / len(topics_raw):.6f} sec")
print(f"Avg candidate docs/query: {results.groupby('qid')['candidate_docs'].first().mean():.2f}")
print(f"Avg selected postings/query: {results.groupby('qid')['selected_postings'].first().mean():.2f}")
print(f"Avg touched postings/query: {results.groupby('qid')['postings_touched'].first().mean():.2f}")
print(f"Longest postinga list = {max_df}")