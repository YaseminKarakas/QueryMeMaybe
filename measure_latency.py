import re
import time
import ir_datasets
import pandas as pd
import pyterrier as pt

INDEX_DIR = "./indices/msmarco_passage/data.properties"
EVAL_DATASET = "msmarco-passage/dev/small"
TOP_K = 1000

pt.java.init()

def safe_tokenize(text: str):
    return re.findall(r"[A-Za-z0-9]+", text.lower())

dataset = ir_datasets.load(EVAL_DATASET)

topics = pd.DataFrame(
    [{"qid": q.query_id, "query": q.text} for q in dataset.queries_iter()]
)
topics["query"] = topics["query"].apply(
    lambda text: " ".join(pt.terrier.Retriever.matchop(tok) for tok in safe_tokenize(text))
)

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

sample = topics.copy()

start = time.perf_counter()
_ = bm25.transform(sample)
elapsed = time.perf_counter() - start

print(f"Queries: {len(sample)}")
print(f"Total time: {elapsed:.4f} sec")
print(f"Avg/query: {elapsed / len(sample):.6f} sec")