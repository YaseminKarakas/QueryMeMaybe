import time
import pyterrier as pt
import ir_datasets
import pandas as pd

INDEX_DIR = "./indices/msmarco_passage/data.properties"

if not pt.started():
    pt.init()

dataset = ir_datasets.load("msmarco-passage/dev/small")
topics = pd.DataFrame(
    [{"qid": q.query_id, "query": q.text} for q in dataset.queries_iter()]
)

bm25 = pt.terrier.Retriever(INDEX_DIR, wmodel="BM25", num_results=100)

sample_topics = topics.head(100).copy()

start = time.perf_counter()
results = bm25.transform(sample_topics)
elapsed = time.perf_counter() - start

print(f"Processed {len(sample_topics)} queries in {elapsed:.4f} sec")
print(f"Average latency per query: {elapsed / len(sample_topics):.6f} sec")