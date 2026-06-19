import re
import pyterrier as pt
import ir_datasets
import pandas as pd

INDEX_DIR = "./indices/msmarco_passage/data.properties"

pt.java.init()

dataset = ir_datasets.load("msmarco-passage/dev/small")

def safe_tokenize(text: str):
    # keep words/numbers; drop punctuation like ":" and leading underscores
    return re.findall(r"[A-Za-z0-9]+", text.lower())

topics = pd.DataFrame(
    [{"qid": q.query_id, "query": q.text} for q in dataset.queries_iter()]
)

qrels = pd.DataFrame(
    [{"qid": qr.query_id, "docno": qr.doc_id, "label": qr.relevance}
     for qr in dataset.qrels_iter()]
)

# convert token lists into a safe Terrier MatchOp query string
topics["query"] = topics["query"].apply(
    lambda text: " ".join(pt.terrier.Retriever.matchop(tok) for tok in safe_tokenize(text))
)

bm25 = pt.terrier.Retriever(
    INDEX_DIR,
    wmodel="BM25",
    num_results=1000,
    controls={
        "terrierql": "off",
        "parsecontrols": "off",
        "parseql": "off",
        "matchopql": "on"
    }
)

eval_df = pt.Experiment(
    [bm25],
    topics,
    qrels,
    eval_metrics=["map", "ndcg_cut_10", "recall_100"],
    names=["BM25"]
)

print(eval_df)