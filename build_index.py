import os
import pyterrier as pt
import ir_datasets

INDEX_DIR = "./indices/msmarco_passage"

pt.java.init()

dataset = ir_datasets.load("msmarco-passage")

def msmarco_docs():
    for doc in dataset.docs_iter():
        yield {
            "docno": doc.doc_id,
            "text": doc.text
        }

os.makedirs(INDEX_DIR, exist_ok=True)

indexer = pt.IterDictIndexer(
    INDEX_DIR,
    fields=["text"],              # important
    meta={"docno": 32},
    meta_reverse=["docno"],
    overwrite=True
)

index_ref = indexer.index(msmarco_docs())
print("Index built at:", index_ref)