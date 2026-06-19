import math
import re
import random

import ir_datasets
import pyterrier as pt


# ---------- CONFIG ----------
INDEX_DIR = "./indices/msmarco_passage/data.properties"
EVAL_DATASET = "msmarco-passage/dev/small"
SAMPLE_RATE = 0.001   # keep ~0.1% of scores
MAX_SAMPLE = 2_000_000

K1 = 1.2
B = 0.75

STOPWORDS = {
    "a","an","and","are","as","at","be","by","for","from","has","he",
    "in","is","it","its","of","on","that","the","to","was","were",
    "will","with","what","who","when","where","why","how","s","u"
}

# ---------- INIT ----------
pt.java.init()
from jnius import autoclass

PorterStemmer = autoclass("org.terrier.terms.PorterStemmer")
stemmer = PorterStemmer()

index = pt.IndexFactory.of(INDEX_DIR)
lexicon = index.getLexicon()
posting_index = index.getInvertedIndex()
doc_index = index.getDocumentIndex()
stats = index.getCollectionStatistics()

N = stats.getNumberOfDocuments()
AVG_DL = stats.getAverageDocumentLength()

def tokenize(q):
    toks = re.findall(r"[A-Za-z0-9]+", q.lower())
    return [t for t in toks if t not in STOPWORDS]

def bm25(tf, df, dl):
    idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
    return idf * ((tf * (K1 + 1)) / (tf + K1 * (1 - B + B * dl / AVG_DL)))

# ---------- GET QUERY TERMS ----------
dataset = ir_datasets.load(EVAL_DATASET)

terms = set()
for q in dataset.queries_iter():
    for tok in tokenize(q.text):
        terms.add(stemmer.stem(tok))

print(f"Unique query terms: {len(terms)}")

# ---------- COLLECT STATS ----------
sample = []
total_scores = 0
total_sum = 0.0
global_max = 0.0

for i, term in enumerate(sorted(terms), 1):
    entry = lexicon.getLexiconEntry(term)
    if entry is None:
        continue

    df = entry.getDocumentFrequency()
    postings = posting_index.getPostings(entry)

    for _ in range(df):
        docid = postings.next()
        tf = postings.getFrequency()
        dl = doc_index.getDocumentLength(docid)

        score = bm25(tf, df, dl)

        total_scores += 1
        total_sum += score

        if score > global_max:
            global_max = score

        # sampling
        if len(sample) < MAX_SAMPLE and random.random() < SAMPLE_RATE:
            sample.append(score)

    if i % 100 == 0:
        print(f"Processed {i}/{len(terms)} terms", flush=True)

# ---------- COMPUTE STATS ----------
sample.sort()

def percentile(p):
    idx = int(len(sample) * p)
    idx = min(idx, len(sample) - 1)
    return sample[idx]

mean = total_sum / total_scores

print("\n========== GLOBAL IMPACT STATS ==========")
print(f"Total scores seen: {total_scores:,}")
print(f"Sample size: {len(sample):,}")
print(f"Mean impact: {mean:.4f}")
print(f"Max impact: {global_max:.4f}")

print("\nPercentiles (sampled):")
for p in [0.5, 0.75, 0.9, 0.95, 0.97, 0.99, 0.995, 0.999]:
    print(f"p{int(p*1000)/10:>6}% : {percentile(p):.4f}")