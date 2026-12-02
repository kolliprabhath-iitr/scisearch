import json
import re
import time
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from src.data import load_corpus, load_qrels, load_queries
from src.metrics import evaluate


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def main():
    corpus = load_corpus()
    queries = load_queries()
    qrels = load_qrels("test")
    print(f"{len(corpus)} documents, {len(qrels)} test queries")

    doc_ids = list(corpus.keys())
    bm25 = BM25Okapi([tokenize(corpus[d]) for d in doc_ids])

    start = time.perf_counter()
    run = {}
    for qid in qrels:
        scores = bm25.get_scores(tokenize(queries[qid]))
        top = np.argsort(scores)[::-1][:100]
        run[qid] = [doc_ids[i] for i in top]
    elapsed = time.perf_counter() - start

    result = evaluate(run, qrels)
    result["seconds_per_query"] = elapsed / len(qrels)

    for key, value in result.items():
        print(f"{key:18}: {value:.4f}" if isinstance(value, float) else f"{key:18}: {value}")

    Path("results").mkdir(exist_ok=True)
    with open("results/bm25.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()