import json
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from src.data import load_corpus, load_qrels, load_queries
from src.metrics import evaluate

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = Path("data/doc_embeddings_minilm.npy")


def main():
    corpus = load_corpus()
    queries = load_queries()
    qrels = load_qrels("test")
    doc_ids = list(corpus.keys())
    print(f"{len(corpus)} documents, {len(qrels)} test queries")

    model = SentenceTransformer(MODEL_NAME)

    # Embedding all documents takes a few minutes, so we save the result and reuse it.
    if CACHE.exists():
        doc_emb = np.load(CACHE)
        print("Loaded cached document embeddings")
    else:
        print("Embedding documents (a few minutes on CPU)...")
        doc_emb = model.encode(
            [corpus[d] for d in doc_ids],
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        np.save(CACHE, doc_emb)

    # Encode and search one query at a time, as a real search service would.
    run = {}
    start = time.perf_counter()
    for qid in qrels:
        q = model.encode([queries[qid]], normalize_embeddings=True)[0]
        scores = doc_emb @ q  # vectors are normalized, so dot product = cosine similarity
        top = np.argsort(scores)[::-1][:100]
        run[qid] = [doc_ids[i] for i in top]
    elapsed = time.perf_counter() - start

    result = evaluate(run, qrels)
    result["seconds_per_query"] = elapsed / len(qrels)

    for key, value in result.items():
        print(f"{key:18}: {value:.4f}" if isinstance(value, float) else f"{key:18}: {value}")

    Path("results").mkdir(exist_ok=True)
    with open("results/dense_minilm.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()