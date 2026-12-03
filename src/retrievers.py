import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.data import load_corpus, load_queries

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = Path("data/doc_embeddings_minilm.npy")


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class Retrievers:
    """Holds the BM25 index and the dense index so both can be queried."""

    def __init__(self, model_name=MODEL_NAME, cache=CACHE):
        self.corpus = load_corpus()
        self.queries = load_queries()
        self.doc_ids = list(self.corpus.keys())
        self.bm25 = BM25Okapi([tokenize(self.corpus[d]) for d in self.doc_ids])
        self.model = SentenceTransformer(model_name)

        cache = Path(cache)
        if cache.exists():
            self.doc_emb = np.load(cache)
        else:
            print("Embedding documents (a few minutes on CPU)...")
            self.doc_emb = self.model.encode(
                [self.corpus[d] for d in self.doc_ids],
                batch_size=64,
                show_progress_bar=True,
                normalize_embeddings=True,
            )
            np.save(cache, self.doc_emb)

    def bm25_rank(self, qid, k=100):
        scores = self.bm25.get_scores(tokenize(self.queries[qid]))
        top = np.argsort(scores)[::-1][:k]
        return [self.doc_ids[i] for i in top]

    def dense_rank(self, qid, k=100):
        q = self.model.encode([self.queries[qid]], normalize_embeddings=True)[0]
        scores = self.doc_emb @ q
        top = np.argsort(scores)[::-1][:k]
        return [self.doc_ids[i] for i in top]


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion: merge several ranked lists into one."""
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)