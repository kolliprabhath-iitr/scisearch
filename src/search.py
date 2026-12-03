import re

import numpy as np
from rank_bm25 import BM25Okapi


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def rrf(rankings, k=60):
    """Reciprocal Rank Fusion: merge several ranked lists into one."""
    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class HybridSearcher:
    def __init__(self, doc_ids, texts, doc_emb, encoder, rrf_k=5):
        self.doc_ids = doc_ids
        self.doc_emb = doc_emb
        self.encoder = encoder
        self.rrf_k = rrf_k
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def rank_bm25(self, query, k=100):
        scores = self.bm25.get_scores(tokenize(query))
        return [self.doc_ids[i] for i in np.argsort(scores)[::-1][:k]]

    def rank_dense(self, query, k=100):
        q = self.encoder.encode([query])[0]
        scores = self.doc_emb @ q
        return [self.doc_ids[i] for i in np.argsort(scores)[::-1][:k]]

    def rank_hybrid(self, query, k=100):
        return rrf([self.rank_bm25(query), self.rank_dense(query)], self.rrf_k)[:k]