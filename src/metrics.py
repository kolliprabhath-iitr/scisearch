import math


def recall_at_k(ranked, relevant, k):
    """Fraction of the relevant docs that appear in the top k."""
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked, relevant, k):
    """1 / rank of the first relevant doc in the top k, else 0."""
    for i, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked, relevant, k):
    """Rewards relevant docs more when they are ranked higher."""
    dcg = sum(
        1.0 / math.log2(i + 1)
        for i, doc_id in enumerate(ranked[:k], start=1)
        if doc_id in relevant
    )
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


def evaluate(run, qrels):
    """run: query_id -> ranked list of doc ids (best first)."""
    n = len(qrels)
    return {
        "queries": n,
        "recall@10": sum(recall_at_k(run[q], qrels[q], 10) for q in qrels) / n,
        "recall@100": sum(recall_at_k(run[q], qrels[q], 100) for q in qrels) / n,
        "mrr@10": sum(mrr_at_k(run[q], qrels[q], 10) for q in qrels) / n,
        "ndcg@10": sum(ndcg_at_k(run[q], qrels[q], 10) for q in qrels) / n,
    }