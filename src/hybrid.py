import json
from pathlib import Path

from src.data import load_qrels
from src.metrics import evaluate
from src.retrievers import Retrievers, rrf


def main():
    r = Retrievers()
    train_qrels = load_qrels("train")
    test_qrels = load_qrels("test")
    print(f"{len(train_qrels)} train queries, {len(test_qrels)} test queries")

    def collect(qrels):
        return {q: (r.bm25_rank(q), r.dense_rank(q)) for q in qrels}

    print("Retrieving for train queries...")
    train_lists = collect(train_qrels)
    print("Retrieving for test queries...")
    test_lists = collect(test_qrels)

    # Choose the RRF constant k on the TRAIN queries only
    best_k, best_ndcg = None, -1.0
    for k in [1, 3, 5, 10, 30, 60, 100]:
        run = {q: rrf(list(pair), k)[:100] for q, pair in train_lists.items()}
        ndcg = evaluate(run, train_qrels)["ndcg@10"]
        print(f"k={k:3}  train nDCG@10 = {ndcg:.4f}")
        if ndcg > best_ndcg:
            best_k, best_ndcg = k, ndcg
    print(f"Chosen k = {best_k} (picked on train queries)")

    # Report on the TEST queries once
    run = {q: rrf(list(pair), best_k)[:100] for q, pair in test_lists.items()}
    result = evaluate(run, test_qrels)
    result["rrf_k"] = best_k
    for key, value in result.items():
        print(f"{key:18}: {value:.4f}" if isinstance(value, float) else f"{key:18}: {value}")

    Path("results").mkdir(exist_ok=True)
    with open("results/hybrid_rrf.json", "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()