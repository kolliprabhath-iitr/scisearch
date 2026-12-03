import json
from pathlib import Path

from src.data import load_qrels
from src.metrics import evaluate
from src.retrievers import Retrievers, rrf

FT_MODEL = "models/finetuned-minilm/finetuned-minilm"
FT_CACHE = Path("data/doc_embeddings_finetuned.npy")
RRF_K = 5  # fixed from V3. We do NOT re-tune it, because the fine-tuned model has seen the train queries.


def show(name, result):
    print(f"--- {name}")
    for key, value in result.items():
        print(f"{key:12}: {value:.4f}" if isinstance(value, float) else f"{key:12}: {value}")


def main():
    r = Retrievers(model_name=FT_MODEL, cache=FT_CACHE)
    test_qrels = load_qrels("test")

    dense_run, hybrid_run = {}, {}
    for qid in test_qrels:
        bm25 = r.bm25_rank(qid)
        dense = r.dense_rank(qid)
        dense_run[qid] = dense
        hybrid_run[qid] = rrf([bm25, dense], RRF_K)[:100]

    dense_result = evaluate(dense_run, test_qrels)
    hybrid_result = evaluate(hybrid_run, test_qrels)
    show("V4a fine-tuned embeddings", dense_result)
    show(f"V4b hybrid: BM25 + fine-tuned embeddings (RRF k={RRF_K})", hybrid_result)

    Path("results").mkdir(exist_ok=True)
    with open("results/dense_finetuned.json", "w") as f:
        json.dump(dense_result, f, indent=2)
    with open("results/hybrid_finetuned.json", "w") as f:
        json.dump(hybrid_result, f, indent=2)


if __name__ == "__main__":
    main()