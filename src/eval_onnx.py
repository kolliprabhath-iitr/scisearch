import json
import time
from pathlib import Path

import numpy as np

from src.data import load_corpus, load_qrels, load_queries
from src.metrics import evaluate
from src.onnx_encoder import OnnxEncoder
from src.search import HybridSearcher, rrf

ONNX_DIR = Path("models/onnx")
EMB = Path("data/doc_embeddings_int8.npy")


def show(name, result):
    print(f"--- {name}")
    for key, value in result.items():
        print(f"{key:14}: {value:.4f}" if isinstance(value, float) else f"{key:14}: {value}")


def main():
    corpus = load_corpus()
    queries = load_queries()
    qrels = load_qrels("test")
    doc_ids = list(corpus.keys())
    texts = [corpus[d] for d in doc_ids]

    enc = OnnxEncoder(ONNX_DIR / "model_int8.onnx", ONNX_DIR / "tokenizer.json")
    if EMB.exists():
        doc_emb = np.load(EMB)
    else:
        print("Embedding documents with the int8 ONNX model (a few minutes)...")
        doc_emb = enc.encode(texts, batch_size=32)
        np.save(EMB, doc_emb)

    s = HybridSearcher(doc_ids, texts, doc_emb, enc, rrf_k=5)

    dense_run, hybrid_run = {}, {}
    start = time.perf_counter()
    for qid in qrels:
        q = queries[qid]
        bm25 = s.rank_bm25(q)
        dense = s.rank_dense(q)
        dense_run[qid] = dense
        hybrid_run[qid] = rrf([bm25, dense], 5)[:100]
    elapsed = time.perf_counter() - start

    dense_result = evaluate(dense_run, qrels)
    hybrid_result = evaluate(hybrid_run, qrels)
    hybrid_result["ms_per_query"] = 1000 * elapsed / len(qrels)

    show("V5a int8 ONNX embeddings", dense_result)
    show("V5b hybrid: BM25 + int8 ONNX embeddings (RRF k=5)", hybrid_result)

    Path("results").mkdir(exist_ok=True)
    with open("results/onnx_dense.json", "w") as f:
        json.dump(dense_result, f, indent=2)
    with open("results/onnx_hybrid.json", "w") as f:
        json.dump(hybrid_result, f, indent=2)


if __name__ == "__main__":
    main()