import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse

from src.onnx_encoder import OnnxEncoder
from src.search import HybridSearcher, rrf

ART = Path(os.getenv("ARTIFACTS_DIR", "artifacts"))
PAGE = Path(__file__).parent / "static" / "index.html"
RRF_K = 5

state = {}


def rss_mb():
    """Memory used by this process (Linux only)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    docs = []
    with open(ART / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            docs.append(json.loads(line))
    ids = [d["_id"] for d in docs]
    # Same text construction as in the research code, so BM25 behaves identically
    texts = [(d.get("title", "") + ". " + d.get("text", "")).strip() for d in docs]
    encoder = OnnxEncoder(ART / "model_int8.onnx", ART / "tokenizer.json")
    doc_emb = np.load(ART / "doc_embeddings_int8.npy")
    state["searcher"] = HybridSearcher(ids, texts, doc_emb, encoder, rrf_k=RRF_K)
    state["docs"] = {d["_id"]: d for d in docs}
    yield


app = FastAPI(title="SciSearch", lifespan=lifespan)


@app.api_route("/", methods=["GET", "HEAD"])
def home():
    # Does not touch the model, so an uptime monitor can ping it cheaply.
    return FileResponse(PAGE)


@app.get("/health")
def health():
    return {"status": "ok", "documents": len(state["docs"]), "rss_mb": rss_mb()}


@app.get("/search")
def search(q: str = Query(..., min_length=2, max_length=500), k: int = Query(5, ge=1, le=20)):
    s = state["searcher"]

    t0 = time.perf_counter()
    bm25 = s.rank_bm25(q, 100)
    t1 = time.perf_counter()
    dense = s.rank_dense(q, 100)
    t2 = time.perf_counter()
    hybrid = rrf([bm25, dense], s.rrf_k)[:100]
    t3 = time.perf_counter()

    def fmt(ids):
        out = []
        for rank, doc_id in enumerate(ids[:k], start=1):
            d = state["docs"][doc_id]
            out.append(
                {
                    "rank": rank,
                    "id": doc_id,
                    "title": d.get("title", ""),
                    "snippet": d.get("text", "")[:300],
                }
            )
        return out

    return {
        "query": q,
        "bm25": fmt(bm25),
        "dense": fmt(dense),
        "hybrid": fmt(hybrid),
        "ms": {
            "bm25": round((t1 - t0) * 1000, 1),
            "dense": round((t2 - t1) * 1000, 1),
            "hybrid_fusion": round((t3 - t2) * 1000, 1),
        },
    }