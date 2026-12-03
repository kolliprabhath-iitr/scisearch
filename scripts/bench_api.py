import sys
import time

import httpx

from src.data import load_qrels, load_queries
from src.metrics import mrr_at_k, ndcg_at_k, recall_at_k

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
queries = load_queries()
qrels = load_qrels("test")

latencies = []
sums = {m: [0.0, 0.0, 0.0] for m in ("bm25", "dense", "hybrid")}

with httpx.Client(timeout=120) as c:
    c.get(f"{BASE}/health")
    for qid, rel in qrels.items():
        t = time.perf_counter()
        r = c.get(f"{BASE}/search", params={"q": queries[qid], "k": 10}).json()
        latencies.append((time.perf_counter() - t) * 1000)
        for m in sums:
            ids = [x["id"] for x in r[m]]
            sums[m][0] += recall_at_k(ids, rel, 10)
            sums[m][1] += mrr_at_k(ids, rel, 10)
            sums[m][2] += ndcg_at_k(ids, rel, 10)
    health = c.get(f"{BASE}/health").json()

n = len(qrels)
print(f"{'method':8} {'recall@10':>10} {'mrr@10':>8} {'ndcg@10':>8}")
for m, (r10, mrr, ndcg) in sums.items():
    print(f"{m:8} {r10 / n:10.4f} {mrr / n:8.4f} {ndcg / n:8.4f}")

latencies.sort()
print(f"latency over {n} requests: p50 {latencies[n // 2]:.0f} ms, p95 {latencies[int(n * 0.95)]:.0f} ms")
print("server memory (rss):", health["rss_mb"], "MB")