# SciSearch

A search engine for scientific claims, built to measure how much meaning-based (embedding) search improves on keyword search, and whether a small model can serve it from a free 512 MB server.

I build it in versions and evaluate every version on the same test set with the same code.

**Dataset:** SciFact from the BEIR benchmark (5,183 scientific abstracts, 300 test queries, each with human-labeled relevant abstracts). The data is not included in this repo; a script downloads it.

## Run locally

Setup:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py
```

Run each version (all use the same test queries and metrics):

```
python -m src.bm25_baseline      # V1: BM25 keyword search
python -m src.dense              # V2: pretrained embeddings
python -m src.hybrid             # V3: hybrid search with rank fusion
```

V4 needs a fine-tuned model, which is not stored in this repo. Train it by running `notebooks/finetune_kaggle.ipynb` on a free Kaggle GPU (about 15 seconds of training), download the result, and extract it so that `models/finetuned-minilm/` contains `config.json`, `model.safetensors` and `modules.json`. Then:

```
python -m src.finetuned          # V4: fine-tuned embeddings and hybrid
python scripts/export_onnx.py    # export to ONNX and quantize to int8
python -m src.eval_onnx          # V5: evaluate the int8 ONNX model, no PyTorch
```

Results are saved as JSON files in `results/`.

If `scripts/download_data.py` fails with a certificate error, download the zip in a browser from the URL in the script and save it as `data/scifact.zip`, then run the script again.

## Metrics

- **recall@k:** of the abstracts that are relevant to a query, the share found in the top k results.
- **MRR@10:** 1 divided by the rank of the first relevant result (0 if none is in the top 10).
- **nDCG@10:** like recall, but relevant results count more when they rank higher.

I wrote these in `src/metrics.py` and use the same evaluation for every version.

## Results (test set, 300 queries)

**Summary:** hybrid search (BM25 + fine-tuned, quantized embeddings) improves nDCG@10 from 0.652 (BM25 alone) to 0.707 and recall@100 from 0.873 to 0.971, in a model small enough to run on a free 512 MB server.

| Version | recall@10 | recall@100 | MRR@10 | nDCG@10 | Time per query |
|---|---|---|---|---|---|
| V1 BM25 (keyword) | 0.776 | 0.873 | 0.618 | 0.652 | 22 ms |
| V2 Embeddings (all-MiniLM-L6-v2) | 0.788 | 0.925 | 0.607 | 0.648 | 13 ms |
| V3 Hybrid (BM25 + embeddings, RRF k=5) | 0.836 | 0.958 | 0.665 | 0.703 | - |
| V4a Fine-tuned embeddings | 0.839 | 0.950 | 0.628 | 0.676 | - |
| V4b Hybrid (BM25 + fine-tuned embeddings, RRF k=5) | 0.853 | 0.970 | 0.668 | 0.709 | - |
| V5a int8 ONNX embeddings (no PyTorch) | 0.824 | 0.947 | 0.630 | 0.673 | - |
| V5b Hybrid (BM25 + int8 ONNX embeddings, RRF k=5) | 0.853 | 0.971 | 0.664 | 0.707 | 22 ms |

**Observation V1-V2:** embeddings and BM25 score almost the same on nDCG@10, but embeddings find more relevant abstracts deeper in the ranking (recall@100: 0.925 vs 0.873), while BM25 ranks its top results slightly better. They retrieve different documents, which motivates hybrid search. V2 uses `all-MiniLM-L6-v2`, a 22M-parameter sentence-embedding model, with cosine similarity over precomputed document embeddings.

**Observation V3:** hybrid search improves nDCG@10 by about 5 points over either method alone (0.703 vs 0.652 for BM25 and 0.648 for embeddings), and recall@10 by about 5 points. The fusion constant `k` was chosen using the training queries only, then evaluated once on the test queries. The choice barely matters: training nDCG@10 stayed between 0.69 and 0.71 for every `k` from 1 to 100.

**Observation V4:** fine-tuning improves the embedding model alone by about 2.7 points nDCG@10 and 5 points recall@10. In the hybrid, the gain over the pretrained hybrid is small (0.709 vs 0.703 nDCG@10) and within the noise of a 300-query test set, although recall@100 rises from 0.958 to 0.970. Hybrid search is the biggest single improvement in this project.

**Observation V5:** converting the fine-tuned model to int8 ONNX shrinks it from 90.4 MB to 22.8 MB and removes the PyTorch dependency, at almost no cost in quality. nDCG@10 changes by about -0.002 for the embeddings alone (0.676 to 0.673) and by about -0.001 for the hybrid (0.709 to 0.707), which is well inside the noise of a 300-query test set. Hybrid search takes about 22 ms per query on a laptop CPU. The best system overall, hybrid search over fine-tuned int8 embeddings, reaches 0.707 nDCG@10 and 0.971 recall@100, compared with 0.652 and 0.873 for plain BM25.

## Making it small enough to serve

PyTorch is too large for a free 512 MB server, so the serving code uses ONNX Runtime instead. I exported the fine-tuned model to ONNX (`scripts/export_onnx.py`) and checked that its output matches PyTorch (maximum difference 2.8e-05). Then I applied int8 dynamic quantization, which shrinks the model from 90.4 MB to 22.8 MB.

The serving code (`src/onnx_encoder.py`, `src/search.py`) has no PyTorch dependency. Document embeddings are computed once with the same int8 model, so queries and documents use identical embeddings.

Cost of quantization: nDCG@10 changes by about -0.002 (dense) and -0.001 (hybrid), within the noise of a 300-query test set. Hybrid search takes about 22 ms per query on a laptop CPU.

## Plan

- V1: BM25 keyword baseline (done)
- V2: dense retrieval with a small pretrained sentence-embedding model
- V3: hybrid search with reciprocal rank fusion
- V4: fine-tune the embedding model on the training queries (free GPU on Kaggle)
- V5: quantized ONNX model, search API and small web page, deployed on a free 512 MB server