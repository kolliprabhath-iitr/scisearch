import pathlib
import shutil

OUT = pathlib.Path("artifacts")
OUT.mkdir(exist_ok=True)

FILES = {
    "data/scifact/corpus.jsonl": "corpus.jsonl",
    "models/onnx/model_int8.onnx": "model_int8.onnx",
    "models/onnx/tokenizer.json": "tokenizer.json",
    "data/doc_embeddings_int8.npy": "doc_embeddings_int8.npy",
}

total = 0
for src, name in FILES.items():
    shutil.copy(src, OUT / name)
    size = (OUT / name).stat().st_size
    total += size
    print(f"{name}: {size / 1e6:.1f} MB")
print(f"total: {total / 1e6:.1f} MB")