import pathlib
import shutil

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoTokenizer

# The folder that directly contains config.json, model.safetensors and tokenizer.json
SRC = "models/finetuned-minilm"
OUT = pathlib.Path("models/onnx")
OUT.mkdir(parents=True, exist_ok=True)

tok = AutoTokenizer.from_pretrained(SRC)
base = AutoModel.from_pretrained(SRC, attn_implementation="eager").eval()


class Encoder(torch.nn.Module):
    """Wrap the model so ONNX sees exactly one output: the token embeddings."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.m(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).last_hidden_state


model = Encoder(base).eval()

sample = tok(
    ["a short sentence", "a somewhat longer sentence used only to trace the model"],
    padding=True, truncation=True, max_length=256, return_tensors="pt",
)
args = (sample["input_ids"], sample["attention_mask"], sample["token_type_ids"])

fp32_path = OUT / "model_fp32.onnx"
torch.onnx.export(
    model,
    args,
    str(fp32_path),
    input_names=["input_ids", "attention_mask", "token_type_ids"],
    output_names=["last_hidden_state"],
    dynamic_axes={
        "input_ids": {0: "batch", 1: "seq"},
        "attention_mask": {0: "batch", 1: "seq"},
        "token_type_ids": {0: "batch", 1: "seq"},
        "last_hidden_state": {0: "batch", 1: "seq"},
    },
    opset_version=17,
    dynamo=False,
)

# Sanity check: the ONNX model should produce the same numbers as PyTorch
with torch.no_grad():
    ref = model(*args).numpy()
sess = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
got = sess.run(None, {
    "input_ids": args[0].numpy(),
    "attention_mask": args[1].numpy(),
    "token_type_ids": args[2].numpy(),
})[0]
print("max abs difference, ONNX fp32 vs PyTorch:", float(np.abs(ref - got).max()))

# Shrink the weights to int8
int8_path = OUT / "model_int8.onnx"
quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QInt8)

shutil.copy(pathlib.Path(SRC) / "tokenizer.json", OUT / "tokenizer.json")

for p in (fp32_path, int8_path):
    print(f"{p.name}: {p.stat().st_size / 1e6:.1f} MB")