"""One RoBERTa folder from the models-v1 release -> the same model as one ONNX file for the browser.
    python convert.py IN OUT.onnx
The weights stay exactly as they are (16-bit); the calculations run in 32-bit."""
import sys

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper
from transformers import AutoModelForSequenceClassification


class Positive(torch.nn.Module):
    """Word piece numbers in, how positive the review is (0 to 1) out."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, ids):
        return torch.softmax(self.model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits, -1)[:, 1]


model = AutoModelForSequenceClassification.from_pretrained(
    sys.argv[1], local_files_only=True, use_safetensors=True, attn_implementation="eager").float().eval()
torch.onnx.export(Positive(model), (torch.tensor([[0, 713, 16, 205, 2]]),), "/tmp/full.onnx", input_names=["ids"],
                  output_names=["positive"], dynamic_axes={"ids": {1: "n"}}, opset_version=17, dynamo=False)
file = onnx.load("/tmp/full.onnx")
weights, casts = [], []
for w in file.graph.initializer:
    a = numpy_helper.to_array(w)
    half = a.astype(np.float16) if a.dtype == np.float32 and a.size > 512 else None
    if half is None or not np.array_equal(half.astype(np.float32), a):  # only where nothing is lost
        weights.append(w)
        continue
    weights.append(numpy_helper.from_array(half, w.name + "_16"))
    casts.append(helper.make_node("Cast", [w.name + "_16"], [w.name], to=TensorProto.FLOAT))
nodes = list(file.graph.node)
del file.graph.initializer[:], file.graph.node[:]
file.graph.initializer.extend(weights)
file.graph.node.extend(casts + nodes)
onnx.checker.check_model(file)
onnx.save(file, sys.argv[2])
print(f"{len(casts)} weights kept in 16 bits, {len(weights) - len(casts)} as they were")
