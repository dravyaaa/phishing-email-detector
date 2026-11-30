"""Export the fine-tuned model to ONNX (+ int8 quantized) so it runs in the browser via Transformers.js.

Run inside the Colab notebook after training and after `notebook_login()`:

    !pip -q install onnx onnxruntime onnxscript
    !wget -q -O export_onnx.py https://raw.githubusercontent.com/dravyaaa/phishing-email-detector/main/export_onnx.py
    %run -i export_onnx.py

Uploads onnx/model.onnx and onnx/model_quantized.onnx to <user>/phishing-email-detector on the Hub,
then creates a free *static* Space (<user>/phishing-email-detector-demo) that serves space/index.html.
"""
import copy
import json
import os
import urllib.request

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import HfApi, whoami
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

GITHUB_RAW = "https://raw.githubusercontent.com/dravyaaa/phishing-email-detector/main"
MAX_LEN = 256
api = HfApi()
user = whoami()["name"]
MODEL_REPO = f"{user}/phishing-email-detector"
SPACE_REPO = f"{user}/phishing-email-detector-demo"
os.makedirs("onnx", exist_ok=True)

# Use the in-memory model from the notebook if present, otherwise pull it from the Hub.
if "trainer" in globals():
    model = copy.deepcopy(trainer.model).float().cpu().eval()  # noqa: F821
    tokenizer = tok  # noqa: F821
else:
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_REPO).eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)


class LogitsOnly(torch.nn.Module):
    """ONNX wants plain tensors in and out, not a ModelOutput object."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits


wrapped = LogitsOnly(model)
dummy = tokenizer(["hello world", "a slightly longer second example"], padding=True, return_tensors="pt")
args = (dummy["input_ids"], dummy["attention_mask"])
names = dict(input_names=["input_ids", "attention_mask"], output_names=["logits"])

try:  # classic TorchScript exporter
    torch.onnx.export(wrapped, args, "onnx/model.onnx", opset_version=17, dynamo=False,
                      dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                                    "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
                      **names)
    print("Exported with the TorchScript exporter")
except Exception as e:  # newer torch: dynamo exporter only
    print("TorchScript exporter unavailable:", type(e).__name__, "- using dynamo exporter")
    batch, seq = torch.export.Dim("batch"), torch.export.Dim("seq", max=512)
    prog = torch.onnx.export(wrapped, args, dynamo=True, opset_version=18,
                             dynamic_shapes={"input_ids": {0: batch, 1: seq}, "attention_mask": {0: batch, 1: seq}},
                             **names)
    prog.save("onnx/model.onnx", external_data=False)

quantize_dynamic("onnx/model.onnx", "onnx/model_quantized.onnx", weight_type=QuantType.QInt8)

# Verify both ONNX files agree with PyTorch on real examples.
check = ["Your account has been suspended. Verify your identity within 24 hours at http://secure-login-update.com",
         "Reminder: the sprint retro moved to Thursday. Please add your notes to the shared doc."]
enc = tokenizer(check, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
with torch.no_grad():
    ref = torch.softmax(wrapped(enc["input_ids"], enc["attention_mask"]), -1)[:, 1].numpy()
feed = {"input_ids": enc["input_ids"].numpy(), "attention_mask": enc["attention_mask"].numpy()}
for f in ["onnx/model.onnx", "onnx/model_quantized.onnx"]:
    logits = ort.InferenceSession(f).run(None, feed)[0]
    p = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    print(f"{f:28s} {os.path.getsize(f)/1e6:6.0f} MB  P(phish)={np.round(p[:, 1], 4)}  (torch {np.round(ref, 4)})")

# Transformers.js truncates using model_max_length from tokenizer_config.json.
tokenizer.model_max_length = MAX_LEN
tokenizer.save_pretrained("tok_tmp")
cfg = json.load(open("tok_tmp/tokenizer_config.json"))
cfg["model_max_length"] = MAX_LEN
json.dump(cfg, open("tok_tmp/tokenizer_config.json", "w"), indent=2)

for local, remote in [("onnx/model.onnx", "onnx/model.onnx"),
                      ("onnx/model_quantized.onnx", "onnx/model_quantized.onnx"),
                      ("tok_tmp/tokenizer_config.json", "tokenizer_config.json")]:
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=MODEL_REPO,
                    commit_message=f"Add {remote} for Transformers.js")
print(f"✅ ONNX weights uploaded to https://huggingface.co/{MODEL_REPO}")

# Free static Space that runs the model in the visitor's browser.
SPACE_README = f"""---
title: Phishing Email Detector
emoji: 🎣
colorFrom: blue
colorTo: red
sdk: static
pinned: false
license: mit
models:
- {MODEL_REPO}
short_description: Phishing classifier that runs entirely in your browser
---
"""
html = urllib.request.urlopen(f"{GITHUB_RAW}/space/index.html").read().decode().replace("__MODEL_REPO__", MODEL_REPO)
api.create_repo(SPACE_REPO, repo_type="space", space_sdk="static", exist_ok=True)
api.upload_file(path_or_fileobj=html.encode(), path_in_repo="index.html", repo_id=SPACE_REPO, repo_type="space")
api.upload_file(path_or_fileobj=SPACE_README.encode(), path_in_repo="README.md", repo_id=SPACE_REPO, repo_type="space")
print(f"✅ Space:  https://huggingface.co/spaces/{SPACE_REPO}")
