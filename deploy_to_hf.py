"""Publish the trained model to the Hugging Face Hub and deploy the Gradio demo as a Space.

Run inside the Colab notebook AFTER training, sharing the notebook's variables:

    from huggingface_hub import notebook_login; notebook_login()   # paste a *write* token
    !wget -q -O deploy_to_hf.py https://raw.githubusercontent.com/dravyaaa/phishing-email-detector/main/deploy_to_hf.py
    %run -i deploy_to_hf.py

Or standalone, after the notebook saved ./phish-detector and you ran `huggingface-cli login`:

    python deploy_to_hf.py
"""
import io
import os
import urllib.request

import gradio
from huggingface_hub import HfApi, whoami

GITHUB_RAW = "https://raw.githubusercontent.com/dravyaaa/phishing-email-detector/main"
LOCAL_MODEL_DIR = "phish-detector"

api = HfApi()
user = whoami()["name"]
MODEL_REPO = f"{user}/phishing-email-detector"
SPACE_REPO = f"{user}/phishing-email-detector-demo"

# 1) Make sure the trained model is on disk (inside the notebook we can save it from memory).
if "trainer" in globals():
    trainer.save_model(LOCAL_MODEL_DIR)  # noqa: F821  (defined by the notebook)
    tok.save_pretrained(LOCAL_MODEL_DIR)  # noqa: F821
if not os.path.isdir(LOCAL_MODEL_DIR):
    raise SystemExit(f"No trained model found in ./{LOCAL_MODEL_DIR}. Run the notebook first.")

MODEL_CARD = f"""---
license: mit
language: en
library_name: transformers
pipeline_tag: text-classification
base_model: distilroberta-base
datasets:
- zefang-liu/phishing-email-dataset
tags:
- phishing
- email
- cybersecurity
---

# Phishing Email Detector (DistilRoBERTa)

`distilroberta-base` fine-tuned to classify an email body as **safe** or **phishing**.

- Code & notebook: https://github.com/dravyaaa/phishing-email-detector
- Live demo: https://huggingface.co/spaces/{SPACE_REPO}

## Test-set results (1,751 held-out emails)

| Model | Accuracy | F1 (phishing) |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 98.91% | 0.9854 |
| **This model** | 98.63% | 0.9816 |

## Usage

```python
from transformers import pipeline
clf = pipeline("text-classification", model="{MODEL_REPO}", truncation=True, max_length=256)
clf("Your account has been suspended. Verify your identity at http://secure-login-update.com")
```

## Limitations

The training data mixes Enron corporate mail and mid-2000s spam, so part of what the model learns is the
*source and era* of an email rather than phishing intent. Expect lower accuracy on modern phishing.
Inputs are truncated to 256 tokens. Research/learning project, not a production filter.
"""

# 2) Push the model + model card.
api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True)
with open(os.path.join(LOCAL_MODEL_DIR, "README.md"), "w") as f:
    f.write(MODEL_CARD)
api.upload_folder(repo_id=MODEL_REPO, folder_path=LOCAL_MODEL_DIR, repo_type="model",
                  ignore_patterns=["checkpoint-*", "training_args.bin"],
                  commit_message="Upload fine-tuned phishing detector")
print(f"✅ Model:  https://huggingface.co/{MODEL_REPO}")

# 3) Create the Space and upload the Gradio app.
SPACE_README = f"""---
title: Phishing Email Detector
emoji: 🎣
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: {gradio.__version__}
app_file: app.py
pinned: false
license: mit
models:
- {MODEL_REPO}
short_description: Classify an email as safe or phishing (DistilRoBERTa)
---

Demo for [{MODEL_REPO}](https://huggingface.co/{MODEL_REPO}).
Code: https://github.com/dravyaaa/phishing-email-detector
"""
SPACE_REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch
transformers>=5.0
"""
app_py = urllib.request.urlopen(f"{GITHUB_RAW}/app.py").read()

try:
    api.create_repo(SPACE_REPO, repo_type="space", space_sdk="gradio", exist_ok=True)
except Exception as e:  # HF requires a PRO plan to host Gradio Spaces (402 Payment Required)
    print(f"⚠️  Gradio Space not created ({type(e).__name__}). Hugging Face requires PRO for Gradio Spaces;"
          " run export_onnx.py instead for a free static Space that runs the model in the browser.")
else:
    api.add_space_variable(SPACE_REPO, "MODEL_PATH", MODEL_REPO)
    for path, data in [("app.py", app_py), ("requirements.txt", SPACE_REQUIREMENTS.encode()),
                       ("README.md", SPACE_README.encode())]:
        api.upload_file(path_or_fileobj=io.BytesIO(data), path_in_repo=path, repo_id=SPACE_REPO,
                        repo_type="space", commit_message=f"Add {path}")
    print(f"✅ Space:  https://huggingface.co/spaces/{SPACE_REPO}  (first build takes ~3-5 min)")
