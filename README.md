# 🎣 Phishing Email Detector

Binary email classifier (**safe** vs **phishing**) built in Google Colab on a free-tier-class **NVIDIA T4 GPU**. It compares a classic **TF-IDF + Logistic Regression** baseline against a fine-tuned **DistilRoBERTa** transformer, digs into the errors, and ships a **Gradio** web demo.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dravyaaa/phishing-email-detector/blob/main/phishing_email_detector.ipynb)
[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Spaces-blue)](https://huggingface.co/spaces/dravaya/phishing-email-detector-demo)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Hub-yellow)](https://huggingface.co/dravaya/phishing-email-detector)

**▶ Try it:** https://huggingface.co/spaces/dravaya/phishing-email-detector-demo. The model runs entirely in your browser (int8 ONNX via Transformers.js), so pasted emails never leave your device.

## Results (held-out test set, 1,751 emails)

| Model | Accuracy | F1 (phishing) | Errors | Train time |
|---|---|---|---|---|
| TF-IDF (1–2 grams) + Logistic Regression | **98.91%** | **0.9854** | **19** | ~50 s (CPU) |
| DistilRoBERTa, fine-tuned 2 epochs | 98.63% | 0.9816 | 24 | ~3 min (T4, fp16) |

![Confusion matrices](assets/confusion_matrices.png)

Sanity check on hand-written emails the model never saw:

| Email | P(phishing) |
|---|---|
| "Your account has been suspended… verify within 24 hours at http://secure-login-update.com" | 99.7% 🚩 |
| "CONGRATULATIONS!!! You have been selected to receive a $1,000 gift card…" | 99.8% 🚩 |
| Recruiter scheduling an intro call | 0.1% ✅ |
| "Reminder: the sprint retro moved to Thursday…" | 0.0% ✅ |

## Key findings

1. **The simple baseline won, narrowly.** On this dataset a linear model over word n-grams is as good as, or slightly better than, an 82M-parameter transformer. Always measure a baseline before reaching for deep learning.
2. **The dataset leaks its sources.** The baseline's strongest "safe" features include `enron`, `vince`, `2001`, `edu`, and `linguistics`, and its "phishing" features include `2004`, `2005`, and `click here`. That means the models partly learn *which corpus and era an email came from* (Enron corporate mail and academic mailing lists vs. mid-2000s spam), not just what phishing looks like. Expect ~98–99% here to overstate real-world performance on modern phishing.
3. **Truncation costs the transformer.** DistilRoBERTa reads only the first 256 tokens. The median email is ~167 words, but the 90th percentile is ~750, so the transformer misses signal at the end of long emails that TF-IDF still sees.
4. **Not all errors are equal.** A *false negative* (phishing marked safe) is the dangerous one in security, so the confusion matrix matters more than accuracy alone.

## What's in the notebook

1. GPU check (`nvidia-smi`, PyTorch/CUDA)
2. Load [`zefang-liu/phishing-email-dataset`](https://huggingface.co/datasets/zefang-liu/phishing-email-dataset), drop empty rows and **exact duplicates** (prevents train/test leakage): 17,505 unique emails, ~37% phishing
3. Stratified 80/10/10 train/validation/test split
4. TF-IDF + Logistic Regression baseline, plus its most influential terms
5. Fine-tuning `distilroberta-base` with the Hugging Face `Trainer` (lr 2e-5, batch 32, fp16, best checkpoint by validation F1)
6. Test-set comparison, confusion matrices, and error analysis (false negatives vs. false positives)
7. Inference on unseen emails
8. Gradio demo with a public share link
9. Model export

## Run it

**Colab (recommended):** click the badge above → `Runtime → Change runtime type → T4 GPU` → `Run all`. Total runtime is about 6 minutes.

**Locally:**
```bash
git clone https://github.com/dravyaaa/phishing-email-detector
cd phishing-email-detector
pip install -r requirements.txt
jupyter notebook phishing_email_detector.ipynb   # trains and saves ./phish-detector
python app.py                                    # launches the Gradio demo
```
`app.py` also runs unchanged as a [Hugging Face Space](https://huggingface.co/spaces). Push the trained model to the Hub and set `MODEL_PATH=<user>/<model>`.

## Deployment

| Piece | Where | How |
|---|---|---|
| Model (PyTorch + ONNX) | [`dravaya/phishing-email-detector`](https://huggingface.co/dravaya/phishing-email-detector) | `deploy_to_hf.py` pushes weights + model card |
| Browser demo | [`dravaya/phishing-email-detector-demo`](https://huggingface.co/spaces/dravaya/phishing-email-detector-demo) | `export_onnx.py` exports to ONNX, quantizes to int8 (329 MB → 83 MB), verifies against PyTorch, creates a free **static** Space from [`space/index.html`](space/index.html) |
| Gradio app | local / HF PRO | `python app.py` (Hugging Face now requires PRO to host Gradio Spaces) |

Use the model from Python:
```python
from transformers import pipeline
clf = pipeline("text-classification", model="dravaya/phishing-email-detector", truncation=True, max_length=256)
clf("Your account has been suspended. Verify your identity at http://secure-login-update.com")
```

## Environment notes

Built on Colab with PyTorch 2.14, **transformers 5.22**, and datasets 4.8. Transformers 5 removed `TrainingArguments(warmup_ratio=...)`, so the notebook computes `warmup_steps` instead.

## Next steps

- Evaluate on **modern** phishing (QR-code lures, MFA-fatigue, invoice fraud) to measure real generalisation
- Strip source artifacts (signatures, dates, `enron`) and retrain to see how much accuracy was shortcut learning
- Chunk long emails or use a long-context model instead of truncating at 256 tokens
- Add token-level explanations (SHAP / integrated gradients) to the demo

## Disclaimer

This is a research and learning project, not a production email filter. Don't rely on it to decide whether an email is safe.

## License

[MIT](LICENSE)
