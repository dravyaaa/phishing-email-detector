"""Gradio demo for the fine-tuned phishing email classifier.

Usage:
    python app.py                       # loads ./phish-detector (saved by the notebook)
    MODEL_PATH=<hf-user>/<repo> python app.py   # or a model pushed to the Hugging Face Hub

Also works as-is as a Hugging Face Space (set MODEL_PATH in the Space's variables).
"""
import os

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_PATH = os.environ.get("MODEL_PATH", "phish-detector")
MAX_LEN = 256

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device).eval()


def classify(email: str) -> dict:
    """Return class probabilities for a single email body."""
    if not email or not email.strip():
        return {"safe": 0.0, "phishing": 0.0}
    enc = tokenizer(email, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(device)
    with torch.no_grad():
        p_phish = torch.softmax(model(**enc).logits, dim=-1)[0, 1].item()
    return {"phishing": p_phish, "safe": 1 - p_phish}


EXAMPLES = [
    "Dear customer, your account has been suspended due to unusual activity. Verify your identity "
    "within 24 hours at http://secure-login-update.com or your account will be permanently closed.",
    "Hi, thanks for applying to the Software Engineer role. Are you free Tuesday at 2pm ET for a "
    "30 minute intro call with the hiring manager?",
    "CONGRATULATIONS!!! You have been selected to receive a $1,000 gift card. Click here to claim "
    "your reward now, limited time only!",
    "Reminder: the sprint retro moved to Thursday. Please add your notes to the shared doc before then.",
]

demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=12, label="Paste an email"),
    outputs=gr.Label(num_top_classes=2, label="Verdict"),
    title="Phishing Email Detector",
    description="DistilRoBERTa fine-tuned on ~17.5k labelled emails. Research demo - not a production filter.",
    examples=[[e] for e in EXAMPLES],
)

if __name__ == "__main__":
    demo.launch()
