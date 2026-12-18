"""Model loading + inference.

Backend priority (first one that works wins):
1. Fine-tuned DistilBERT saved in  model/artifacts/distilbert_agnews/
2. Fine-tuned DistilBERT on the Hugging Face Hub, id given in env var HF_MODEL_ID
3. TF-IDF + Linear SVM baseline saved in  model/artifacts/tfidf_svm.joblib
"""
import os
from functools import lru_cache
from pathlib import Path

from .preprocess import clean_text

ARTIFACTS = Path(__file__).parent / "artifacts"
BERT_DIR = ARTIFACTS / "distilbert_agnews"
BASELINE_PATH = ARTIFACTS / "tfidf_svm.joblib"
MAX_LEN = 256


@lru_cache(maxsize=1)
def _load():
    """Returns (backend_name, predict_proba_fn, labels)."""
    hub_id = os.environ.get("HF_MODEL_ID")
    source = str(BERT_DIR) if BERT_DIR.exists() else hub_id
    if source:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(source)
        model = AutoModelForSequenceClassification.from_pretrained(source).eval()
        labels = [model.config.id2label[i] for i in range(model.config.num_labels)]

        def proba(text: str):
            enc = tokenizer(text, truncation=True, max_length=MAX_LEN, return_tensors="pt")
            with torch.no_grad():
                logits = model(**enc).logits
            return torch.softmax(logits, dim=-1)[0].tolist()

        return "DistilBERT (fine-tuned)", proba, labels

    if BASELINE_PATH.exists():
        import joblib

        bundle = joblib.load(BASELINE_PATH)
        pipe, labels = bundle["pipeline"], bundle["labels"]

        def proba(text: str):
            return pipe.predict_proba([text])[0].tolist()

        return "TF-IDF + Linear SVM (baseline)", proba, labels

    raise FileNotFoundError(
        "No model found. Run the notebook and copy its exported files into "
        "model/artifacts/ (see README), or set HF_MODEL_ID."
    )


def get_backend_name() -> str:
    return _load()[0]


def inference(text: str) -> dict:
    """Classify one news article.

    Returns {"label": str, "confidence": float, "scores": {label: prob}, "backend": str}.
    """
    text = clean_text(text)
    if len(text.split()) < 3:
        raise ValueError("Please enter a longer piece of text (at least a few words).")
    backend, proba, labels = _load()
    probs = proba(text)
    scores = {lab: float(p) for lab, p in zip(labels, probs)}
    best = max(scores, key=scores.get)
    return {"label": best, "confidence": scores[best], "scores": scores, "backend": backend}
