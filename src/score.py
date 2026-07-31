"""FinBERT inference.

FinBERT returns probabilities over positive, neutral, and negative. Those are
reduced to a single net score in [-1, 1] as positive minus negative, leaving
neutral to dampen the magnitude rather than push direction.

A caveat worth stating in any writeup that uses these scores: FinBERT was
trained on a particular corpus of financial text. Applied to a different
document type, its calibration is an assumption rather than a known quantity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MODEL_NAME = "ProsusAI/finbert"
MAX_TOKENS = 512


class FinBertScorer:
    """Batched FinBERT scoring with lazy model loading."""

    def __init__(self, model_name: str = MODEL_NAME, device: str | None = None, batch_size: int = 16):
        self.model_name = model_name
        self.batch_size = batch_size
        self._device = device
        self._model = None
        self._tokenizer = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.to(self._device).eval()

    def score_texts(self, texts: list[str]) -> pd.DataFrame:
        """Return positive, negative, neutral, and net score per document."""
        import torch

        self._load()
        rows = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            enc = self._tokenizer(
                batch, truncation=True, max_length=MAX_TOKENS,
                padding=True, return_tensors="pt",
            ).to(self._device)
            with torch.no_grad():
                probs = torch.softmax(self._model(**enc).logits, dim=-1).cpu().numpy()
            rows.append(probs)

        p = np.vstack(rows) if rows else np.empty((0, 3))
        out = pd.DataFrame(p, columns=["positive", "negative", "neutral"])
        out["net"] = out["positive"] - out["negative"]
        return out

    def score_documents(self, documents: pd.DataFrame) -> pd.DataFrame:
        """Score a document frame, preserving ticker and publication date."""
        scores = self.score_texts(documents["text"].tolist())
        return pd.concat(
            [documents[["ticker", "published", "doc_id"]].reset_index(drop=True), scores],
            axis=1,
        )


def winsorize(scores: pd.Series, lower: float = 0.05, upper: float = 0.95) -> pd.Series:
    """Trim extremes before standardizing.

    FinBERT produces occasional saturated outputs on short or boilerplate
    text. Left untrimmed, a handful of documents dominate a sector average.
    """
    s = scores.dropna()
    return s.clip(s.quantile(lower), s.quantile(upper))
