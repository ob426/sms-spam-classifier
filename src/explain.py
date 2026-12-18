"""Explainability helpers for the TF-IDF + logistic regression model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline


def top_tokens(pipeline: Pipeline, n: int = 15) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features with the largest positive (spam) and negative (ham) coefficients."""
    vocab = np.asarray(pipeline.named_steps["tfidf"].get_feature_names_out())
    coefs = pipeline.named_steps["clf"].coef_.ravel()
    order = np.argsort(coefs)
    spam = pd.DataFrame({"token": vocab[order[::-1][:n]], "weight": coefs[order[::-1][:n]]})
    ham = pd.DataFrame({"token": vocab[order[:n]], "weight": coefs[order[:n]]})
    return spam, ham


def explain_message(pipeline: Pipeline, text: str, n: int = 5) -> pd.DataFrame:
    """Per-token contributions (TF-IDF value x coefficient) for a single message."""
    vec = pipeline.named_steps["tfidf"]
    coefs = pipeline.named_steps["clf"].coef_.ravel()
    row = vec.transform([text]).tocoo()
    vocab = vec.get_feature_names_out()
    contrib = pd.DataFrame(
        {"token": vocab[row.col], "contribution": row.data * coefs[row.col]}
    )
    contrib = contrib.reindex(contrib["contribution"].abs().sort_values(ascending=False).index)
    return contrib.head(n).reset_index(drop=True)


def misclassified(texts, y_true, scores, threshold: float) -> pd.DataFrame:
    """Table of errors at a threshold, most confident mistakes first."""
    df = pd.DataFrame(
        {"text": list(texts), "y_true": np.asarray(y_true), "score": np.asarray(scores)}
    )
    df["y_pred"] = (df["score"] >= threshold).astype(int)
    errors = df[df["y_true"] != df["y_pred"]].copy()
    errors["error"] = np.where(errors["y_pred"] == 1, "false positive", "false negative")
    errors["confidence"] = (errors["score"] - threshold).abs()
    return errors.sort_values("confidence", ascending=False).reset_index(drop=True)
