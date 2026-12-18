"""Command-line spam check.

Usage:
    python -m src.predict "Congratulations! You've won a free cruise. Call now"
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

from .data import PROJECT_ROOT, load_messages, split_data
from .evaluate import choose_threshold
from .models import cv_scores, make_pipelines

MODEL_PATH = PROJECT_ROOT / "models" / "spam_model.pkl"
MODEL_NAME = "Logistic Regression"


def train_final_model() -> dict:
    """Fit the logistic regression pipeline on the training split and tune its threshold.

    The threshold is chosen from out-of-fold probabilities on the training split
    only, so the held-out test set plays no part in it.
    """
    X_train, _, y_train, _ = split_data(load_messages())
    pipeline = make_pipelines()[MODEL_NAME]
    oof = cv_scores(pipeline, X_train, y_train)
    threshold = choose_threshold(y_train, oof)
    pipeline.fit(X_train, y_train)
    return {"pipeline": pipeline, "threshold": threshold}


def save_model(model: dict, path: Path | None = None) -> None:
    path = Path(path) if path is not None else MODEL_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_model(path: Path | None = None) -> dict:
    """Load the saved model, training and caching it first if it doesn't exist yet."""
    path = Path(path) if path is not None else MODEL_PATH
    if not path.exists():
        save_model(train_final_model(), path)
    with open(path, "rb") as f:
        return pickle.load(f)


def predict(text: str, model: dict, threshold: float | None = None) -> tuple[str, float, float]:
    """Return (label, spam probability, threshold used)."""
    t = model["threshold"] if threshold is None else threshold
    prob = float(model["pipeline"].predict_proba([text])[0, 1])
    return ("spam" if prob >= t else "ham"), prob, t


def format_prediction(label: str, prob: float, threshold: float) -> str:
    return f"{label}\tP(spam)={prob:.3f}\t(threshold={threshold:.2f})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify an SMS message as spam or ham.")
    parser.add_argument("message", help="The message text (quote it).")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the tuned decision threshold (0-1).",
    )
    args = parser.parse_args(argv)
    if args.threshold is not None and not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if not args.message.strip():
        parser.error("message must not be empty")

    label, prob, t = predict(args.message, load_model(), args.threshold)
    print(format_prediction(label, prob, t))
    return 0


if __name__ == "__main__":
    sys.exit(main())
