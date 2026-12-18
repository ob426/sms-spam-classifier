"""Loading and splitting the UCI SMS Spam Collection."""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "SMSSpamCollection"

LABELS = ("ham", "spam")
RANDOM_STATE = 42


def load_messages(path: str | Path = DATA_PATH, drop_duplicates: bool = True) -> pd.DataFrame:
    """Load the tab-separated dataset into a DataFrame.

    Returns columns ``label`` ("ham"/"spam"), ``text`` and ``y`` (1 for spam, 0 for ham).
    Exact duplicate messages are dropped by default so the same text cannot
    appear in both the training and test sets.
    """
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        quoting=csv.QUOTE_NONE,
        dtype=str,
        keep_default_na=False,
    )
    df["label"] = df["label"].str.strip().str.lower()
    unknown = set(df["label"]) - set(LABELS)
    if unknown:
        raise ValueError(f"Unexpected labels in {path}: {sorted(unknown)}")
    if drop_duplicates:
        df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["y"] = (df["label"] == "spam").astype(int)
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = RANDOM_STATE):
    """Stratified train/test split. Returns (X_train, X_test, y_train, y_test)."""
    return train_test_split(
        df["text"],
        df["y"],
        test_size=test_size,
        stratify=df["y"],
        random_state=random_state,
    )
