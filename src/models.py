"""TF-IDF pipelines and model comparison."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data import RANDOM_STATE
from .evaluate import classification_metrics


def make_vectorizer() -> TfidfVectorizer:
    """Word unigrams and bigrams with sublinear TF scaling.

    The token pattern keeps single characters and digits, because things like
    "£", phone-number fragments and "2" ("text WIN to...") carry signal in SMS.
    """
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b|£",
    )


def make_pipelines() -> dict[str, Pipeline]:
    """The three candidate models, each behind the same TF-IDF front end."""
    return {
        "Multinomial NB": Pipeline(
            [("tfidf", make_vectorizer()), ("clf", MultinomialNB(alpha=0.1))]
        ),
        "Logistic Regression": Pipeline(
            [
                ("tfidf", make_vectorizer()),
                (
                    "clf",
                    LogisticRegression(
                        C=10.0,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Linear SVM": Pipeline(
            [("tfidf", make_vectorizer()), ("clf", LinearSVC(C=1.0, random_state=RANDOM_STATE))]
        ),
    }


def score_method(pipeline: Pipeline) -> str:
    """Name of the method that gives a continuous spam score for this pipeline."""
    return "predict_proba" if hasattr(pipeline, "predict_proba") else "decision_function"


def spam_scores(pipeline: Pipeline, texts) -> np.ndarray:
    """Continuous score where higher means more spam-like."""
    if score_method(pipeline) == "predict_proba":
        return pipeline.predict_proba(texts)[:, 1]
    return pipeline.decision_function(texts)


def cv_scores(pipeline: Pipeline, X, y, n_splits: int = 5, random_state: int = RANDOM_STATE):
    """Out-of-fold spam scores from stratified k-fold cross-validation."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    method = score_method(pipeline)
    oof = cross_val_predict(pipeline, X, y, cv=cv, method=method)
    return oof[:, 1] if method == "predict_proba" else oof


def compare_models(X_train, y_train, n_splits: int = 5) -> dict[str, dict]:
    """Cross-validated metrics for every candidate, at each model's default cut-off."""
    results = {}
    for name, pipe in make_pipelines().items():
        scores = cv_scores(pipe, X_train, y_train, n_splits=n_splits)
        default_threshold = 0.5 if score_method(pipe) == "predict_proba" else 0.0
        results[name] = classification_metrics(y_train, scores, default_threshold)
    return results
