import numpy as np
import pytest

from src.explain import explain_message, misclassified, top_tokens
from src.models import make_pipelines, spam_scores


@pytest.mark.parametrize("name", ["Multinomial NB", "Logistic Regression", "Linear SVM"])
def test_each_pipeline_fits_and_predicts(name, splits):
    X_train, X_test, y_train, y_test = splits
    pipe = make_pipelines()[name].fit(X_train, y_train)
    preds = pipe.predict(X_test)
    assert preds.shape == (len(X_test),)
    assert set(np.unique(preds)) <= {0, 1}
    # A sanity floor well below the observed results, to catch a broken pipeline.
    assert (preds == y_test.to_numpy()).mean() > 0.95
    assert spam_scores(pipe, X_test).shape == (len(X_test),)


def test_probabilities_are_valid(fitted_lr):
    probs = fitted_lr.predict_proba(["hello", "FREE entry, txt WIN to 80086"])
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_obvious_messages(fitted_lr):
    spam = "URGENT! You have won a £1000 prize. Call 09061701461 to claim now"
    ham = "Are you still coming round for dinner later? I'll cook"
    p_spam, p_ham = fitted_lr.predict_proba([spam, ham])[:, 1]
    assert p_spam > 0.9
    assert p_ham < 0.1


def test_top_tokens_have_correct_signs(fitted_lr):
    spam, ham = top_tokens(fitted_lr, n=10)
    assert len(spam) == len(ham) == 10
    assert (spam["weight"] > 0).all()
    assert (ham["weight"] < 0).all()
    assert spam["weight"].is_monotonic_decreasing


def test_explain_message_contributions_sum_to_logit(fitted_lr):
    text = "Free entry to win a prize, text now"
    contrib = explain_message(fitted_lr, text, n=1000)
    intercept = fitted_lr.named_steps["clf"].intercept_[0]
    logit = fitted_lr.decision_function([text])[0]
    assert contrib["contribution"].sum() + intercept == pytest.approx(logit)


def test_misclassified_only_returns_errors():
    errors = misclassified(["a", "b", "c", "d"], [0, 1, 0, 1], [0.9, 0.2, 0.1, 0.8], threshold=0.5)
    assert list(errors["error"]) == ["false positive", "false negative"]
