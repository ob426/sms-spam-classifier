"""Run the full experiment: model comparison, threshold tuning, test evaluation,
explainability and error analysis. Writes results/metrics.json and figures/*.png.

    python scripts/run_experiments.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import load_messages, split_data  # noqa: E402
from src.evaluate import (  # noqa: E402
    FN_COST,
    FP_COST,
    choose_threshold,
    classification_metrics,
    threshold_sweep,
)
from src.explain import explain_message, misclassified, top_tokens  # noqa: E402
from src.models import compare_models, cv_scores, make_pipelines, score_method, spam_scores  # noqa: E402
from src.predict import MODEL_NAME, save_model  # noqa: E402

RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SPAM_COLOUR = "#c0392b"
HAM_COLOUR = "#2c7fb8"

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def plot_confusion(y_true, y_pred, path):
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["ham", "spam"], cmap="Blues", colorbar=False, ax=ax
    )
    ax.set_title("Logistic regression, tuned threshold\n(held-out test set)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_pr_curves(y_test, test_scores, path):
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    for name, scores in test_scores.items():
        p, r, _ = precision_recall_curve(y_test, scores)
        ap = classification_metrics(y_test, scores, 0.5)["pr_auc"]
        ax.step(r, p, where="post", label=f"{name} (AP = {ap:.3f})")
    ax.set_xlabel("Recall (spam caught)")
    ax.set_ylabel("Precision (flagged messages that are spam)")
    ax.set_xlim(0.6, 1.005)
    ax.set_ylim(0.6, 1.01)
    ax.set_title("Precision-recall curves on the test set (zoomed)")
    ax.legend(loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_top_tokens(spam, ham, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.6))
    axes[0].barh(spam["token"][::-1], spam["weight"][::-1], color=SPAM_COLOUR)
    axes[0].set_title("Pushes towards spam")
    axes[1].barh(ham["token"][::-1], ham["weight"][::-1].abs(), color=HAM_COLOUR)
    axes[1].set_title("Pushes towards ham")
    for ax in axes:
        ax.set_xlabel("|coefficient|" if ax is axes[1] else "coefficient")
    fig.suptitle("Top logistic regression features (TF-IDF unigrams and bigrams)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_threshold(sweep, chosen, path):
    t = [r["threshold"] for r in sweep]
    fig, ax1 = plt.subplots(figsize=(6.4, 4.6))
    ax1.plot(t, [r["precision"] for r in sweep], label="precision", color=HAM_COLOUR)
    ax1.plot(t, [r["recall"] for r in sweep], label="recall", color=SPAM_COLOUR)
    ax1.set_xlabel("Decision threshold on P(spam)")
    ax1.set_ylabel("Precision / recall")
    ax1.set_ylim(0.5, 1.01)
    ax2 = ax1.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(t, [r["cost"] for r in sweep], color="grey", linestyle="--", label=f"cost ({FP_COST:g}×FP + FN)")
    ax2.set_ylabel("Cost, log scale (out-of-fold, training split)")
    ax2.set_yscale("log")
    ax1.axvline(chosen, color="black", linewidth=0.8, label="_nolegend_")
    ax1.text(chosen + 0.01, 0.52, f"chosen = {chosen:.2f}", fontsize=9)
    lines = [ln for ln in ax1.get_lines() + ax2.get_lines() if not ln.get_label().startswith("_")]
    ax1.legend(lines, [line.get_label() for line in lines], loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False)
    ax1.set_title("Threshold trade-off (5-fold out-of-fold probabilities)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    df = load_messages()
    X_train, X_test, y_train, y_test = split_data(df)
    print(f"{len(df)} unique messages ({int(df['y'].sum())} spam); train {len(X_train)}, test {len(X_test)}")

    # 1. Model comparison with stratified 5-fold CV on the training split.
    cv_results = compare_models(X_train, y_train)
    print("\nCross-validation (training split, default cut-off):")
    for name, m in cv_results.items():
        print(f"  {name:20s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} PR-AUC={m['pr_auc']:.3f}")

    # 2. Cost-sensitive threshold for logistic regression, from out-of-fold probabilities.
    pipelines = make_pipelines()
    lr = pipelines[MODEL_NAME]
    oof = cv_scores(lr, X_train, y_train)
    sweep = threshold_sweep(y_train, oof)
    chosen = choose_threshold(y_train, oof)
    print(f"\nChosen threshold (cost {FP_COST:g}×FP + {FN_COST:g}×FN): {chosen:.2f}")

    # 3. Fit every model on the full training split and evaluate once on the test set.
    test_scores, test_results = {}, {}
    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        scores = spam_scores(pipe, X_test)
        test_scores[name] = scores
        default = 0.5 if score_method(pipe) == "predict_proba" else 0.0
        test_results[name] = classification_metrics(y_test, scores, default)
    lr_tuned = classification_metrics(y_test, test_scores[MODEL_NAME], chosen)
    print("\nTest set:")
    for name, m in test_results.items():
        print(f"  {name:20s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} PR-AUC={m['pr_auc']:.3f} FP={m['fp']} FN={m['fn']}")
    m = lr_tuned
    print(f"  {'LR @ ' + format(chosen, '.2f'):20s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} PR-AUC={m['pr_auc']:.3f} FP={m['fp']} FN={m['fn']}")

    # 4. Explainability and error analysis.
    spam_tok, ham_tok = top_tokens(lr, n=15)
    errors = misclassified(X_test, y_test, test_scores[MODEL_NAME], chosen)
    error_rows = []
    for _, row in errors.iterrows():
        contrib = explain_message(lr, row["text"], n=4)
        error_rows.append(
            {
                "error": row["error"],
                "p_spam": round(float(row["score"]), 3),
                "text": row["text"],
                "top_contributions": [
                    {"token": t, "contribution": round(float(c), 3)}
                    for t, c in zip(contrib["token"], contrib["contribution"])
                ],
            }
        )
    print(f"\nMisclassified test messages at threshold {chosen:.2f}: {len(errors)}")
    for r in error_rows:
        print(f"  [{r['error']}, p={r['p_spam']:.3f}] {r['text'][:90]}")

    # 5. Save model, metrics and figures.
    save_model({"pipeline": lr, "threshold": chosen})
    metrics = {
        "data": {
            "unique_messages": int(len(df)),
            "spam": int(df["y"].sum()),
            "ham": int((df["y"] == 0).sum()),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
        },
        "cost_weights": {"false_positive": FP_COST, "false_negative": FN_COST},
        "cv_5fold_train": cv_results,
        "cv_logistic_tuned_threshold": classification_metrics(y_train, oof, chosen),
        "test_default_threshold": test_results,
        "test_logistic_tuned_threshold": lr_tuned,
        "chosen_threshold": chosen,
        "top_spam_tokens": [
            {"token": t, "weight": round(float(w), 3)} for t, w in zip(spam_tok["token"], spam_tok["weight"])
        ],
        "top_ham_tokens": [
            {"token": t, "weight": round(float(w), 3)} for t, w in zip(ham_tok["token"], ham_tok["weight"])
        ],
        "misclassified_test_examples": error_rows,
    }
    with open(RESULTS / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    plot_confusion(y_test, (test_scores[MODEL_NAME] >= chosen).astype(int), FIGURES / "confusion_matrix.png")
    plot_pr_curves(y_test, test_scores, FIGURES / "pr_curves.png")
    plot_top_tokens(spam_tok, ham_tok, FIGURES / "top_tokens.png")
    plot_threshold(sweep, chosen, FIGURES / "threshold_tradeoff.png")
    print(f"\nWrote {RESULTS / 'metrics.json'} and 4 figures to {FIGURES}")


if __name__ == "__main__":
    np.random.seed(42)
    main()
