# SMS spam classifier, with a look inside the model

A text classifier that separates spam from ordinary ("ham") SMS messages, built with TF-IDF features and three linear models. Beyond the headline scores, I wanted to answer two practical questions: what is the model actually paying attention to, and where should the decision threshold sit when the two kinds of mistake don't cost the same?

## Overview

- **Data:** the UCI SMS Spam Collection, 5,574 labelled messages (5,171 after removing exact duplicates; 653 spam, 4,518 ham).
- **Models:** Multinomial Naive Bayes, Logistic Regression and a Linear SVM, all behind the same TF-IDF pipeline.
- **Evaluation:** stratified 5-fold cross-validation on an 80% training split, then a single evaluation on a 20% held-out test set (1,035 messages).
- **Decision threshold:** tuned for a cost function in which a false positive costs five times as much as a missed spam.
- **Explainability:** the tokens that push hardest towards each class, per-message token contributions, and an error analysis of every misclassified test message.
- **CLI:** `python -m src.predict "message text"` prints the label and the spam probability.

## Why it matters

A spam filter makes two kinds of mistake, and they aren't equal.

- A **false negative** (spam reaching the inbox) is a mild annoyance. The person deletes it in a second.
- A **false positive** (a real message sent to spam) can be costly and is often invisible. A message from a friend, a delivery code or a GP appointment reminder that nobody sees is worse than a scam text that somebody ignores. It also damages trust: once people learn that the filter hides real messages, they start checking the spam folder by hand, which defeats the point of having one.

So accuracy, or even F1, is the wrong target on its own. I report precision (how many flagged messages really are spam), recall (how much spam is caught) and PR-AUC. I then choose the threshold by minimising an explicit cost, **5 × false positives + 1 × false negatives**. The 5:1 ratio is a judgement call rather than a measured figure, which is why the cost weights are set as constants in `src/evaluate.py` and are easy to change.

## Approach

1. **Loading and cleaning** (`src/data.py`). The file is read as raw tab-separated text with quoting disabled, because some messages contain stray quotation marks. I drop 403 exact duplicate messages before splitting. Otherwise identical texts (mostly repeated spam campaigns) can appear in both the training and test sets and inflate the test score.
2. **Features** (`src/models.py`). TF-IDF over word unigrams and bigrams, lower-cased, with sublinear term frequency and a minimum document frequency of 2. I changed the default token pattern so that single characters, digits and the `£` sign are kept: in SMS, "£", "2" (as in "txt WIN 2 ...") and short codes carry a lot of signal.
3. **Model comparison.** Stratified 5-fold CV on the training split only, using out-of-fold scores so every training message is scored by a model that didn't see it. For logistic regression, I used class-balanced weights because they gave the lowest out-of-fold cost on the training data. The test set wasn't used for that choice.
4. **Threshold tuning** (`src/evaluate.py`). I swept the logistic regression threshold from 0.05 to 0.95 using the out-of-fold probabilities and picked the value with the lowest cost. That gave **0.64**. The held-out test set was used once at the end, to report results.
5. **Explainability** (`src/explain.py`). Because the model is linear in TF-IDF features, each token's contribution to a message's log-odds is simply its TF-IDF weight × its coefficient. These contributions plus the intercept add up exactly to the model's score, and a unit test checks this. I use them to explain individual errors.

I carried logistic regression forward as the main model even though it doesn't win every metric (see below). It gives usable probabilities for thresholding and the CLI, and its coefficients can be read directly.

## Results

### Cross-validation (training split, 4,136 messages, default cut-off)

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Multinomial NB | 0.994 | 0.912 | 0.951 | 0.974 |
| Logistic Regression (balanced) | 0.976 | 0.944 | 0.960 | 0.981 |
| Linear SVM | 0.994 | 0.925 | 0.958 | 0.981 |

### Held-out test set (1,035 messages: 904 ham, 131 spam)

| Model | Threshold | Precision | Recall | F1 | PR-AUC | False positives | Missed spam |
|---|---|---|---|---|---|---|---|
| Multinomial NB | 0.5 | 0.983 | 0.908 | 0.944 | 0.982 | 2 | 12 |
| Logistic Regression | 0.5 | 0.952 | 0.916 | 0.934 | 0.981 | 6 | 11 |
| Linear SVM | decision function 0 | 0.991 | 0.878 | 0.931 | 0.986 | 1 | 16 |
| **Logistic Regression, tuned** | **0.64** | **0.975** | **0.878** | **0.924** | **0.981** | **3** | **16** |

What I take from this:

- **All three models perform similarly.** PR-AUC sits between 0.98 and 0.99 for each. On a test set with 131 spam messages, one message is worth 0.8 percentage points of recall, so the differences between models are a handful of messages and I wouldn't read much into the ranking.
- **Threshold tuning did what it was meant to do.** On the training folds, moving logistic regression from 0.5 to 0.64 cut false positives from 12 to 3 and raised missed spam from 29 to 36. On the test set it halved false positives (6 to 3) and missed 5 more spam messages. Under the 5:1 cost, that lowers the test cost from 41 to 31. F1 drops slightly, which is expected: F1 weights both errors equally, and that's the assumption I'm rejecting.
- **To be candid, Naive Bayes and the SVM are already conservative by default.** Their test costs (22 and 21) are lower than the tuned logistic regression's. If the only goal were the fewest false positives, the SVM would be a perfectly reasonable choice. I kept logistic regression for its probabilities and its readable per-token explanations.

## Figures

**Confusion matrix:** logistic regression at the tuned threshold, on the test set.

![Confusion matrix](figures/confusion_matrix.png)

**Precision-recall curves** for all three models on the test set (axes zoomed to the region of interest).

![Precision-recall curves](figures/pr_curves.png)

**The tokens that push hardest towards spam and towards ham** (logistic regression coefficients).

![Top tokens](figures/top_tokens.png)

**Threshold trade-off.** Precision, recall and cost against the threshold, from out-of-fold probabilities on the training split.

![Threshold trade-off](figures/threshold_tradeoff.png)

## What the model has learned

**Towards spam:** `£`, `call`, `text`, `txt`, `free`, `reply`, `2`, `to`, `www`, `mobile`, `150p`, `uk`, `com`, `your`, `stop`. These are the vocabulary of premium-rate marketing: prices, calls to action ("call", "reply", "txt"), URLs and opt-out instructions ("stop").

**Towards ham:** `i`, `me`, `my`, `ok`, `that`, `at`, `gt`, `lt`, `lt gt`, `its`, `he`, `then`, `da`, `k`, `later`. Real messages are written in the first person, about specific people and plans, in a casual style ("ok", "k", "later").

One finding stood out. `lt` and `gt` come from HTML-escaped placeholders (`&lt;#&gt;`) that appear in 240 messages, **every one of them labelled ham**. They are an artefact of how part of the corpus was collected, not a property of real SMS. The model has learned "contains `&lt;#&gt;` → ham", which would mean nothing in deployment. This is exactly the kind of shortcut that is easy to miss unless you look at the coefficients.

## Error analysis

At the tuned threshold the model makes 19 errors on the 1,035 test messages: 16 missed spam and 3 false positives. The full list, each with its top token contributions, is in `results/metrics.json`.

**False positives (3):**

- *"I (Career Tel) have added u as a contact on INDYAROCKS.COM to send FREE SMS. To remove from phonebook - sms NO to ..."* (P(spam) = 0.84). Pushed by `sms`, `free` and `com`. This is an automated service notification with an opt-out instruction. I'd argue the ham label is debatable, and most people would call it spam.
- *"Your daily text from me – a favour this time"* (0.69). Pushed mainly by `text` and `your`, two of the strongest spam words, even though the message is personal.
- *"Dont you have message offer"* (0.67). The bigram `you have` (as in "you have won") and `offer` outweigh the conversational context. It is very short, so a few tokens decide it.

**Missed spam (16)** falls into a few clear groups:

- **Too little text to go on.** For example, *"ringtoneking 84484"* (P(spam) = 0.04): a brand name and a short code, both unseen or rare in training.
- **Spam written to sound personal.** Adult and chat-line messages such as *"Hi its LUCY Hubby at meetins all day..."* use first-person, casual language (`i`, `u`, `me`), which is the model's strongest evidence for ham.
- **Spam that doesn't look like marketing.** A quiz question about a film, a "Latest News!" joke and a "Missed call alert" all lack the usual `£`/`free`/`txt` cues.
- **Borderline labels.** *"Bought one ringtone and now getting texts costing 3 pound offering more tones etc"* is labelled spam, but reads like a person complaining about spam.

The pattern is consistent: the model is a strong detector of *commercial vocabulary*, and it is weakest where spammers imitate personal messages or where labels are ambiguous.

## What I'd do next

- **Character n-grams.** These would handle obfuscation and short codes ("txt", "2nite", "084...") better than word tokens alone.
- **Strip or normalise artefacts** such as `&lt;#&gt;` before training, then re-check how much performance depended on them.
- **Calibrate probabilities** (for example with isotonic regression on the training folds) so that "P(spam) = 0.9" means what it says.
- **Repeated CV with confidence intervals.** With only 131 spam messages in the test set, differences between models of a few messages need intervals before they mean anything.
- **Test against newer spam.** This corpus dates from around 2011. Modern smishing (fake parcel and bank texts with links) looks different, and I'd expect performance to drop on it.
- **A small user study on explanations.** Does showing the top contributing tokens help people decide whether to trust a flagged message? That's the question I find most interesting from a human-centred point of view.

## How to run

Requires Python 3.10+.

```bash
pip install -r requirements.txt

# Run every experiment: writes results/metrics.json, figures/*.png and models/spam_model.pkl
python scripts/run_experiments.py

# Classify a message (trains and caches the model on first use if needed)
python -m src.predict "WINNER! Claim your £900 prize now, call 09061701461"
# spam	P(spam)=...	(threshold=0.64)

# Optional: override the threshold
python -m src.predict "Are we still on for tonight?" --threshold 0.5

# Tests
python -m pytest
```

## Project structure

```
sms-spam-classifier/
├── data/
│   └── SMSSpamCollection        # UCI SMS Spam Collection (tab-separated)
├── figures/                     # PNGs written by run_experiments.py
├── results/
│   └── metrics.json             # all reported numbers, plus misclassified examples
├── scripts/
│   └── run_experiments.py       # end-to-end experiment
├── src/
│   ├── data.py                  # loading, de-duplication, stratified split
│   ├── models.py                # TF-IDF pipelines, cross-validation, model comparison
│   ├── evaluate.py              # metrics, cost function, threshold selection
│   ├── explain.py               # top tokens, per-message contributions, error table
│   └── predict.py               # command-line interface
├── tests/                       # pytest suite
├── requirements.txt
├── LICENSE
└── README.md
```

## Data

The data is the **SMS Spam Collection** by Tiago A. Almeida and José María Gómez Hidalgo, published in the UCI Machine Learning Repository under a [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/) licence. A copy is included in `data/` unchanged.

- Almeida, T. A. & Gómez Hidalgo, J. M. (2011). *SMS Spam Collection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
- Almeida, T. A., Gómez Hidalgo, J. M. & Yamakami, A. (2011). Contributions to the study of SMS spam filtering: new collection and results. *Proceedings of the 11th ACM Symposium on Document Engineering (DocEng '11)*, 259–262.

## Licence

The code is released under the MIT licence (see `LICENSE`). The dataset keeps its original CC BY 4.0 licence.
