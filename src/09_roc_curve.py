# 09 - ROC curves for all models + VADER
# run: python src/09_roc_curve.py (after 05)

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_curve, roc_auc_score

from data import FEAT_PATH, FIG_DIR

df = pd.read_csv(FEAT_PATH)
X = df["clean_text"]
y = df["Recommended IND"]

models = {
    "Naive Bayes": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=5),
        MultinomialNB(),
    ),
    "LogReg": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=5),
        LogisticRegression(max_iter=1000),
    ),
    "LogReg balanced": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=5),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    ),
}

# same folds as in 06 and 07
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

plt.figure(figsize=(6, 6))
for name, model in models.items():
    proba = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
    fpr, tpr, _ = roc_curve(y, proba)
    auc = roc_auc_score(y, proba)
    print(f"{name}: auc {auc:.3f}")
    plt.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")

# VADER compound as a score, no training needed
fpr, tpr, _ = roc_curve(y, df["vader_compound"])
auc = roc_auc_score(y, df["vader_compound"])
print(f"VADER: auc {auc:.3f}")
plt.plot(fpr, tpr, linestyle="--", label=f"VADER (AUC {auc:.3f})")

plt.plot([0, 1], [0, 1], color="grey", linestyle=":", label="random")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curves, 5-fold CV")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "09_roc_curve.png"))
plt.close()
print("saved 09_roc_curve.png")

# Notes:
# - all three text models are almost the same here (AUC 0.951-0.955),
#   the curves lie on top of each other
# - so NB is not bad at ranking, its problem in 06 is only the 0.5 threshold
# - "balanced" does not change AUC, it just moves the threshold point
# - VADER is much lower (0.809), a model trained on these reviews is clearly better
