# 06 - Naive Bayes and Logistic Regression with 5-fold CV
# run: python src/06_models.py (after 05)

import os
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_validate
from sklearn.metrics import make_scorer, f1_score, precision_score, recall_score

from data import FEAT_PATH, ROOT

df = pd.read_csv(FEAT_PATH)
X = df["clean_text"]
y = df["Recommended IND"]

# tfidf is inside the pipeline, so it is fitted only on train folds
models = {
    "Naive Bayes": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=5),
        MultinomialNB(),
    ),
    "LogReg": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=5),
        LogisticRegression(max_iter=1000),
    ),
    # same but gives more weight to the small "no" class
    "LogReg balanced": make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=5),
        LogisticRegression(max_iter=1000, class_weight="balanced"),
    ),
}

# "no" (0) is the class we care about, so metrics are for it
scoring = {
    "accuracy": "accuracy",
    "precision_no": make_scorer(precision_score, pos_label=0),
    "recall_no": make_scorer(recall_score, pos_label=0),
    "f1_no": make_scorer(f1_score, pos_label=0),
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
}

# stratified because of 82/18 imbalance
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rows = []
for name, model in models.items():
    print("running", name)
    res = cross_validate(model, X, y, cv=cv, scoring=scoring)
    row = {"model": name}
    for m in scoring:
        scores = res["test_" + m]
        row[m] = round(scores.mean(), 3)
        row[m + "_std"] = round(scores.std(), 3)
    rows.append(row)

results = pd.DataFrame(rows)
pd.set_option("display.width", 150)
print("\n5-fold CV results (mean):")
print(results[["model"] + list(scoring)].to_string(index=False))
print("\nstd over folds:")
print(results[["model"] + [m + "_std" for m in scoring]].to_string(index=False))

# VADER baseline from 05 for comparison: accuracy 0.846, f1_no 0.375

results.to_csv(os.path.join(ROOT, "reports", "cv_results.csv"), index=False)
print("\nsaved to reports/cv_results.csv")

# Extra check: keep all reviews of the same item together.
groups = df["Clothing ID"]
group_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(group_cv.split(X, y, groups))

def overlap(splits):
    return sum(groups.iloc[test].isin(groups.iloc[train]).sum()
               for train, test in splits)

print("Test reviews of items seen in training:")
print("By review:", overlap(cv.split(X, y)))
print("By item:", overlap(folds))
assert overlap(folds) == 0

check = cross_validate(models["LogReg balanced"], X, y, cv=folds, scoring=scoring)
print("Mean scores for unseen items:")
for metric in scoring:
    print(metric, round(check["test_" + metric].mean(), 3))

# Notes:
# - all models are much better than VADER only (f1_no 0.375)
# - Naive Bayes has good roc_auc (0.951) but almost always says "yes",
#   recall for "no" only 0.24. the imbalance hurts it
# - LogReg is better: accuracy 0.902, f1_no 0.68
# - LogReg balanced finds 88% of "no" reviews, f1_no 0.755,
#   precision drops to 0.66 but for a shop missing unhappy customers is worse
# - std over folds is small (<0.02), results are stable
