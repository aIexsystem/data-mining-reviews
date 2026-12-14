# 07 - metrics for the best model (LogReg balanced)
# run: python src/07_metrics.py (after 05)

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from data import FEAT_PATH, FIG_DIR

df = pd.read_csv(FEAT_PATH)
X = df["clean_text"]
y = df["Recommended IND"]

model = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=5),
    LogisticRegression(max_iter=1000, class_weight="balanced"),
)

# same folds as in 06. every review gets a prediction from
# a model that did not see it in training
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
pred = cross_val_predict(model, X, y, cv=cv)

print(classification_report(y, pred, target_names=["no", "yes"], digits=3))

cm = confusion_matrix(y, pred)
print("confusion matrix (rows = true, cols = predicted):")
print(cm)

ConfusionMatrixDisplay(cm, display_labels=["no", "yes"]).plot(cmap="Blues", values_format="d")
plt.title("LogReg balanced, 5-fold CV")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "07_confusion_matrix.png"))
plt.close()
print("saved 07_confusion_matrix.png")

# save predictions, will use them to look at errors
df["pred"] = pred
df[["text", "Rating", "Department Name", "Recommended IND", "pred"]].to_csv(
    os.path.join(os.path.dirname(FEAT_PATH), "predictions.csv"), index=False
)
print("saved data/processed/predictions.csv")

# Notes:
# - 3597 of 4100 "no" reviews found (recall 0.877), 503 missed
# - 1833 "yes" reviews marked as "no", so precision for "no" is 0.66
# - for "yes" everything is high (f1 0.935)
# - next: look at the mistakes and at the words with biggest weights
