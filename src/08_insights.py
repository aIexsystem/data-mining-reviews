# 08 - insights: words with biggest weights and model mistakes
# run: python src/08_insights.py (after 07)

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from data import FEAT_PATH, FIG_DIR

df = pd.read_csv(FEAT_PATH)

# fit on all data only to read the weights, scores are already from CV
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=5)
X = tfidf.fit_transform(df["clean_text"])
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X, df["Recommended IND"])

words = np.array(tfidf.get_feature_names_out())
coef = model.coef_[0]  # positive = "yes", negative = "no"
order = np.argsort(coef)

top_no = pd.Series(coef[order[:15]], index=words[order[:15]])
top_yes = pd.Series(coef[order[-15:]], index=words[order[-15:]])
print("strongest words for 'no':")
print(top_no.round(2))
print("\nstrongest words for 'yes':")
print(top_yes[::-1].round(2))

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
top_no[::-1].plot(kind="barh", ax=ax[0], color="indianred", title="Words for 'no'")
top_yes.plot(kind="barh", ax=ax[1], color="seagreen", title="Words for 'yes'")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "08_top_coefficients.png"))
plt.close()
print("\nsaved 08_top_coefficients.png")

# ---- mistakes ----
pred = pd.read_csv(os.path.join(os.path.dirname(FEAT_PATH), "predictions.csv"))

# Count each review once, even if the phrase appears twice.
phrase = pred["text"].str.contains("wanted to love", case=False, regex=False)
pair = df["clean_text"].str.contains(r"\bwanted love\b")
print("Original phrase:", phrase.sum())
print("Cleaned word pair:", pair.sum())
print(pd.crosstab(pred.loc[phrase, "Recommended IND"], pred.loc[phrase, "pred"]))

missed = pred[(pred["Recommended IND"] == 0) & (pred["pred"] == 1)]
false_no = pred[(pred["Recommended IND"] == 1) & (pred["pred"] == 0)]

print("\nmissed 'no' by rating:")
print(missed["Rating"].value_counts().sort_index())
print("\nfalse 'no' by rating:")
print(false_no["Rating"].value_counts().sort_index())

# error rate by department
pred["error"] = pred["Recommended IND"] != pred["pred"]
print("\nerror rate by department:")
print(pred.groupby("Department Name")["error"].mean().sort_values().round(3))

print("\nexamples of missed 'no':")
for t in missed["text"].sample(3, random_state=1):
    print("-", t[:200])
print("\nexamples of false 'no':")
for t in false_no["text"].sample(3, random_state=1):
    print("-", t[:200])

# Notes:
# - top "no" words are about fit and quality: unflattering, huge, cheap, poor,
#   and about returns: returned, returning, return
# - "wanted love" is a strong "no" bigram, people hoped and got disappointed
# - "not" is strongly negative but "not too" is positive ("not too tight")
# - top "yes" words: love, great, perfect, comfortable, soft, compliment
# - most mistakes are 3 and 4 star reviews, they are mixed
#   ("great color but too long"), even a person could guess wrong here
# - many false "no" are people who had problems with size but kept the item
# - Trend has the most errors (19.5%) but only 118 reviews
