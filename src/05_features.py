# 05 - features: TF-IDF and VADER sentiment
# run: python src/05_features.py (after 03)

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from data import PREP_PATH, FEAT_PATH, FIG_DIR

df = pd.read_csv(PREP_PATH)
y = df["Recommended IND"]

# ---- TF-IDF ----
# here only to look at it. for the models the vectorizer will be fitted
# inside cross validation, otherwise test folds leak into the vocabulary
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=5)
X = tfidf.fit_transform(df["clean_text"])
words = np.array(tfidf.get_feature_names_out())
print("tfidf matrix:", X.shape)
print("bigrams in vocabulary:", sum(" " in w for w in words))

# average tfidf of each term in yes and no reviews
mean_yes = np.asarray(X[(y == 1).values].mean(axis=0)).ravel()
mean_no = np.asarray(X[(y == 0).values].mean(axis=0)).ravel()
diff = mean_no - mean_yes
print("\nterms with higher tfidf in 'no':")
print(list(words[np.argsort(diff)[::-1][:20]]))
print("\nterms with higher tfidf in 'yes':")
print(list(words[np.argsort(diff)[:20]]))

# ---- VADER ----
# VADER works on the original text, it uses caps, "!" and stopwords like "not"
nltk.download("vader_lexicon", quiet=True)
sia = SentimentIntensityAnalyzer()
scores = df["text"].apply(sia.polarity_scores).apply(pd.Series)
df = pd.concat([df, scores.add_prefix("vader_")], axis=1)

print("\nvader compound by recommend:")
print(df.groupby("Recommended IND")["vader_compound"].describe().round(3))

# simple baseline: positive sentiment = recommend
pred = (df["vader_compound"] >= 0.05).astype(int)
print("\nVADER only baseline (compound >= 0.05 -> recommend):")
print("accuracy:", round(accuracy_score(y, pred), 3))
print("f1 for 'no':", round(f1_score(y, pred, pos_label=0), 3))
print(confusion_matrix(y, pred))

# how many "no" reviews still look positive for VADER
no_pos = ((y == 0) & (pred == 1)).sum()
print("not recommended but positive vader:", no_pos, "of", (y == 0).sum())

plt.hist(df.loc[y == 1, "vader_compound"], bins=40, alpha=0.6, density=True, label="recommend yes")
plt.hist(df.loc[y == 0, "vader_compound"], bins=40, alpha=0.6, density=True, label="recommend no")
plt.title("VADER compound score")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "05_vader.png"))
plt.close()
print("\nsaved 05_vader.png")

df.to_csv(FEAT_PATH, index=False)
print("saved to data/processed/reviews_features.csv")

# Notes:
# - tfidf with bigrams gives about 26.7k terms, most of them bigrams
# - bigrams help: "wanted love" and "not flattering" are strong "no" terms
# - VADER compound is much higher for "yes" (median 0.94 vs 0.62)
# - but VADER alone is weak for "no": f1 only 0.375, 3053 of 4100
#   not recommended reviews still look positive. people write nice words
#   ("love the color but...") and then return the item
# - accuracy 0.846 looks ok only because 82% are "yes",
#   so for models check f1 for "no" too
