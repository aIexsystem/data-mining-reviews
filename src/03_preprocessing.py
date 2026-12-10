# 03 - text preprocessing
# run: python src/03_preprocessing.py (after 02)

import re
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from data import CLEAN_PATH, PREP_PATH

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# keep negations, "not good" and "good" are different things
keep = {"no", "not", "nor", "very", "too", "but"}
stop = set(stopwords.words("english")) - keep
lemmatizer = WordNetLemmatizer()


def preprocess(text):
    text = text.lower().replace("’", "'")
    # didn't -> did not
    text = text.replace("can't", "can not").replace("won't", "will not")
    text = text.replace("n't", " not")
    # it's -> it, i've -> i
    text = re.sub(r"'\w+", "", text)
    # only letters, numbers are mostly sizes and height
    text = re.sub(r"[^a-z]+", " ", text)
    words = [w for w in text.split() if w not in stop and len(w) > 1]
    words = [lemmatizer.lemmatize(w) for w in words]
    return " ".join(words)


df = pd.read_csv(CLEAN_PATH)
df["clean_text"] = df["text"].apply(preprocess)

# check if some reviews became empty
empty = df["clean_text"] == ""
print("empty after preprocessing:", empty.sum())
df = df[~empty]

print("\nexamples:")
for i in range(3):
    print("before:", df["text"].iloc[i][:150])
    print("after: ", df["clean_text"].iloc[i][:150])
    print()

before = df["text"].str.split().str.len().mean()
after = df["clean_text"].str.split().str.len().mean()
print("avg words before:", round(before, 1))
print("avg words after:", round(after, 1))

print("\ntop 15 words:")
print(df["clean_text"].str.split().explode().value_counts().head(15))

# keep "text" too, VADER needs the original one
df.to_csv(PREP_PATH, index=False)
print("\nrows saved:", len(df))
print("saved to data/processed/reviews_prep.csv")
