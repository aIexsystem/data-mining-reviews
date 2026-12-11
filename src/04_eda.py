# 04 - EDA
# run: python src/04_eda.py (after 03)

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from data import PREP_PATH, FIG_DIR

sns.set_style("whitegrid")
df = pd.read_csv(PREP_PATH)
df["rec"] = df["Recommended IND"].map({1: "yes", 0: "no"})


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name))
    plt.close()
    print("saved", name)


# 1. recommend share by department
dep = df.groupby("Department Name")["Recommended IND"].agg(["mean", "count"])
print(dep.sort_values("mean").round(3))
dep["mean"].sort_values().plot(kind="barh", title="Share of recommended by department")
plt.xlabel("share")
save("04_department.png")

# 2. age
print("\nage by recommend:")
print(df.groupby("rec")["Age"].describe().round(1))
sns.histplot(data=df, x="Age", hue="rec", bins=30, stat="density", common_norm=False)
plt.title("Age")
save("04_age.png")

# 3. review length
df["n_words"] = df["text"].str.split().str.len()
print("\nwords by recommend:")
print(df.groupby("rec")["n_words"].describe().round(1))
sns.boxplot(data=df, x="rec", y="n_words")
plt.title("Number of words in review")
save("04_length.png")

# 4. positive feedback count, very skewed so just compare medians
print("\nfeedback count median:")
print(df.groupby("rec")["Positive Feedback Count"].median())

# 5. most common words for yes and no
fig, ax = plt.subplots(1, 2, figsize=(10, 5))
for i, label in enumerate(["yes", "no"]):
    words = df.loc[df["rec"] == label, "clean_text"].str.split().explode()
    top = words.value_counts().head(20)
    print(f"\ntop words, recommend = {label}:")
    print(list(top.index))
    top.sort_values().plot(kind="barh", ax=ax[i], title=f"Top words, recommend = {label}")
save("04_top_words.png")

# 6. words that are much more common in "no" reviews
yes = df.loc[df["rec"] == "yes", "clean_text"].str.split().explode().value_counts(normalize=True)
no = df.loc[df["rec"] == "no", "clean_text"].str.split().explode().value_counts(normalize=True)
both = pd.concat([yes, no], axis=1, keys=["yes", "no"]).fillna(0)
both = both[(both["yes"] + both["no"]) > 0.001]  # skip rare words
both["ratio"] = (both["no"] + 1e-5) / (both["yes"] + 1e-5)
print("\nwords more typical for 'no':")
print(both.sort_values("ratio", ascending=False).head(15).round(4))
print("\nwords more typical for 'yes':")
print(both.sort_values("ratio").head(15).round(4))

# Notes:
# - Trend has the lowest recommend share (75%) but only 118 reviews.
#   Dresses and Tops are about 81%, Bottoms 85%
# - age and review length are almost the same for yes and no,
#   so they will not help much, text is the main thing
# - "not" and "but" are top words in both groups, so single words
#   are not enough, maybe try bigrams later
# - "no" reviews: poor, cheap, unflattering, disappointed, returned.
#   "excited" is also there, people were excited and then disappointed
# - "yes" reviews: compliment, versatile, comfortable, perfect, happy
