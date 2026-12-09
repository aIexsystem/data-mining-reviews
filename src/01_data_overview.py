# 01 - first look at the data
# run: python src/01_data_overview.py

import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import load_data, FIG_DIR

pd.set_option("display.width", 120)

df = load_data()
print("shape:", df.shape)

print("\ntypes:")
print(df.dtypes)
print("\nfirst rows:")
print(df.head())

print("\nmissing values:")
missing = df.isna().sum()
print(missing[missing > 0])

print("\nfull duplicates:", df.duplicated().sum())
# same text can be repeated
print("duplicated texts:", df["Review Text"].dropna().duplicated().sum())

print("\nrecommended share:")
print(df["Recommended IND"].value_counts(normalize=True).round(3))

# rating vs recommend, are they the same thing?
print("\nrating vs recommend:")
print(pd.crosstab(df["Rating"], df["Recommended IND"]))

print("\ndepartments:")
print(df["Department Name"].value_counts())

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
df["Rating"].value_counts().sort_index().plot(kind="bar", ax=ax[0], title="Rating")
df["Recommended IND"].value_counts().sort_index().plot(kind="bar", ax=ax[1], title="Recommended")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "01_target.png"))
print("\nplot saved to reports/figures/01_target.png")

# Notes:
# - 23486 reviews, 10 columns after dropping the old index
# - 845 reviews have no text, useless for text models, drop them later
# - Title is missing a lot (3810), maybe just join it with the text
# - 21 full duplicate rows and 7 repeated texts, remove them
# - 14 rows without department/class, small, can drop
# - target is imbalanced: about 82% recommend, 18% not,
#   so stratified CV and not only accuracy
# - rating and recommend are close but not the same,
#   3 star reviews are split (1189 recommend, 1682 not)
# - most reviews are Tops and Dresses
# Next: cleaning and text preprocessing.
