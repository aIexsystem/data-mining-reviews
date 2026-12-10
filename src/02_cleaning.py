# 02 - cleaning
# run: python src/02_cleaning.py

import html

from data import load_data, CLEAN_PATH

df = load_data()
print("start:", len(df))

# no text = nothing to learn from
df = df.dropna(subset=["Review Text"])
print("after empty texts:", len(df))

# same review posted under several products, keep the first one
df = df.drop_duplicates(subset=["Review Text"])
print("after duplicates:", len(df))

df = df.dropna(subset=["Division Name", "Department Name", "Class Name"])
print("after missing department:", len(df))

# typo in the dataset
df["Division Name"] = df["Division Name"].replace("Initmates", "Intimates")

# join title and review, title can be empty
df["Title"] = df["Title"].fillna("")
df["text"] = df["Title"] + " " + df["Review Text"]

# fix things like &amp;, some texts are encoded several times so repeat it
for i in range(5):
    df["text"] = df["text"].apply(html.unescape)

# remove line breaks and extra spaces
df["text"] = df["text"].str.replace(r"\s+", " ", regex=True).str.strip()

print("\nmissing left:", df.isna().sum().sum())
print("recommended share:", round(df["Recommended IND"].mean(), 3))

df.to_csv(CLEAN_PATH, index=False)
print("saved to data/processed/reviews_clean.csv")
