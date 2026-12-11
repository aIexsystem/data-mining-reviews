import os
import pandas as pd

# paths from project root, so scripts work from any folder
ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW_PATH = os.path.join(ROOT, "data", "raw", "reviews.csv")
CLEAN_PATH = os.path.join(ROOT, "data", "processed", "reviews_clean.csv")
PREP_PATH = os.path.join(ROOT, "data", "processed", "reviews_prep.csv")
FEAT_PATH = os.path.join(ROOT, "data", "processed", "reviews_features.csv")
FIG_DIR = os.path.join(ROOT, "reports", "figures")


def load_data(path=RAW_PATH):
    df = pd.read_csv(path)
    # first column is just the old index
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df
