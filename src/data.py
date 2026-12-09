import pandas as pd

RAW_PATH = "../data/raw/reviews.csv"


def load_data(path=RAW_PATH):
    df = pd.read_csv(path)
    # first column is just the old index
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])
    return df
