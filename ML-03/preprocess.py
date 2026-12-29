## =============================================================
## preprocess.py
## Step 3 : Clean data, make class label (Low / Medium / High),
##          and split into train / test set
## Can run alone : python preprocess.py
## =============================================================

import os
import pandas as pd
from sklearn.model_selection import train_test_split

from load_data import load_data, CSV_DIR

## ----- settings -----
TEST_SIZE = 0.2
RANDOM_STATE = 42
CLASS_NAMES = ["Low", "Medium", "High"]

## input features for the model
FEATURES = ["danceability", "energy", "loudness", "acousticness", "valence", "tempo"]
TARGET = "Popularity_Level"

TRAIN_FILE = os.path.join(CSV_DIR, "train_data.csv")
TEST_FILE = os.path.join(CSV_DIR, "test_data.csv")


def clean_data(df):
    ## 1) drop rows that have missing values
    before = len(df)
    df = df.dropna(subset=FEATURES + ["popularity"]).copy()
    print("Drop missing rows :", before - len(df))

    ## 2) drop duplicate songs (same track_name & artists) if columns exist
    if "track_name" in df.columns and "artists" in df.columns:
        before_dup = len(df)
        df = df.drop_duplicates(subset=["track_name", "artists"]).reset_index(drop=True)
        print("Drop duplicate songs :", before_dup - len(df))

    print("Cleaned data shape :", df.shape)
    return df


def make_label(df):
    ## split popularity (0-100) into 3 groups:
    ## 0 = Low (0-25), 1 = Medium (26-50), 2 = High (51-100)
    df = df.copy()
    bins = [-1, 25, 50, 100]
    df[TARGET] = pd.cut(df["popularity"], bins=bins, labels=[0, 1, 2]).astype(int)

    print("Class thresholds (popularity) :", bins)
    bin_table = pd.DataFrame({
        "class": CLASS_NAMES,
        "min_popularity": [0, 26, 51],
        "max_popularity": [25, 50, 100],
    })
    return df, bin_table


def preprocess(df):
    df = clean_data(df)
    df, bin_table = make_label(df)

    X = df[FEATURES]
    y = df[TARGET]

    ## stratify = keep the same class ratio in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)

    return df, X_train, X_test, y_train, y_test, bin_table


def load_train_test():
    if not (os.path.exists(TRAIN_FILE) and os.path.exists(TEST_FILE)):
        print("Train/Test file not found -> run preprocess first")
        main()
    train = pd.read_csv(TRAIN_FILE, index_col=0)
    test = pd.read_csv(TEST_FILE, index_col=0)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]
    return X_train, X_test, y_train, y_test


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()
    df, X_train, X_test, y_train, y_test, bin_table = preprocess(df)

    df.to_csv(os.path.join(CSV_DIR, "03_clean_data.csv"), index=False)
    bin_table.to_csv(os.path.join(CSV_DIR, "03_class_thresholds.csv"), index=False)
    pd.concat([X_train, y_train], axis=1).to_csv(TRAIN_FILE)
    pd.concat([X_test, y_test], axis=1).to_csv(TEST_FILE)

    count = pd.DataFrame({
        "train": y_train.value_counts().sort_index(),
        "test": y_test.value_counts().sort_index(),
    })
    count.index = CLASS_NAMES
    count.to_csv(os.path.join(CSV_DIR, "03_class_count.csv"))

    print("\nTrain size :", X_train.shape)
    print("Test size  :", X_test.shape)
    print("\n--- Class count ---")
    print(count)
    print("\nSaved train_data.csv and test_data.csv in result_csv/")


if __name__ == "__main__":
    main()