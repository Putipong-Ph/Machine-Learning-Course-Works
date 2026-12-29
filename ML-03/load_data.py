## =============================================================
## load_data.py
## Step 1 : Load the raw data from the .txt file in data_ folder
## Dataset : Individual Household Electric Power Consumption (UCI)
## Can run alone : python load_data.py
## =============================================================

import os
import pandas as pd

## ----- folder settings -----

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "spotify-dataset")
CSV_DIR = os.path.join(BASE_DIR, "result_csv")
DATA_FILE = os.path.join(DATA_DIR, "dataset.csv")

## ===============================================================
## ----- สร้างลิสต์ และ สุ่มตัวอย่าง -----

NUMERIC_COLS = [
    "popularity", "danceability", "energy", "loudness",
    "acousticness", "valence", "tempo"
]
SAMPLE_SIZE = 5000
RANDOM_STATE = 42

## ===============================================================

def load_data(file_path=DATA_FILE, sample_size=SAMPLE_SIZE):
    print("Loading data from :", file_path)
    df = pd.read_csv(file_path)

    ## Keep only columns we need (if track metadata exists)
    keep_cols = [c for c in ["track_name", "artists", "track_genre"] if c in df.columns] + NUMERIC_COLS
    df = df[keep_cols].copy()

    ## Sample to keep GridSearchCV fast and manageable
    if sample_size and len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=RANDOM_STATE).reset_index(drop=True)

    print("Data shape :", df.shape)
    return df

## ----- ตรวจเช็คข้อมูล -----

def data_summary(df):
    num_df = df.select_dtypes(include="number")
    summary = pd.DataFrame()
    summary["dtype"] = num_df.dtypes.astype(str)
    summary["count"] = num_df.count()
    summary["missing"] = num_df.isna().sum()
    summary["missing_%"] = (num_df.isna().mean() * 100).round(3)
    summary["mean"] = num_df.mean().round(4)
    summary["std"] = num_df.std().round(4)
    summary["min"] = num_df.min()
    summary["max"] = num_df.max()
    return summary


def main():
    os.makedirs(CSV_DIR, exist_ok=True)

    df = load_data()

    print("\n--- First 5 rows ---")
    print(df.head())

    summary = data_summary(df)
    print("\n--- Data summary ---")
    print(summary)

## ----- ผลลัพธ์ -----

    summary.to_csv(os.path.join(CSV_DIR, "01_data_summary.csv"))
    df.head(20).to_csv(os.path.join(CSV_DIR, "01_data_head.csv"), index=False)
    print("\nSaved summary to result_csv/01_data_summary.csv")


if __name__ == "__main__":
    main()
