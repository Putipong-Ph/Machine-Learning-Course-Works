# preprocess.py
# Step 2: Prepare Spotify data for clustering
#   2.1 Remove duplicate tracks (same track_name & artists)
#   2.2 Clip extreme outliers (1st - 99th percentile) so K-Means centroids aren't pulled away
# Input : results/spotify_raw.csv
# Output: results/spotify_features.csv

import os
import pandas as pd

OUT_DIR = "results"
META_COLS = ["track_name", "artists", "track_genre"]
FEATURE_COLS = ["danceability", "energy", "loudness", "acousticness", "valence", "tempo"]


def clean_and_prepare(df):
    # 1. ลบเพลงที่ชื่อและศิลปินซ้ำกันออก (ป้องกันเพลงซ้ำจากหลายอัลบั้มมาดึงกลุ่ม)
    df_clean = df.drop_duplicates(subset=["track_name", "artists"]).reset_index(drop=True)

    # 2. ตัดค่าสุดโต่ง (Outliers) ที่เกินขอบ 1% - 99% เพื่อไม่ให้จุดศูนย์กลาง K-Means เพี้ยน
    for col in FEATURE_COLS:
        low = df_clean[col].quantile(0.01)
        high = df_clean[col].quantile(0.99)
        df_clean[col] = df_clean[col].clip(lower=low, upper=high)

    return df_clean


if __name__ == "__main__":
    raw_path = os.path.join(OUT_DIR, "spotify_raw.csv")
    raw = pd.read_csv(raw_path)
    print("Raw data shape:", raw.shape)

    features = clean_and_prepare(raw)

    # จัดเรียงคอลัมน์ให้ข้อมูลเพลงอยู่ด้านหน้า ตามด้วยฟีเจอร์ตัวเลข
    cols = META_COLS + FEATURE_COLS
    features = features[cols]

    out_path = os.path.join(OUT_DIR, "spotify_features.csv")
    features.to_csv(out_path, index=False)
    print("Cleaned feature table shape:", features.shape)
    print("Saved ->", out_path)