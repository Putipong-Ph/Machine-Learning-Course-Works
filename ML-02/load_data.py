# load_data.py
# Step 1: Load raw Spotify tracks from spotify-dataset/dataset.csv
# Sample 2,000 tracks and keep relevant audio features + track info
# Output: results/spotify_raw.csv

import os
import pandas as pd

DATA_DIR = "spotify-dataset"
OUT_DIR = "results"
FILE_NAME = "dataset.csv"

# ฟีเจอร์ตัวเลขที่จะใช้แบ่งกลุ่มอารมณ์เพลง
FEATURES = ["danceability", "energy", "loudness", "acousticness", "valence", "tempo"]
# ข้อมูลพื้นฐานของเพลง (เก็บไว้ดูชื่อเพลงและแนวเพลงตอนสรุปผล)
META_COLS = ["track_name", "artists", "track_genre"]


def load_all_data(sample_size=2000):
    file_path = os.path.join(DATA_DIR, FILE_NAME)
    df = pd.read_csv(file_path).dropna(subset=FEATURES + META_COLS)

    # สุ่มมา 2,000 เพลงเพื่อให้รันไวและไม่หนักเครื่อง
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    # คัดเอาเฉพาะคอลัมน์ที่จำเป็น
    df_clean = df[META_COLS + FEATURES].copy()
    print(f"Loaded {FILE_NAME} successfully : {len(df_clean)} tracks selected")
    return df_clean


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    df = load_all_data(sample_size=2000)
    print("Data shape:", df.shape)
    print("\nTop 5 Genres in Sample:")
    print(df["track_genre"].value_counts().head(5))

    out_path = os.path.join(OUT_DIR, "spotify_raw.csv")
    df.to_csv(out_path, index=False)
    print("\nSaved ->", out_path)