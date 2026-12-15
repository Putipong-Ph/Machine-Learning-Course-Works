# evaluation.py
# Step 4: Evaluate clustering result on Spotify Tracks
#   Internal metrics (no label needed):
#       - Silhouette score       (higher is better, -1 to 1)
#       - Davies-Bouldin index   (lower is better)
#       - Calinski-Harabasz      (higher is better)
#   External metrics (compare with true label: track_genre):
#       - Adjusted Rand Index (ARI)
#       - Normalized Mutual Information (NMI)
#       - Purity
# Input : results/spotify_features.csv (or spotify_raw.csv), results/cluster_result.csv
# Output: results/evaluation.csv
#         results/crosstab_k4.csv
#         results/crosstab_k2.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score,
                             normalized_mutual_info_score)

OUT_DIR = "results"


def purity_score(true_label, cluster):
    # สำหรับแต่ละกลุ่ม ให้หาแนวเพลงที่เยอะที่สุดในกลุ่มนั้น แล้วนับความถูกต้อง
    table = pd.crosstab(cluster, true_label)
    return table.max(axis=1).sum() / table.values.sum()


def evaluate(X, true_label, cluster, name):
    return {
        "model": name,
        "n_clusters": len(set(cluster)),
        "silhouette": silhouette_score(X, cluster),
        "davies_bouldin": davies_bouldin_score(X, cluster),
        "calinski_harabasz": calinski_harabasz_score(X, cluster),
        "ARI": adjusted_rand_score(true_label, cluster),
        "NMI": normalized_mutual_info_score(true_label, cluster),
        "purity": purity_score(true_label, cluster),
    }


if __name__ == "__main__":
    feat_path = os.path.join(OUT_DIR, "spotify_features.csv")
    if not os.path.exists(feat_path):
        feat_path = os.path.join(OUT_DIR, "spotify_raw.csv")

    features = pd.read_csv(feat_path)
    result = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    # ใช้ฟีเจอร์ตัวเลขชุดเดียวกับใน k_mean.py
    meta_cols = ["track_name", "artists", "track_genre"]
    feature_cols = [c for c in features.columns if c not in meta_cols]
    X = StandardScaler().fit_transform(features[feature_cols])

    # ใช้แนวเพลง (track_genre) เป็นตัวเทียบความสอดคล้อง
    true_genre = result["track_genre"]
    # แบ่งกลุ่มใหญ่ 2 สไตล์: เพลงโปร่ง/ชิลล์ vs เพลงทั่วไป/มีจังหวะ
    chill_genres = ["acoustic", "ambient", "chill", "classical", "piano", "sleep", "study", "jazz", "folk"]
    genre_2 = result["track_genre"].apply(lambda x: "chill_acoustic" if x in chill_genres else "energetic_other")

    scores = []
    scores.append(evaluate(X, true_genre, result["cluster_k4"], "KMeans k=4 vs track_genre"))
    scores.append(evaluate(X, genre_2, result["cluster_k2"], "KMeans k=2 vs chill/energetic"))
    scores = pd.DataFrame(scores).round(4)
    scores.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    print("=== Evaluation ===")
    print(scores.to_string(index=False))

    # สร้างตารางไขว้ (Crosstab) ดูว่าแนวเพลงไหนไปกองอยู่กลุ่มไหนบ้าง (โชว์ Top 10 แนวเพลงที่เยอะสุด)
    top_genres = result["track_genre"].value_counts().head(10).index
    sub_res = result[result["track_genre"].isin(top_genres)]

    ct4 = pd.crosstab(sub_res["track_genre"], sub_res["cluster_k4"])
    ct2 = pd.crosstab(genre_2, result["cluster_k2"])
    ct4.to_csv(os.path.join(OUT_DIR, "crosstab_k4.csv"))
    ct2.to_csv(os.path.join(OUT_DIR, "crosstab_k2.csv"))

    print("\n=== Top 10 Genres vs Cluster (k=4) ===")
    print(ct4)
    print("\n=== Chill vs Energetic vs Cluster (k=2) ===")
    print(ct2)
    print("\nSaved -> results/evaluation.csv, results/crosstab_k4.csv, results/crosstab_k2.csv")