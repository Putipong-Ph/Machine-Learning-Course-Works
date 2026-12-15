# tune_kmean.py
# Step 6: Fine-tune K-Means by changing its parameters on Spotify Tracks
#
# Experiment 1 - Grid search
#   n_clusters : 2, 3, 4, 5, 6
#   init       : k-means++, random
#   n_init     : 1, 10, 20
#   max_iter   : 10, 100, 300
#   algorithm  : lloyd, elkan
#   scaler     : standard, minmax, robust
#
# Experiment 2 - Stability test
#   run the same setting with 10 different random seeds
#
# Input : results/spotify_features.csv (or spotify_raw.csv)
# Output: results/tuning_result.csv
#         results/tuning_best_per_k.csv
#         results/tuning_top10_ari.csv
#         results/tuning_stability.csv
#         results/cluster_result_tuned.csv
#         results/crosstab_tuned.csv

import os
import time
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from evaluation import purity_score

OUT_DIR = "results"
RANDOM_STATE = 42

K_LIST = [2, 3, 4, 5, 6]
INIT_LIST = ["k-means++", "random"]
N_INIT_LIST = [1, 10, 20]
MAX_ITER_LIST = [10, 100, 300]
ALGORITHM_LIST = ["lloyd", "elkan"]
SCALER_LIST = ["standard", "minmax", "robust"]


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    return RobustScaler()


def run_one(X, label_genre, label_chill, k, init, n_init, max_iter, algorithm, seed):
    start = time.time()
    model = KMeans(n_clusters=k, init=init, n_init=n_init, max_iter=max_iter,
                   algorithm=algorithm, random_state=seed)
    cluster = model.fit_predict(X)
    used_time = time.time() - start

    return {
        "inertia": model.inertia_,
        "n_iter": model.n_iter_,
        "time_sec": used_time,
        "silhouette": silhouette_score(X, cluster),
        "ARI_genre": adjusted_rand_score(label_genre, cluster),
        "NMI_genre": normalized_mutual_info_score(label_genre, cluster),
        "purity_genre": purity_score(label_genre, cluster),
        "ARI_chill": adjusted_rand_score(label_chill, cluster),
        "purity_chill": purity_score(label_chill, cluster),
    }, cluster


if __name__ == "__main__":
    feat_path = os.path.join(OUT_DIR, "spotify_features.csv")
    if not os.path.exists(feat_path):
        feat_path = os.path.join(OUT_DIR, "spotify_raw.csv")

    df = pd.read_csv(feat_path)
    meta_cols = ["track_name", "artists", "track_genre"]
    feature_cols = [c for c in df.columns if c not in meta_cols]

    label_genre = df["track_genre"]
    chill_genres = ["acoustic", "ambient", "chill", "classical", "piano", "sleep", "study", "jazz", "folk"]
    label_chill = df["track_genre"].apply(lambda x: "chill_acoustic" if x in chill_genres else "energetic_other")

    # scale data once for each scaler
    X_scaled = {}
    for s in SCALER_LIST:
        X_scaled[s] = get_scaler(s).fit_transform(df[feature_cols])

    # ---------- Experiment 1: grid search ----------
    print("=== Experiment 1: Grid search ===")
    rows = []
    total = len(SCALER_LIST) * len(K_LIST) * len(INIT_LIST) * len(N_INIT_LIST) * len(MAX_ITER_LIST) * len(ALGORITHM_LIST)
    count = 0
    for scaler in SCALER_LIST:
        for k in K_LIST:
            for init in INIT_LIST:
                for n_init in N_INIT_LIST:
                    for max_iter in MAX_ITER_LIST:
                        for algorithm in ALGORITHM_LIST:
                            score, _ = run_one(X_scaled[scaler], label_genre, label_chill,
                                               k, init, n_init, max_iter, algorithm, RANDOM_STATE)
                            row = {"scaler": scaler, "k": k, "init": init, "n_init": n_init,
                                   "max_iter": max_iter, "algorithm": algorithm}
                            row.update(score)
                            rows.append(row)
                            count += 1
        print("scaler", scaler, "done (", count, "/", total, ")")

    tuning = pd.DataFrame(rows).round(4)
    tuning.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    sorted_tuning = tuning.sort_values(["silhouette", "n_init", "max_iter"], ascending=False)
    best_per_k = sorted_tuning.drop_duplicates(["scaler", "k"])
    best_per_k = best_per_k.sort_values(["scaler", "k"]).reset_index(drop=True)
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    print("\nBest setting for each scaler and k (by silhouette):")
    show_cols = ["scaler", "k", "init", "n_init", "max_iter", "algorithm",
                 "silhouette", "ARI_genre", "purity_genre", "ARI_chill", "purity_chill"]
    print(best_per_k[show_cols].to_string(index=False))

    # Top 10 settings by ARI (k=4)
    top_ari = tuning[tuning["k"] == 4].sort_values("ARI_genre", ascending=False).head(10)
    top_ari.to_csv(os.path.join(OUT_DIR, "tuning_top10_ari.csv"), index=False)
    print("\nTop 5 settings by ARI (k=4, reference only):")
    print(top_ari[show_cols].head(5).to_string(index=False))

    # ---------- Experiment 2: stability with 10 seeds ----------
    print("\n=== Experiment 2: Stability (10 seeds, standard scaler, k=4) ===")
    rows = []
    for init in INIT_LIST:
        for n_init in N_INIT_LIST:
            for seed in range(10):
                score, _ = run_one(X_scaled["standard"], label_genre, label_chill,
                                   4, init, n_init, 300, "lloyd", seed)
                row = {"init": init, "n_init": n_init, "seed": seed}
                row.update(score)
                rows.append(row)
    stability = pd.DataFrame(rows).round(4)
    stability.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    summary = stability.groupby(["init", "n_init"]).agg(
        inertia_mean=("inertia", "mean"), inertia_std=("inertia", "std"),
        silhouette_mean=("silhouette", "mean"), silhouette_std=("silhouette", "std"),
        ARI_mean=("ARI_genre", "mean"), ARI_std=("ARI_genre", "std"),
    ).round(4)
    print(summary)

    # ---------- Train the tuned model (k=4) ----------
    tuned = best_per_k[(best_per_k["scaler"] == "standard") & (best_per_k["k"] == 4)].iloc[0]
    print("\nTuned model (standard, k=4): init =", tuned["init"], ", n_init =", tuned["n_init"],
          ", max_iter =", tuned["max_iter"], ", algorithm =", tuned["algorithm"])

    _, cluster = run_one(X_scaled["standard"], label_genre, label_chill, 4, tuned["init"],
                         int(tuned["n_init"]), int(tuned["max_iter"]), tuned["algorithm"], RANDOM_STATE)

    base = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    result = base[["track_name", "artists", "track_genre", "pc1", "pc2"]].copy()
    result["cluster_tuned"] = cluster
    result.to_csv(os.path.join(OUT_DIR, "cluster_result_tuned.csv"), index=False)

    # เซฟ Crosstab เฉพาะ Top 10 แนวเพลงที่เยอะที่สุด
    top_genres = result["track_genre"].value_counts().head(10).index
    sub_res = result[result["track_genre"].isin(top_genres)]
    ct = pd.crosstab(sub_res["track_genre"], sub_res["cluster_tuned"])
    ct.to_csv(os.path.join(OUT_DIR, "crosstab_tuned.csv"))
    print(ct)

    print("\nSaved -> results/tuning_result.csv, tuning_best_per_k.csv, tuning_top10_ari.csv, tuning_stability.csv,")
    print("         cluster_result_tuned.csv, crosstab_tuned.csv")