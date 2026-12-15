# plot_result.py
# Step 5: Read every .csv result and plot the figures for Spotify Clustering
# Input : results/*.csv
# Output: figures/*.png

import os
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results"
FIG_DIR = "figures"

COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def plot_feature_boxplot():
    # วาด Boxplot ดูการกระจายตัวของค่าพลังเพลงทั้ง 6 ฟีเจอร์ แยกตาม Top 5 แนวเพลง
    feat_path = os.path.join(OUT_DIR, "spotify_features.csv")
    if not os.path.exists(feat_path):
        feat_path = os.path.join(OUT_DIR, "spotify_raw.csv")
    feat = pd.read_csv(feat_path)

    show = ["danceability", "energy", "loudness", "acousticness", "valence", "tempo"]
    top_genres = feat["track_genre"].value_counts().head(5).index.tolist()

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for i, col in enumerate(show):
        data = [feat[feat["track_genre"] == g][col] for g in top_genres]
        axes[i].boxplot(data, tick_labels=top_genres)
        axes[i].set_title(col)
        axes[i].tick_params(axis="x", rotation=20)
    plt.suptitle("Audio Feature Distribution across Top 5 Genres")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    elbow = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (SSE)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (SSE)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method (SSE) and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    # กราฟ k = 4 (แบ่ง 4 อารมณ์เพลง)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # ซ้าย: แสดงตาม Top 5 แนวเพลงจริง
    top_genres = res["track_genre"].value_counts().head(5).index.tolist()
    other = res[~res["track_genre"].isin(top_genres)]
    axes[0].scatter(other["pc1"], other["pc2"], s=10, color="lightgray", alpha=0.5, label="Other genres")
    for i, g in enumerate(top_genres):
        sub = res[res["track_genre"] == g]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=18, color=COLORS[i], label=g)
    axes[0].set_title("True Genre (Top 5 Genres)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=8)

    # ขวา: ผลลัพธ์การจัดกลุ่มจาก K-Means (k=4)
    for c in sorted(res["cluster_k4"].unique()):
        sub = res[res["cluster_k4"] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=15, color=COLORS[c], label="Cluster " + str(c))
    axes[1].set_title("K-Means Result (k=4)")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_cluster_pca_k4.png"), dpi=150)
    plt.close()

    # กราฟ k = 2 (เพลงชิลล์ vs เพลงเดือด)
    fig, ax = plt.subplots(figsize=(8, 6))
    for c in sorted(res["cluster_k2"].unique()):
        sub = res[res["cluster_k2"] == c]
        ax.scatter(sub["pc1"], sub["pc2"], s=15, color=COLORS[c], label="Cluster " + str(c))
    chill_genres = ["acoustic", "ambient", "chill", "classical", "piano", "sleep", "study", "jazz", "folk"]
    chill = res[res["track_genre"].isin(chill_genres)]
    ax.scatter(chill["pc1"], chill["pc2"], s=35, facecolors="none",
               edgecolors="black", linewidths=0.6, label="True Chill/Acoustic genres")
    ax.set_title("K-Means Result (k=2)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca_k2.png"), dpi=150)
    plt.close()


def plot_crosstab(file_name, title, out_name):
    ct = pd.read_csv(os.path.join(OUT_DIR, file_name), index_col=0)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(ct.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels(ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, str(v), ha="center", va="center", color=color)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("True label / Genre")
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    ev = pd.read_csv(os.path.join(OUT_DIR, "evaluation.csv"))
    metrics = ["silhouette", "ARI", "NMI", "purity"]

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = range(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].values.astype(float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, str(round(v, 2)), ha="center", fontsize=8)
    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Clustering evaluation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "7_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning_scaler_k():
    best = pd.read_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"))
    metrics = ["silhouette", "ARI_genre", "purity_chill"]
    titles = ["Silhouette (no label)", "ARI vs Track Genre", "Purity Chill vs Energetic"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, m in enumerate(metrics):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler]
            axes[i].plot(sub["k"], sub[m], "o-", color=COLORS[j], label=scaler)
        axes[i].set_title(titles[i])
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()
    plt.suptitle("Tuning: effect of scaler and k (best setting of each)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_tuning_scaler_k.png"), dpi=150)
    plt.close()


def plot_tuning_params():
    t = pd.read_csv(os.path.join(OUT_DIR, "tuning_result.csv"))
    t = t[(t["scaler"] == "standard") & (t["k"] == 4)]
    params = ["init", "n_init", "max_iter", "algorithm"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_ylim(mean_score["inertia"].min() * 0.97, mean_score["inertia"].max() * 1.01)
        axes[0, i].set_title(p + " -> inertia (lower better)")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_ylim(mean_score["silhouette"].min() * 0.97, mean_score["silhouette"].max() * 1.01)
        axes[1, i].set_title(p + " -> silhouette (higher better)")
    plt.suptitle("Tuning: average effect of each parameter (standard scaler, k=4)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "9_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    st = pd.read_csv(os.path.join(OUT_DIR, "tuning_stability.csv"))
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            groups.append(sub)
            names.append(init + "\nn_init=" + str(n_init))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds (lower better)")
    axes[1].boxplot([g["ARI_genre"] for g in groups], tick_labels=names)
    axes[1].set_title("ARI vs Track Genre over 10 random seeds")
    plt.suptitle("Tuning: stability of init and n_init (standard scaler, k=4)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "10_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)

    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("crosstab_k4.csv", "Top 10 Genres vs Cluster (k=4)", "5_crosstab_k4.png")
    plot_crosstab("crosstab_k2.csv", "Chill vs Energetic vs Cluster (k=2)", "6_crosstab_k2.png")
    plot_evaluation()

    # figures from tune_kmean.py (only if it was run)
    if os.path.exists(os.path.join(OUT_DIR, "tuning_result.csv")):
        plot_tuning_scaler_k()
        plot_tuning_params()
        plot_tuning_stability()
        if os.path.exists(os.path.join(OUT_DIR, "crosstab_tuned.csv")):
            plot_crosstab("crosstab_tuned.csv", "Top 10 Genres vs Cluster (tuned k=4)", "11_crosstab_tuned.png")

    print("Saved all figures in folder:", FIG_DIR)