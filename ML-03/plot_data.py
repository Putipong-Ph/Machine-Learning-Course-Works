## =============================================================
## plot_data.py
## Step 2 : Plot graphs to understand the Spotify data (EDA)
## Can run alone : python plot_data.py
## =============================================================

import os
import matplotlib
matplotlib.use("Agg")   ## save image only, do not open a window
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import load_data, BASE_DIR, NUMERIC_COLS
from preprocess import clean_data, make_label, FEATURES, TARGET, CLASS_NAMES

PLOT_DIR = os.path.join(BASE_DIR, "result_plot")


def save_fig(name):
    path = os.path.join(PLOT_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print("Saved :", path)


def plot_histogram(df):
    df[NUMERIC_COLS].hist(bins=40, figsize=(14, 9), color="steelblue", edgecolor="black")
    plt.suptitle("Histogram of Spotify Audio Features")
    save_fig("02_histogram.png")


def plot_correlation(df):
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[NUMERIC_COLS].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation heatmap (Spotify Features)")
    save_fig("02_correlation.png")


def plot_class_distribution(df):
    count = df[TARGET].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    plt.bar(CLASS_NAMES, count.values, color=["green", "gold", "red"])
    plt.title("Class distribution (Popularity Level)")
    plt.ylabel("Count")
    save_fig("02_class_distribution.png")


def plot_boxplot_by_class(df):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, col in zip(axes.flatten(), FEATURES):
        sns.boxplot(x=TARGET, y=col, data=df, ax=ax)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(CLASS_NAMES)
        ax.set_title(col)
    plt.suptitle("Audio Features by Popularity Class")
    save_fig("02_boxplot_by_class.png")


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)

    df = load_data()
    plot_histogram(df)
    plot_correlation(df)

    cleaned = clean_data(df)
    cleaned, _ = make_label(cleaned)
    plot_class_distribution(cleaned)
    plot_boxplot_by_class(cleaned)


if __name__ == "__main__":
    main()