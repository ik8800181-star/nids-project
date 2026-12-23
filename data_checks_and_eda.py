"""Data-quality checks + extra EDA (correlation heatmap, boxplots).

Usage:  python data_checks_and_eda.py --data dataset/network_traffic.csv
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/network_traffic.csv")
    a = ap.parse_args()
    os.makedirs("plots", exist_ok=True)
    df = pd.read_csv(a.data)

    print("Shape:", df.shape)
    print("\nData types:\n", df.dtypes.to_string())
    print("\nMissing values per column:\n", df.isna().sum().to_string())
    print("Total missing:", int(df.isna().sum().sum()))
    zero_cols = [c for c in df.columns if c != "label" and (df[c] == 0).all()]
    print("Constant-zero columns:", zero_cols or "none")
    cat = df.select_dtypes(exclude="number").columns.tolist()
    print("Categorical (non-numeric) columns needing encoding:", cat or "none")
    dups = int(df.duplicated().sum())
    print(f"\nExact duplicate rows: {dups} ({dups / len(df):.2%})")
    if dups:
        clean = df.drop_duplicates().reset_index(drop=True)
        out = a.data.replace(".csv", "_dedup.csv")
        clean.to_csv(out, index=False)
        print(f"Saved de-duplicated copy ({len(clean)} rows) to {out}")
        print("Class balance after removing duplicates:\n", clean['label'].value_counts().to_string())
        print("Re-run export_model.py with --dedupe to retrain without duplicates.")

    features = [c for c in df.columns if c != "label"]

    # 1) correlation heatmap
    corr = df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.iloc[i, j]:.1f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, fraction=0.046); ax.set_title("Correlation heatmap")
    plt.tight_layout(); plt.savefig("plots/eda_correlation_heatmap.png", dpi=150); plt.close()

    # 2) correlation of each feature with the label
    c = corr["label"].drop("label").sort_values()
    plt.figure(figsize=(7, 5))
    plt.barh(c.index, c.values, color=["tomato" if v > 0 else "steelblue" for v in c.values], edgecolor="black")
    plt.title("Correlation of each feature with label (1 = attack)")
    plt.tight_layout(); plt.savefig("plots/eda_label_correlation.png", dpi=150); plt.close()
    print("\nTop correlations with label:\n", c.reindex(c.abs().sort_values(ascending=False).index).head(6).round(3).to_string())

    # 3) boxplots by class (log1p for heavily skewed columns)
    fig, axes = plt.subplots(4, 4, figsize=(16, 13)); axes = axes.flatten()
    for ax, f in zip(axes, features):
        skew = df[f].skew()
        vals = [df.loc[df.label == k, f].values for k in (0, 1)]
        title = f
        if skew > 5 and df[f].min() >= 0:
            vals = [np.log1p(v) for v in vals]; title += " (log1p)"
        bp = ax.boxplot(vals, patch_artist=True)
        ax.set_xticks([1, 2]); ax.set_xticklabels(["Normal", "Attack"])
        for patch, col in zip(bp["boxes"], ["steelblue", "tomato"]):
            patch.set_facecolor(col)
        ax.set_title(title, fontsize=10)
    for ax in axes[len(features):]:
        ax.axis("off")
    plt.suptitle("Feature distributions by class", fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig("plots/eda_boxplots.png", dpi=130); plt.close()
    print("Saved plots/eda_correlation_heatmap.png, eda_label_correlation.png, eda_boxplots.png")


if __name__ == "__main__":
    main()
