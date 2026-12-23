"""Train the Logistic Regression exactly as in the notebook and export it for the web app.

Usage:  python export_model.py --data dataset/network_traffic.csv
Output: model/nids_model.json, plots/lr_feature_weights.png
"""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nids_model import stratified_split, fit_scaler, train_logreg, sigmoid


def metrics(y, p):
    cm = [[int(((y == a) & (p == b)).sum()) for b in (0, 1)] for a in (0, 1)]
    out = {"accuracy": float((y == p).mean()), "confusion_matrix": cm, "per_class": {}}
    for c in (0, 1):
        tp = cm[c][c]; fp = cm[1 - c][c]; fn = cm[c][1 - c]
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        out["per_class"][str(c)] = {"precision": pr, "recall": rc, "f1": f1}
    out["macro_f1"] = float(np.mean([v["f1"] for v in out["per_class"].values()]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/network_traffic.csv")
    ap.add_argument("--out", default="model/nids_model.json")
    ap.add_argument("--dedupe", action="store_true", help="drop duplicate rows first")
    a = ap.parse_args()

    df = pd.read_csv(a.data)
    if a.dedupe:
        df = df.drop_duplicates().reset_index(drop=True)
    features = [c for c in df.columns if c != "label"]
    X, y = df[features].to_numpy(float), df["label"].to_numpy(int)

    tr, te = stratified_split(y.tolist(), 0.2, 42)
    means, stds = fit_scaler(X[tr])                 # fit on TRAIN only
    Xtr, Xte = (X[tr] - means) / stds, (X[te] - means) / stds
    w, b, hist = train_logreg(Xtr, y[tr], lr=0.1, max_iter=1000)

    pred = (sigmoid(Xte @ w + b) >= 0.5).astype(int)
    m = metrics(y[te], pred)
    print(f"Train {len(tr)} | Test {len(te)} | Test accuracy {m['accuracy']:.4f} | Macro-F1 {m['macro_f1']:.4f}")
    print("Confusion matrix [[TN, FP], [FN, TP]]:", m["confusion_matrix"])
    print("Final training cost:", round(hist[-1], 4))

    # real example rows (correctly classified, confident) for the app's demo buttons
    p_te = sigmoid(Xte @ w + b)
    ex = {}
    for c, name in ((0, "normal"), (1, "attack")):
        ok = [i for i in range(len(te)) if y[te][i] == c and pred[i] == c]
        best = max(ok, key=lambda i: abs(p_te[i] - 0.5))
        ex[name] = {f: float(X[te][best][j]) for j, f in enumerate(features)}

    spec = {
        "model": "Logistic Regression (from scratch, batch gradient descent)",
        "features": features,
        "scaler_means": means.tolist(), "scaler_stds": stds.tolist(),
        "weights": w.tolist(), "bias": float(b),
        "hyperparameters": {"learning_rate": 0.1, "iterations": 1000, "threshold": 0.5},
        "test_metrics": m,
        "feature_stats": {f: {"min": float(df[f].min()), "max": float(df[f].max()),
                              "median": float(df[f].median())} for f in features},
        "examples": ex,
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    print("Saved", a.out)

    # interpretability plot
    os.makedirs("plots", exist_ok=True)
    order = np.argsort(np.abs(w))
    plt.figure(figsize=(7, 5))
    plt.barh([features[i] for i in order], w[order],
             color=["tomato" if w[i] > 0 else "steelblue" for i in order], edgecolor="black")
    plt.axvline(0, color="black", lw=0.8)
    plt.title("Logistic Regression weights (standardised features)\nred = pushes toward ATTACK, blue = toward NORMAL")
    plt.tight_layout(); plt.savefig("plots/lr_feature_weights.png", dpi=150)
    print("Saved plots/lr_feature_weights.png")


if __name__ == "__main__":
    main()
