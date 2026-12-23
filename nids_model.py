"""Core NIDS logic (pure NumPy): the same split, scaler and Logistic Regression
used in NIDS_Project.ipynb, plus load/predict helpers used by the web app."""
import json
import numpy as np


# ---------- identical to the notebook ----------
def lcg_permutation(indices, seed):
    a, c, m = 1664525, 1013904223, 2 ** 32
    state, idx = seed, list(indices)
    for i in range(len(idx) - 1, 0, -1):
        state = (a * state + c) % m
        j = state % (i + 1)
        idx[i], idx[j] = idx[j], idx[i]
    return idx


def stratified_split(y, test_size=0.2, seed=42):
    """Returns (train_idx, test_idx) exactly like train_test_split_manual."""
    train_idx, test_idx = [], []
    for c in sorted(set(y)):
        idx = lcg_permutation([i for i, lab in enumerate(y) if lab == c], seed)
        n_test = int(len(idx) * test_size)
        test_idx += idx[:n_test]
        train_idx += idx[n_test:]
    return train_idx, test_idx


def fit_scaler(X):
    means = X.mean(axis=0)
    stds = X.std(axis=0)            # population std, as in the notebook
    stds[stds == 0] = 1.0
    return means, stds


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    e = np.exp(z[~pos])
    out[~pos] = e / (1.0 + e)
    return out


def train_logreg(X, y, lr=0.1, max_iter=1000):
    """Batch gradient descent on binary cross-entropy, zero-initialised."""
    n, d = X.shape
    w, b, history = np.zeros(d), 0.0, []
    for _ in range(max_iter):
        p = sigmoid(X @ w + b)
        history.append(float(-np.mean(y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))))
        err = p - y
        w -= lr * (X.T @ err) / n
        b -= lr * err.sum() / n
    return w, b, history


# ---------- inference ----------
class NIDSModel:
    def __init__(self, spec):
        self.spec = spec
        self.features = spec["features"]
        self.means = np.array(spec["scaler_means"])
        self.stds = np.array(spec["scaler_stds"])
        self.w = np.array(spec["weights"])
        self.b = float(spec["bias"])

    @classmethod
    def load(cls, path="model/nids_model.json"):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def _matrix(self, data):
        if isinstance(data, dict):
            data = [[data[f] for f in self.features]]
        elif hasattr(data, "columns"):                       # DataFrame
            data = data[self.features].to_numpy(dtype=float)
        return np.atleast_2d(np.asarray(data, dtype=float))

    def predict_proba(self, data):
        X = (self._matrix(data) - self.means) / self.stds
        return sigmoid(X @ self.w + self.b)

    def predict(self, data, threshold=0.5):
        return (self.predict_proba(data) >= threshold).astype(int)

    def contributions(self, row):
        """Per-feature contribution to the log-odds (weight x standardised value)."""
        x = (self._matrix(row)[0] - self.means) / self.stds
        return dict(zip(self.features, (self.w * x).tolist()))
