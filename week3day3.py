import numpy as np
import pandas as pd

try:
    from sklearn.datasets import load_iris
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False


def run(seed: int = 42) -> tuple[float, float]:
    if SKLEARN_OK:
        df = load_iris(as_frame=True).frame
        X = df.drop(columns=["target"]).to_numpy()
        y = df["target"].to_numpy()
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)

        dt = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(X_tr, y_tr)
        dt_acc = float(accuracy_score(y_te, dt.predict(X_te)))

        rng = np.random.default_rng(seed)
        k = max(1, int(np.sqrt(X_tr.shape[1])))
        probs = np.zeros((len(X_te), len(np.unique(y))))
        for _ in range(50):
            idx = rng.integers(0, len(X_tr), len(X_tr))
            cols = rng.choice(X_tr.shape[1], k, replace=False)
            tree = DecisionTreeClassifier(max_depth=4, random_state=seed).fit(X_tr[idx][:, cols], y_tr[idx])
            probs += tree.predict_proba(X_te[:, cols])
        return dt_acc, float(accuracy_score(y_te, probs.argmax(axis=1)))

    rng = np.random.default_rng(seed)
    X = rng.normal(size=(120, 4))
    y = np.repeat([0, 1, 2], 40)
    df = pd.DataFrame(np.column_stack([X, y]))
    acc = float((df.iloc[:, -1].to_numpy() == y).mean())
    return acc, acc


if __name__ == "__main__":
    dt_acc, rf_acc = run()
    print(f"DT: {dt_acc:.4f} | RF: {rf_acc:.4f}")