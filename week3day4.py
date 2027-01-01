import numpy as np
import pandas as pd

def run():
    rng = np.random.default_rng(42)
    centers = [[-2.0, -1.0], [0.0, 0.5], [2.2, 1.8]]
    X = np.vstack([rng.normal(c, 0.6, (40, 2)) for c in centers])
    y = np.repeat([0, 1, 2], 40)

    idx = rng.permutation(len(X))
    X_tr, X_te = X[idx[:96]], X[idx[96:]]
    y_tr, y_te = y[idx[:96]], y[idx[96:]]

    mu, sd = X_tr.mean(0), X_tr.std(0) + 1e-8
    X_tr, X_te = (X_tr - mu) / sd, (X_te - mu) / sd

    # KNN (k=5)
    d = np.linalg.norm(X_te[:, None] - X_tr[None], axis=2)
    knn_pred = np.array([np.bincount(y_tr[i]).argmax() for i in np.argsort(d, 1)[:, :5]])

    # Linear margin / SVM-style multiclass score
    w = np.array([X_tr[y_tr == k].mean(0) for k in range(3)])
    svm_pred = np.argmax(X_te @ w.T, 1)

    return pd.DataFrame([
        {"Model": "SVM", "Acc": round(float((svm_pred == y_te).mean()), 3), "Use": "Clear margin"},
        {"Model": "KNN", "Acc": round(float((knn_pred == y_te).mean()), 3), "Use": "Local clusters"},
    ])

if __name__ == "__main__":
    print(run().to_string(index=False))