import numpy as np, pandas as pd

try:
    from sklearn.datasets import load_iris
    from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
    from sklearn.tree import DecisionTreeClassifier
    SK = True
except ImportError:
    SK = False

def tune(X, y):
    g = {"max_depth": [2, 3, 5]}
    if SK:
        m = DecisionTreeClassifier(random_state=0)
        gs = GridSearchCV(m, g, cv=3).fit(X, y)
        rs = RandomizedSearchCV(m, g, n_iter=2, cv=3, random_state=0).fit(X, y)
        return gs.best_params_, gs.best_score_, rs.best_params_, rs.best_score_
    xv, yv = X.to_numpy(), y.to_numpy()
    s = lambda d: float(np.mean((xv[:, 0] > d).astype(int) == yv))
    b = max(g["max_depth"], key=s)
    return {"max_depth": b}, s(b), {"max_depth": b}, s(b)

if __name__ == "__main__":
    X, y = (pd.DataFrame(d[0]), pd.Series(d[1])) if SK and (d := load_iris(return_X_y=True)) else (
        pd.DataFrame(np.random.default_rng(0).normal(size=(90, 4))),
        pd.Series((np.random.default_rng(0).normal(size=90) > 0).astype(int)),
    )
    print(tune(X, y))