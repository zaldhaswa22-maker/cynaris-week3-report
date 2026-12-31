import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X, y = fetch_california_housing(return_X_y=True, as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

lin = LinearRegression().fit(X_tr, y_tr)
print(pd.Series(lin.coef_, index=X.columns).round(3), "\n")

pred = lin.predict(X_te)
mse = mean_squared_error(y_te, pred)
print(f"MSE={mse:.3f} RMSE={np.sqrt(mse):.3f} MAE={mean_absolute_error(y_te, pred):.3f} R2={r2_score(y_te, pred):.3f}\n")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(8, 3))
a1.scatter(y_te, pred, s=8, alpha=0.4)
a1.plot([y_te.min(), y_te.max()], [y_te.min(), y_te.max()], "r--")
a2.scatter(pred, y_te - pred, s=8, alpha=0.4)
a2.axhline(0, color="r", ls="--")
plt.tight_layout()
plt.savefig("plots.png", dpi=120)

models = {
    "LinReg": LinearRegression(),
    "Ridge": make_pipeline(StandardScaler(), Ridge(1.0)),
    "Lasso": make_pipeline(StandardScaler(), Lasso(0.01, max_iter=5000)),
}
rows = []
for name, m in models.items():
    p = m.fit(X_tr, y_tr).predict(X_te)
    e = mean_squared_error(y_te, p)
    rows.append([name, round(e, 3), round(float(np.sqrt(e)), 3), round(mean_absolute_error(y_te, p), 3), round(r2_score(y_te, p), 3)])
print(pd.DataFrame(rows, columns=["Model", "MSE", "RMSE", "MAE", "R2"]).to_string(index=False))