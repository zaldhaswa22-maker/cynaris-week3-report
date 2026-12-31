import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

d = fetch_california_housing(as_frame=True)
X_tr, X_te, y_tr, y_te = train_test_split(d.data, d.target, test_size=0.2, random_state=42)

m = LinearRegression().fit(X_tr, y_tr)
print(dict(zip(d.feature_names, np.round(m.coef_, 3))))

p = m.predict(X_te)
plt.subplot(1, 2, 1); plt.scatter(y_te, p, s=8); plt.title("Pred vs Actual")
plt.subplot(1, 2, 2); plt.scatter(p, y_te - p, s=8); plt.axhline(0, c="r"); plt.title("Residuals")
plt.tight_layout(); plt.savefig("plots.png"); plt.close()

models = {"LR": m, "Ridge": Ridge().fit(X_tr, y_tr), "Lasso": Lasso(0.01).fit(X_tr, y_tr)}
rows = [{"Model": k, "MSE": mean_squared_error(y_te, v.predict(X_te)),
         "RMSE": np.sqrt(mean_squared_error(y_te, v.predict(X_te))),
         "MAE": mean_absolute_error(y_te, v.predict(X_te)),
         "R2": r2_score(y_te, v.predict(X_te))} for k, v in models.items()]
print(pd.DataFrame(rows).round(4).to_string(index=False))