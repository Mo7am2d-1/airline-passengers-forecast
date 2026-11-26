"""Airline passengers forecasting: regression on time-based features.

Dataset: classic Airline Passengers dataset (144 monthly totals, 1949-1960).
Approach: predict monthly passengers from trend, month-of-year and lag
features with a regression model. NOT an ARIMA/statistical forecaster -
this is the regression-on-features approach covered in my course.
Evaluation uses a time-based split: train on 1949-1957, test on 1958-1960.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

# 1. Load and build a proper date index
df = pd.read_csv("flights.csv")
df["date"] = pd.date_range("1949-01", periods=len(df), freq="MS")
df = df.set_index("date")
print(f"Loaded {len(df)} months ({df.index[0]:%b %Y} to {df.index[-1]:%b %Y})")

# 2. Feature engineering: trend, month of year, lags
def make_features(s):
    out = pd.DataFrame(index=s.index)
    out["trend"] = np.arange(len(s))
    out["month"] = s.index.month
    for lag in (1, 2, 3, 12):
        out[f"lag_{lag}"] = s.shift(lag)
    return pd.get_dummies(out, columns=["month"], drop_first=True)

X_all = make_features(df["passengers"])
y_all = df["passengers"]
data = X_all.join(y_all).dropna()
X, y = data.drop(columns=["passengers"]), data["passengers"]

# 3. Time-based split: last 24 months are the test set
X_train, X_test = X.iloc[:-24], X.iloc[-24:]
y_train, y_test = y.iloc[:-24], y.iloc[-24:]
print(f"Train: {len(X_train)} months, test: {len(X_test)} months\n")

# 4. Compare two models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
}
results = {}
fitted = {}
for name, m in models.items():
    m.fit(X_train, y_train)
    pred = m.predict(X_test)
    results[name] = {
        "rmse": mean_squared_error(y_test, pred) ** 0.5,
        "mae": mean_absolute_error(y_test, pred),
    }
    fitted[name] = m
    r = results[name]
    print(f"{name:18s} RMSE={r['rmse']:.1f} passengers, MAE={r['mae']:.1f}")

best = min(results, key=lambda k: results[k]["rmse"])
print(f"\nBest model by RMSE: {best}")

# 5. Plot: full history + test-period predictions
plt.figure(figsize=(11, 5))
plt.plot(y.index, y.values, label="actual", color="steelblue")
plt.plot(y_test.index, fitted[best].predict(X_test), "o--", color="darkorange",
         label=f"{best} prediction (test period)")
plt.axvline(y_test.index[0], color="gray", ls=":", label="train/test split")
plt.legend()
plt.ylabel("monthly passengers")
plt.title("Airline passengers - forecast on the held-out last 2 years")
plt.tight_layout()
plt.savefig("results.svg")
print("Saved results.svg")
