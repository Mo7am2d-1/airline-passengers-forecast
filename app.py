"""Streamlit app: airline passengers forecast.

Trains a linear regression on trend + month + lag features from the
classic Airline Passengers dataset (1949-1960, included as flights.csv)
and forecasts future months recursively.

Run with:  streamlit run app.py
"""

import pandas as pd
import numpy as np
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error


@st.cache_resource
def train_model():
    df = pd.read_csv("flights.csv")
    df["date"] = pd.date_range("1949-01", periods=len(df), freq="MS")
    df = df.set_index("date")
    s = df["passengers"]

    def features(idx, history):
        out = pd.DataFrame(index=idx)
        out["trend"] = np.arange(len(history))
        out["month"] = idx.month
        for lag in (1, 2, 3, 12):
            out[f"lag_{lag}"] = history.shift(lag)
        return pd.get_dummies(out, columns=["month"], drop_first=True)

    X = features(s.index, s).join(s.rename("y")).dropna()
    y = X.pop("y")
    X_tr, X_te, y_tr, y_te = X.iloc[:-24], X.iloc[-24:], y.iloc[:-24], y.iloc[-24:]
    model = LinearRegression().fit(X_tr, y_tr)
    pred = model.predict(X_te)
    stats = {"rmse": mean_squared_error(y_te, pred) ** 0.5,
             "mae": mean_absolute_error(y_te, pred)}
    cols = X.columns
    return model, s, stats, cols


model, s, stats, cols = train_model()

st.title("Airline passengers forecast")
st.write("Practice project on the classic Airline Passengers dataset "
         "(144 months, 1949-1960). Linear regression on trend, month and "
         "lag features - not an ARIMA model.")
st.write(f"Held-out last 2 years - RMSE **{stats['rmse']:.1f}** passengers, "
         f"MAE **{stats['mae']:.1f}**")

st.line_chart(s.rename("monthly passengers"))

n = st.slider("Months to forecast after Dec 1960", 1, 36, 12)

# recursive forecast: feed predictions back as lag values
history = s.copy()
future_idx = pd.date_range(s.index[-1] + pd.offsets.MonthBegin(1), periods=n, freq="MS")
t0 = len(history)
preds = []
for i in range(n):
    row = {"trend": t0 + i, "month": future_idx[i].month}
    for lag in (1, 2, 3, 12):
        row[f"lag_{lag}"] = history.iloc[-lag]
    Xr = pd.get_dummies(pd.DataFrame([row]), columns=["month"], drop_first=True)
    Xr = Xr.reindex(columns=cols, fill_value=0)
    p = float(model.predict(Xr)[0])
    preds.append(p)
    history = pd.concat([history, pd.Series([p], index=[future_idx[i]])])

fc = pd.Series(preds, index=future_idx)
st.subheader(f"Forecast for the next {n} months")
st.line_chart(pd.DataFrame({"actual": s, "forecast": fc}))
st.table(fc.round(0).astype(int).rename("predicted passengers"))
st.caption("Simple regression on time features, learned from 12 years of data - "
           "uncertainty grows quickly beyond a few months.")
