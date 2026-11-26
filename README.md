# Airline Passengers Forecast

A practice project from my machine learning course - a first small time
series project. It forecasts monthly airline passengers using regression
on time-based features (trend, month of year, lagged values), and
includes a Streamlit app that forecasts future months.

## Dataset

The classic Airline Passengers dataset: 144 monthly totals of
international airline passengers, January 1949 to December 1960.
Included as `flights.csv`.

## Project structure

- `train.py` - feature engineering (trend, month, lags 1/2/3/12), model
  comparison, time-based evaluation, plot.
- `app.py` - Streamlit app: history chart, slider for how many months to
  forecast, recursive forecast table and chart.
- `results.svg` - actual vs predicted on the held-out last 2 years.
- `flights.csv` - the dataset.

## How to run

```bash
pip install -r requirements.txt
python train.py        # model comparison + plot
streamlit run app.py   # web app on http://localhost:8501
```

## Results (time-based split: train 1949-1957, test = last 24 months)

| Model             | RMSE (passengers) | MAE (passengers) |
|-------------------|-------------------|-------------------|
| Linear Regression | 20.2              | 16.6              |
| Random Forest     | 49.3              | 36.0              |

![results](results.svg)

## Honest notes

- Practice project. This is regression on engineered time features, not
  a proper statistical forecaster (ARIMA/Prophet would be the next step).
- The random forest does worse here because it cannot extrapolate the
  upward trend beyond the training range; the linear model can.
- Forecasts beyond a few months become unreliable fast.
