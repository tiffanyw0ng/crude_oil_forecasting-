import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import time
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.base import clone


PREPROC_FILE = "preprocessed_data.pkl"
SCALER_FILE = "scaler.pkl"
MODEL_FILE = "model.pkl"

RETRAIN_EVERY = 10         
INITIAL_TRAIN_FRAC = 0.8
HGB_PARAMS = dict(max_iter=200, learning_rate=0.05, random_state=42)


try:
    df_scaled = joblib.load(PREPROC_FILE)
    scaler = joblib.load(SCALER_FILE)
except FileNotFoundError:
    print("Error: Required files not found. Run the preprocessing script first.")
    raise SystemExit(1)

if "price" not in df_scaled.columns:
    raise ValueError("preprocessed_data must contain a 'price' column")

n_rows = len(df_scaled)
initial_train_size = int(n_rows * INITIAL_TRAIN_FRAC)
X_init = df_scaled.iloc[:initial_train_size].drop(columns=["price"])
y_init = df_scaled.iloc[:initial_train_size]["price"]


model = HistGradientBoostingRegressor(**HGB_PARAMS)
t0 = time.time()
model.fit(X_init, y_init)
t_fit = time.time() - t0
print(f"Initial model trained on {len(X_init)} rows in {t_fit:.2f}s")
joblib.dump(model, MODEL_FILE) 


def backtest_expanding(model, data, initial_train_size, retrain_every=10, hgb_params=None):
    """
    Expanding-window backtest that retrains only every `retrain_every` steps.
    Returns DataFrame with scaled Actual and Predicted values and timing stats.
    """
    n = len(data)
    preds = []
    actuals = []
    timestamps = []

    last_trained_at = initial_train_size
    fit_times = []
    retrain_count = 0


    current_model = clone(model)
    current_model.fit(data.iloc[:initial_train_size].drop(columns=["price"]),
                      data.iloc[:initial_train_size]["price"])

    for i in range(initial_train_size, n):
        test_row = data.iloc[i:i+1]
        X_test = test_row.drop(columns=["price"])
        y_true = test_row["price"].iloc[0]           


        if (i - last_trained_at) >= retrain_every:
            X_train = data.iloc[:i].drop(columns=["price"])
            y_train = data.iloc[:i]["price"]

            m = HistGradientBoostingRegressor(**(hgb_params or HGB_PARAMS))
            t0 = time.time()
            m.fit(X_train, y_train)
            t1 = time.time()
            fit_times.append(t1 - t0)
            retrain_count += 1
            last_trained_at = i
            current_model = m

        y_pred = current_model.predict(X_test)[0]

        preds.append(y_pred)
        actuals.append(y_true)
        timestamps.append(test_row.index[0])

    stats = {
        "retrain_count": retrain_count,
        "fit_times": fit_times,
        "avg_fit_time": np.mean(fit_times) if fit_times else 0.0,
        "total_time": sum(fit_times) + 0.0
    }

    return pd.DataFrame({"Actual": actuals, "Predicted": preds}, index=pd.to_datetime(timestamps)), stats


print("Running efficient backtest...")
start_all = time.time()
results_scaled, stats = backtest_expanding(model, df_scaled, initial_train_size, retrain_every=RETRAIN_EVERY, hgb_params=HGB_PARAMS)
total_time = time.time() - start_all
print(f"Backtest finished in {total_time:.2f}s (retrained {stats['retrain_count']} times).")
if stats["retrain_count"] > 0:
    print(f"Average retrain time: {stats['avg_fit_time']:.2f}s (total retrain time {sum(stats['fit_times']):.2f}s)")

dummy = pd.DataFrame(np.zeros((len(results_scaled), df_scaled.shape[1])), columns=df_scaled.columns, index=results_scaled.index)
dummy["price"] = results_scaled["Predicted"].values
pred_unscaled = scaler.inverse_transform(dummy)[:, list(df_scaled.columns).index("price")]

dummy["price"] = results_scaled["Actual"].values
actual_unscaled = scaler.inverse_transform(dummy)[:, list(df_scaled.columns).index("price")]

results_unscaled = pd.DataFrame({"Actual": actual_unscaled, "Predicted": pred_unscaled}, index=results_scaled.index)


rmse = mean_squared_error(results_unscaled["Actual"], results_unscaled["Predicted"], squared=False)
mae = mean_absolute_error(results_unscaled["Actual"], results_unscaled["Predicted"])
print(f"RMSE (USD): {rmse:.4f}, MAE (USD): {mae:.4f}")


plt.figure(figsize=(14, 7))
plt.plot(results_unscaled.index, results_unscaled["Actual"], label="Actual", linewidth=1)
plt.plot(results_unscaled.index, results_unscaled["Predicted"], label="Predicted", linestyle="--", linewidth=1)
plt.title(f"Efficient Backtest (RETRAIN_EVERY={RETRAIN_EVERY})")
plt.xlabel("Date")
plt.ylabel("Price (USD)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

results_unscaled.to_csv('backtest_results_efficient.csv')
joblib.dump(model, MODEL_FILE)
print("Saved results to backtest_results_efficient.csv and final model to", MODEL_FILE)
