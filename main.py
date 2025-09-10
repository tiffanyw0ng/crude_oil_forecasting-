import os
import base64
import io
import textwrap
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")   
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.base import clone
import time

CANDIDATES = [
    "backtest_results_efficient.csv",
    "backtest_results.csv",
    "backtest_results_lgb.csv",
    "backtest_results.csv"
]
OUT_CSV = "backtest_results_report.csv"
OUT_PNG = "backtest_plot.png"
OUT_HTML = "report.html"
OUT_README = "README.md"

def find_existing_results():
    for fn in CANDIDATES:
        if os.path.exists(fn):
            try:
                df = pd.read_csv(fn, index_col=0, parse_dates=True)
                if "Actual" in df.columns and "Predicted" in df.columns:
                    print("Found existing results:", fn)
                    return df
            except Exception:
                print("Please ")
    return None

def quick_backtest_from_preproc(max_rows=5000, retrain_every=20):
    PREPROC_FILE = "preprocessed_data.pkl"
    SCALER_FILE = "scaler.pkl"
    if not os.path.exists(PREPROC_FILE):
        raise FileNotFoundError(f"{PREPROC_FILE} not found; run preprocessing first or provide a backtest CSV.")
    print("Loading preprocessed data...")
    df_scaled = joblib.load(PREPROC_FILE)
    scaler = joblib.load(SCALER_FILE)
    if len(df_scaled) > max_rows:
        df_scaled = df_scaled.iloc[-max_rows:]
        print(f"Truncated to last {max_rows} rows for quick run.")
    n = len(df_scaled)
    initial_train_size = int(n * 0.8)
    HGB_PARAMS = dict(max_iter=100, learning_rate=0.05, random_state=42)

    X_init = df_scaled.iloc[:initial_train_size].drop(columns=["price"])
    y_init = df_scaled.iloc[:initial_train_size]["price"]

    print("Training initial lightweight model...")
    model = HistGradientBoostingRegressor(**HGB_PARAMS)
    model.fit(X_init, y_init)

    preds = []
    actuals = []
    idxs = []
    last_trained_at = initial_train_size

    for i in range(initial_train_size, n):
        row = df_scaled.iloc[i:i+1]
        X_test = row.drop(columns=["price"])
        y_true = row["price"].iloc[0]

        if (i - last_trained_at) >= retrain_every:
            X_train = df_scaled.iloc[:i].drop(columns=["price"])
            y_train = df_scaled.iloc[:i]["price"]
            model = HistGradientBoostingRegressor(**HGB_PARAMS)
            model.fit(X_train, y_train)
            last_trained_at = i
        y_pred = model.predict(X_test)[0]
        preds.append(y_pred)
        actuals.append(y_true)
        idxs.append(row.index[0])

    results_scaled = pd.DataFrame({"Actual": actuals, "Predicted": preds}, index=pd.to_datetime(idxs))


    dummy = pd.DataFrame(np.zeros((len(results_scaled), df_scaled.shape[1])), columns=df_scaled.columns, index=results_scaled.index)
    dummy["price"] = results_scaled["Predicted"].values
    pred_unscaled = scaler.inverse_transform(dummy)[:, list(df_scaled.columns).index("price")]
    dummy["price"] = results_scaled["Actual"].values
    act_unscaled = scaler.inverse_transform(dummy)[:, list(df_scaled.columns).index("price")]

    df_out = pd.DataFrame({"Actual": act_unscaled, "Predicted": pred_unscaled}, index=results_scaled.index)
    return df_out

def produce_assets(df_results):
    rmse = mean_squared_error(df_results["Actual"], df_results["Predicted"], squared=False)
    mae = mean_absolute_error(df_results["Actual"], df_results["Predicted"])

    head = df_results.head(10)
    tail = df_results.tail(10)

    ds = df_results
    if len(ds) > 2000:
        ds = ds.iloc[::max(1, len(ds)//2000)]
    plt.figure(figsize=(1200/100, 600/100), dpi=100)
    plt.plot(ds.index, ds["Actual"], label="Actual", linewidth=1)
    plt.plot(ds.index, ds["Predicted"], label="Predicted", linestyle="--", linewidth=1)
    plt.title("Backtest: Crude Oil Price Forecast")
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(OUT_PNG, dpi=150)
    plt.close()
    print("Saved PNG:", OUT_PNG)

    df_results.to_csv(OUT_CSV)
    print("Saved CSV:", OUT_CSV)

    with open(OUT_PNG, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    img_tag = f"data:image/png;base64,{b64}"

    html = f"""
    <!doctype html>
    <html>
    <head>
      <meta charset="utf-8"/>
      <title>Backtest Report</title>
      <style>
        body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial; margin: 24px; }}
        .metrics {{ display:flex; gap:20px; }}
        .metric {{ padding:12px; border-radius:8px; background:#f7f7f7; }}
        table {{ border-collapse: collapse; margin-top: 12px; }}
        th, td {{ border: 1px solid #ddd; padding: 6px 8px; }}
        thead th {{ background:#fafafa; }}
        img.report {{ max-width: 100%; height: auto; border: 1px solid #ddd; }}
      </style>
    </head>
    <body>
      <h1>Backtest Report — Crude Oil Forecast</h1>
      <p>Generated: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
      <div class="metrics">
        <div class="metric"><strong>RMSE</strong><div>{rmse:.4f}</div></div>
        <div class="metric"><strong>MAE</strong><div>{mae:.4f}</div></div>
        <div class="metric"><strong>Rows</strong><div>{len(df_results):,}</div></div>
      </div>
      <h2>Plot</h2>
      <img class="report" src="{img_tag}" alt="backtest plot"/>
      <h2>Sample (head)</h2>
      {head.to_html()}
      <h2>Sample (tail)</h2>
      {tail.to_html()}
      <h2>Download</h2>
      <ul>
        <li><a href="{OUT_CSV}">Download CSV ({OUT_CSV})</a></li>
        <li><a href="{OUT_PNG}">Download PNG ({OUT_PNG})</a></li>
      </ul>
    </body>
    </html>
    """
    with open(OUT_HTML, "w", encoding="utf8") as f:
        f.write(textwrap.dedent(html))
    print("Saved HTML report:", OUT_HTML)

    readme_md = f"""# Backtest Report

This repository contains a backtest of a crude oil price forecasting model.

![Backtest plot]({OUT_PNG})

**Metrics**

- RMSE: **{rmse:.4f}**
- MAE: **{mae:.4f}**
- Rows: **{len(df_results):,}**

Open `report.html` for a self-contained interactive report (base64-embedded PNG).
"""
    with open(OUT_README, "w", encoding="utf8") as f:
        f.write(readme_md)
    print("Saved README.md")

def main():
    df = find_existing_results()
    if df is None:
        print("No existing results CSV found — attempting a quick backtest (lightweight).")
        try:
            df = quick_backtest_from_preproc(max_rows=3000, retrain_every=30)
        except Exception as e:
            print("Failed to generate quick backtest:", str(e))
            print("Give me a backtest CSV (one of the candidate names) or run the full backtest script first.")
            raise SystemExit(1)
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    produce_assets(df)

if __name__ == "__main__":
    main()
