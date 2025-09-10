import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import joblib

commodity_ticker = 'CL=F'  
external_ticker = '^GSPC'  
start_date = '2015-01-01'
end_date = '2023-01-01'

def fetch_price_series(ticker, start, end, prefer_cols=('Adj Close', 'Close')):
    """
    Download ticker and return a single pandas Series of prices.
    Robust to yfinance returning odd column layouts.
    """
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    if df.empty:
        raise ValueError(f"No data downloaded for {ticker} (empty DataFrame).")


    if isinstance(df.columns, pd.MultiIndex):
        print(f"DEBUG: {ticker} returned MultiIndex columns: {df.columns.tolist()}")

    for col in prefer_cols:
        if col in df.columns:
            s = df[col]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            s = s.copy()
            s.name = ticker
            return s


    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if numeric_cols:
        s = df[numeric_cols[0]].copy()
        s.name = ticker
        print(f"DEBUG: Using fallback numeric column '{numeric_cols[0]}' for {ticker}")
        return s

    print(f"DEBUG: Columns returned for {ticker}: {df.columns.tolist()}")
    raise ValueError(f"Couldn't find a usable price column in data for {ticker}.")
