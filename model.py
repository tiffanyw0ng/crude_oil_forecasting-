import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
import joblib

commodity_ticker = 'CL=F'  
external_ticker = '^GSPC'  
start_date = '2015-01-01'
end_date = '2023-01-01'

def fetch_price_series(ticker, start, end, prefer_cols=('Adj Close', 'Close')):
    """Download ticker and return a single 1-D pandas Series of prices."""
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"No data downloaded for {ticker}. Check ticker and network.")
    if isinstance(df.columns, pd.MultiIndex):
        print(f"DEBUG: {ticker} returned MultiIndex columns: {df.columns.tolist()}")


    for col in prefer_cols:
        if col in df.columns:
            s = df[col]
            if isinstance(s, pd.DataFrame):
                s = s.iloc[:, 0]
            s = s.squeeze()
            if not isinstance(s, pd.Series):
                s = pd.Series(s, index=df.index)
            s.name = ticker
            return s

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if numeric_cols:
        s = df[numeric_cols[0]].squeeze().copy()
        s.name = ticker
        print(f"DEBUG: Using fallback numeric column '{numeric_cols[0]}' for {ticker}")
        return s

    print(f"DEBUG: Columns for {ticker}: {df.columns.tolist()}")
    raise ValueError(f"Couldn't find a usable price column for {ticker}.")

def create_features(df, target_col='price'):
    """Creates lag features and rolling averages (expects df with price column)."""
    df = df.copy()
    df['lag1'] = df[target_col].shift(1)
    df['lag7'] = df[target_col].shift(7)
    df['rolling_avg_7'] = df[target_col].shift(1).rolling(window=7, min_periods=1).mean()
    df['rolling_avg_30'] = df[target_col].shift(1).rolling(window=30, min_periods=1).mean()
    return df

def main():
    print("Fetching commodity and external data...")
    price_series = fetch_price_series(commodity_ticker, start_date, end_date)
    external_series = fetch_price_series(external_ticker, start_date, end_date)

    df = pd.concat([price_series, external_series], axis=1)

    df.columns = ['price', 'external']

    print("Combined raw shape:", df.shape)
    print(df.head())

    df.dropna(inplace=True)
    if df.empty:
        raise ValueError("Combined DataFrame empty after dropping NaNs. Check inputs.")

    print("Creating features...")
    df = create_features(df, 'price')
    df.dropna(inplace=True)
    print("After feature creation shape:", df.shape)
    print(df.head())

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df)
    df_scaled = pd.DataFrame(scaled_data, columns=df.columns, index=df.index)

    print("Data preprocessing complete.")
    print(df_scaled.head())

    joblib.dump(df_scaled, 'preprocessed_data.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    print("Saved preprocessed_data.pkl and scaler.pkl")

if __name__ == "__main__":
    main()
