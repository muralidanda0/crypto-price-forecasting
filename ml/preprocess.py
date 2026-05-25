import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import ta

# Directory configuration
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def create_dataframe_from_history(historical_data):
    """
    Parse historical market chart data from CoinGecko API into a structured pandas DataFrame.
    """
    prices = historical_data.get("prices", [])
    volumes = historical_data.get("total_volumes", [])
    mcaps = historical_data.get("market_caps", [])
    
    if not prices:
        raise ValueError("Historical data is empty, cannot preprocess.")
        
    df_prices = pd.DataFrame(prices, columns=["timestamp", "price"])
    df_volumes = pd.DataFrame(volumes, columns=["timestamp", "volume"])
    df_mcaps = pd.DataFrame(mcaps, columns=["timestamp", "market_cap"])
    
    # Merge datasets on timestamp
    df = pd.merge(df_prices, df_volumes, on="timestamp", how="inner")
    df = pd.merge(df, df_mcaps, on="timestamp", how="inner")
    
    # Convert timestamp (ms since epoch) to datetime
    df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("date", inplace=True)
    df.sort_index(inplace=True)
    
    return df

def add_technical_indicators(df):
    """
    Calculate and append SMA, EMA, RSI, and MACD technical indicators to the DataFrame.
    """
    df = df.copy()
    
    # Ensure there's sufficient data to calculate indicators
    if len(df) < 50:
        # Fallback to simple calculation or mock indicators if data size is very small
        df["sma_20"] = df["price"]
        df["sma_50"] = df["price"]
        df["ema_12"] = df["price"]
        df["ema_26"] = df["price"]
        df["rsi_14"] = 50.0
        df["macd"] = 0.0
        df["macd_signal"] = 0.0
        return df
        
    # Moving Averages
    df["sma_20"] = ta.trend.sma_indicator(df["price"], window=20)
    df["sma_50"] = ta.trend.sma_indicator(df["price"], window=50)
    
    # Exponential Moving Averages
    df["ema_12"] = ta.trend.ema_indicator(df["price"], window=12)
    df["ema_26"] = ta.trend.ema_indicator(df["price"], window=26)
    
    # Momentum: Relative Strength Index (RSI)
    df["rsi_14"] = ta.momentum.rsi(df["price"], window=14)
    
    # MACD (Moving Average Convergence Divergence)
    df["macd"] = ta.trend.macd(df["price"])
    df["macd_signal"] = ta.trend.macd_signal(df["price"])
    
    # Forward-fill / Backward-fill initial NaNs resulting from indicator windows
    df.ffill(inplace=True)
    df.bfill(inplace=True)
    
    return df

def normalize_data(df, coin_id, column="price"):
    """
    Normalize a specific column (normally 'price') using MinMaxScaler.
    Saves the scaler to models/scaler_<coin_id>.pkl for future reverse scaling.
    """
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    # Reshape for scikit-learn compatibility (needs 2D array)
    data = df[[column]].values
    scaled_data = scaler.fit_transform(data)
    
    # Save the scaler
    scaler_path = os.path.join(MODELS_DIR, f"scaler_{coin_id.lower()}.pkl")
    joblib.dump(scaler, scaler_path)
    
    return scaled_data, scaler

def load_scaler(coin_id):
    """
    Load a pre-fitted MinMaxScaler for a specific coin.
    """
    scaler_path = os.path.join(MODELS_DIR, f"scaler_{coin_id.lower()}.pkl")
    if os.path.exists(scaler_path):
        return joblib.load(scaler_path)
    else:
        logger_warn = f"Scaler not found for {coin_id}, creating default."
        # Create a basic scaler in case one isn't found (for fallback)
        scaler = MinMaxScaler(feature_range=(0, 1))
        return scaler

def create_sequences(data, sequence_length=60):
    """
    Convert 1D time-series data into windows of sequence_length as inputs (X)
    and the subsequent single step as outputs (y).
    """
    X = []
    y = []
    
    for i in range(sequence_length, len(data)):
        X.append(data[i - sequence_length:i, 0])
        y.append(data[i, 0])
        
    return np.array(X), np.array(y)

if __name__ == "__main__":
    # Quick sanity check
    print("Preprocess module ready.")
