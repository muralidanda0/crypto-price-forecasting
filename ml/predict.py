import os
import datetime
import numpy as np
import pandas as pd
from ml.preprocess import load_scaler
from ml.lstm_model import load_lstm_model
from ml.regression_model import load_regression_models

# Configure logging
import logging
logger = logging.getLogger(__name__)

def generate_forecasts(coin_id, df, forecast_days=30, sequence_length=60):
    """
    Generate rolling forecasts for 1, 7, and 30 days out using
    LSTM, Linear Regression, and Random Forest models.
    """
    coin_id = coin_id.lower().strip()
    
    # 1. Load scaler and models
    scaler = load_scaler(coin_id)
    lstm_model = load_lstm_model(coin_id)
    lr_model, rf_model = load_regression_models(coin_id)
    
    # Verify models exist
    missing = []
    if not lstm_model: missing.append("LSTM")
    if not lr_model: missing.append("Linear Regression")
    if not rf_model: missing.append("Random Forest")
    
    if missing:
        raise FileNotFoundError(f"Missing trained models for {coin_id}: {', '.join(missing)}. Please train the models first.")

    # 2. Extract the last 'sequence_length' prices from our DataFrame
    if len(df) < sequence_length:
        raise ValueError(f"DataFrame must contain at least {sequence_length} prices. Currently has {len(df)}")
        
    last_60_df = df.tail(sequence_length)
    last_60_prices = last_60_df["price"].values
    
    # Save the last date in the dataframe to generate future dates
    last_date = df.index[-1]
    future_dates = [(last_date + datetime.timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, forecast_days + 1)]
    
    # 3. Normalize the seed prices for rolling predictions
    # Fit scaling requires a 2D array, so we reshape, transform, and flatten
    seed_scaled = scaler.transform(last_60_prices.reshape(-1, 1)).flatten()
    
    # 4. Perform Rolling Forecast for LSTM
    lstm_predictions = []
    current_window_lstm = seed_scaled.copy()
    
    for _ in range(forecast_days):
        # Shape LSTM input: (1, sequence_length, 1)
        lstm_input = np.reshape(current_window_lstm, (1, sequence_length, 1))
        # Predict next step
        pred_scaled = lstm_model.predict(lstm_input, verbose=0)[0][0]
        lstm_predictions.append(pred_scaled)
        # Shift window: drop first element, append predicted price
        current_window_lstm = np.append(current_window_lstm[1:], pred_scaled)

    # 5. Perform Rolling Forecast for Linear Regression
    lr_predictions = []
    current_window_lr = seed_scaled.copy()
    
    for _ in range(forecast_days):
        # Linear Regression expects (1, sequence_length)
        lr_input = np.reshape(current_window_lr, (1, sequence_length))
        pred_scaled = lr_model.predict(lr_input)[0]
        lr_predictions.append(pred_scaled)
        current_window_lr = np.append(current_window_lr[1:], pred_scaled)

    # 6. Perform Rolling Forecast for Random Forest
    rf_predictions = []
    current_window_rf = seed_scaled.copy()
    
    for _ in range(forecast_days):
        # Random Forest expects (1, sequence_length)
        rf_input = np.reshape(current_window_rf, (1, sequence_length))
        pred_scaled = rf_model.predict(rf_input)[0]
        rf_predictions.append(pred_scaled)
        current_window_rf = np.append(current_window_rf[1:], pred_scaled)

    # 7. Inverse scale all predictions back to USD
    lstm_predictions_usd = scaler.inverse_transform(np.array(lstm_predictions).reshape(-1, 1)).flatten().tolist()
    lr_predictions_usd = scaler.inverse_transform(np.array(lr_predictions).reshape(-1, 1)).flatten().tolist()
    rf_predictions_usd = scaler.inverse_transform(np.array(rf_predictions).reshape(-1, 1)).flatten().tolist()
    
    # 8. Organize into clean forecasting structures
    forecast_results = {
        "dates": future_dates,
        "lstm": {
            "1_day": lstm_predictions_usd[0],
            "7_day": lstm_predictions_usd[:7],
            "30_day": lstm_predictions_usd
        },
        "linear_regression": {
            "1_day": lr_predictions_usd[0],
            "7_day": lr_predictions_usd[:7],
            "30_day": lr_predictions_usd
        },
        "random_forest": {
            "1_day": rf_predictions_usd[0],
            "7_day": rf_predictions_usd[:7],
            "30_day": rf_predictions_usd
        }
    }
    
    return forecast_results

if __name__ == "__main__":
    print("Prediction module ready.")
