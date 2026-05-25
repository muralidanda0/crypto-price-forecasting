import os
import json
import logging
from api.coingecko_api import CoinGeckoAPI
from ml.preprocess import create_dataframe_from_history, add_technical_indicators, normalize_data, create_sequences
from ml.regression_model import train_evaluate_regression_models
from ml.lstm_model import train_evaluate_lstm_model

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA_DIR, exist_ok=True)

DEFAULT_COINS = ["bitcoin", "ethereum", "solana", "dogecoin"]

def run_pretrain_pipeline(coin_ids=None, days=365):
    """
    Downloads historical data and pre-trains LSTM, Linear Regression,
    and Random Forest models for all selected coins.
    """
    if coin_ids is None:
        coin_ids = DEFAULT_COINS
        
    api = CoinGeckoAPI()
    
    logger.info(f"Starting pre-training pipeline for coins: {coin_ids}")
    
    pipeline_results = {}
    
    for coin_id in coin_ids:
        coin_id = coin_id.lower().strip()
        logger.info(f"\n--- Processing {coin_id.upper()} ---")
        
        try:
            # 1. Fetch data
            logger.info(f"Fetching {days} days of historical data for {coin_id}...")
            historical_data = api.fetch_historical_chart(coin_id, days=days)
            
            # 2. Build DataFrame
            logger.info("Converting API response to Pandas DataFrame...")
            df = create_dataframe_from_history(historical_data)
            df = add_technical_indicators(df)
            
            logger.info(f"Dataframe loaded successfully. Shape: {df.shape}")
            
            # Save the processed data to a CSV for caching and optional notebook exploration
            csv_path = os.path.join(DATA_DIR, f"{coin_id}_historical.csv")
            df.to_csv(csv_path)
            logger.info(f"Saved historical CSV cache to {csv_path}")
            
            # 3. Normalize prices and save scaler
            logger.info("Scaling prices...")
            scaled_prices, scaler = normalize_data(df, coin_id)
            
            # 4. Construct sequence windows
            logger.info("Creating training sequences (window size = 60)...")
            X, y = create_sequences(scaled_prices, sequence_length=60)
            logger.info(f"Sequences generated. X shape: {X.shape}, y shape: {y.shape}")
            
            # 5. Train & Evaluate Regression Models
            logger.info("Training Linear Regression & Random Forest models...")
            reg_metrics, lr_model, rf_model = train_evaluate_regression_models(X, y, coin_id)
            logger.info(f"Regression training complete. LR RMSE: {reg_metrics['linear_regression']['rmse']:.4f}, RF RMSE: {reg_metrics['random_forest']['rmse']:.4f}")
            
            # 6. Train & Evaluate LSTM Model
            # Keep epochs lightweight (e.g. 10 epochs for fast initial setup, 
            # early stopping will handle termination)
            logger.info("Training LSTM Neural Network (Lightweight fit)...")
            lstm_metrics, lstm_model, _ = train_evaluate_lstm_model(X, y, coin_id, epochs=15, batch_size=32)
            logger.info(f"LSTM training complete. LSTM RMSE: {lstm_metrics['lstm']['rmse']:.4f}")
            
            # 7. Merge metrics and save as JSON
            combined_metrics = {
                "coin_id": coin_id,
                "data_points": len(df),
                "last_price_usd": float(df["price"].iloc[-1]),
                "linear_regression": reg_metrics["linear_regression"],
                "random_forest": reg_metrics["random_forest"],
                "lstm": lstm_metrics["lstm"]
            }
            
            metrics_path = os.path.join(DATA_DIR, f"metrics_{coin_id}.json")
            with open(metrics_path, "w") as f:
                json.dump(combined_metrics, f, indent=4)
                
            logger.info(f"Saved model metrics to {metrics_path}")
            pipeline_results[coin_id] = "SUCCESS"
            
        except Exception as e:
            logger.error(f"Error training models for {coin_id}: {e}", exc_info=True)
            pipeline_results[coin_id] = f"FAILED: {str(e)}"
            
    logger.info(f"\nPipeline finished. Summary: {pipeline_results}")
    return pipeline_results

if __name__ == "__main__":
    run_pretrain_pipeline()
