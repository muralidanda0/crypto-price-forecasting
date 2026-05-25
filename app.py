import os
import json
import logging
import threading
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from api.coingecko_api import CoinGeckoAPI
from ml.preprocess import create_dataframe_from_history, add_technical_indicators
from ml.predict import generate_forecasts
from pretrain import run_pretrain_pipeline, DEFAULT_COINS

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

# Instantiate API client
coingecko_client = CoinGeckoAPI()

# In-memory dictionary to track background model training statuses
# Statuses can be: "idle", "training", "success", "failed"
training_status = {coin: "idle" for coin in DEFAULT_COINS}
training_errors = {}

# Locks to prevent race conditions during training
training_lock = threading.Lock()

@app.route("/")
def index():
    """Serve the primary interactive dashboard."""
    return render_template("index.html")

@app.route("/api/coins")
def get_coins():
    """
    Return list of supported cryptocurrencies on our dashboard.
    """
    coins_list = [
        {"id": "bitcoin", "name": "Bitcoin", "symbol": "BTC", "color": "#f7931a"},
        {"id": "ethereum", "name": "Ethereum", "symbol": "ETH", "color": "#627eea"},
        {"id": "solana", "name": "Solana", "symbol": "SOL", "color": "#14f195"},
        {"id": "dogecoin", "name": "Dogecoin", "symbol": "DOGE", "color": "#c2a633"}
    ]
    return jsonify(coins_list)

@app.route("/api/market/<coin_id>")
def get_market_data(coin_id):
    """
    Retrieve live stats and metadata for a specific coin.
    """
    coin_id = coin_id.lower().strip()
    try:
        # Fetch metadata and live prices
        metadata = coingecko_client.fetch_coin_metadata(coin_id)
        live_prices = coingecko_client.fetch_live_prices([coin_id])
        
        coin_price_data = live_prices.get(coin_id, {})
        
        response_data = {
            "id": coin_id,
            "name": metadata.get("name"),
            "symbol": metadata.get("symbol").upper(),
            "description": metadata.get("description", ""),
            "image": metadata.get("image", ""),
            "live_price_usd": coin_price_data.get("usd", 0.0),
            "market_cap_usd": coin_price_data.get("usd_market_cap", 0.0),
            "volume_24h_usd": coin_price_data.get("usd_24h_vol", 0.0),
            "change_24h_percent": coin_price_data.get("usd_24h_change", 0.0)
        }
        return jsonify(response_data)
    except Exception as e:
        logger.error(f"Error fetching market data for {coin_id}: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/historical/<coin_id>")
def get_historical_data(coin_id):
    """
    Retrieve historical close prices and volumes for charts.
    """
    coin_id = coin_id.lower().strip()
    days = request.args.get("days", default=365, type=int)
    
    try:
        historical_raw = coingecko_client.fetch_historical_chart(coin_id, days=days)
        df = create_dataframe_from_history(historical_raw)
        df_indicators = add_technical_indicators(df)
        
        # Format dates and numerical prices for response
        dates = [d.strftime("%Y-%m-%d") for d in df_indicators.index]
        prices = df_indicators["price"].tolist()
        volumes = df_indicators["volume"].tolist()
        
        # Technical indicators
        sma_20 = df_indicators["sma_20"].tolist()
        sma_50 = df_indicators["sma_50"].tolist()
        rsi_14 = df_indicators["rsi_14"].tolist()
        macd = df_indicators["macd"].tolist()
        macd_signal = df_indicators["macd_signal"].tolist()
        
        return jsonify({
            "coin_id": coin_id,
            "dates": dates,
            "prices": prices,
            "volumes": volumes,
            "sma_20": sma_20,
            "sma_50": sma_50,
            "rsi_14": rsi_14,
            "macd": macd,
            "macd_signal": macd_signal,
            "is_synthetic": historical_raw.get("is_synthetic", False)
        })
    except Exception as e:
        logger.error(f"Error fetching historical data for {coin_id}: {e}")
        return jsonify({"error": str(e)}), 500

@app.route("/api/forecast/<coin_id>")
def get_forecast(coin_id):
    """
    Expose ML forecasting predictions and historical metrics.
    """
    coin_id = coin_id.lower().strip()
    try:
        # Load historical series to serve as prediction seeds
        historical_raw = coingecko_client.fetch_historical_chart(coin_id, days=365)
        df = create_dataframe_from_history(historical_raw)
        
        # Generate 30-day forecast across all models
        logger.info(f"Generating price forecasts for {coin_id}...")
        forecast_results = generate_forecasts(coin_id, df)
        
        # Load saved performance metrics
        metrics_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), 
            "data", 
            f"metrics_{coin_id}.json"
        )
        
        metrics = {}
        if os.path.exists(metrics_file):
            with open(metrics_file, "r") as f:
                metrics = json.load(f)
        else:
            logger.warning(f"Metrics file not found for {coin_id}. Serving placeholder metrics.")
            metrics = {
                "lstm": {"rmse": 0.0, "mae": 0.0, "r2": 0.0, "mape": 0.0},
                "linear_regression": {"rmse": 0.0, "mae": 0.0, "r2": 0.0, "mape": 0.0},
                "random_forest": {"rmse": 0.0, "mae": 0.0, "r2": 0.0, "mape": 0.0}
            }
            
        return jsonify({
            "coin_id": coin_id,
            "forecast": forecast_results,
            "metrics": metrics
        })
    except FileNotFoundError as fnf:
        # Model not trained yet
        logger.warning(f"Models not found for {coin_id}: {fnf}")
        return jsonify({
            "error": "models_not_trained",
            "message": f"Models for {coin_id} are not pre-trained yet. Please trigger a training session."
        }), 404
    except Exception as e:
        logger.error(f"Error generating forecast for {coin_id}: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500

def async_train_worker(coin_id):
    """
    Worker function executed in background threads to train models for a specific coin.
    """
    global training_status, training_errors
    
    with training_lock:
        training_status[coin_id] = "training"
        
    try:
        logger.info(f"Background thread starting model training for {coin_id}")
        run_pretrain_pipeline([coin_id], days=365)
        
        with training_lock:
            training_status[coin_id] = "success"
            logger.info(f"Background thread training completed successfully for {coin_id}")
    except Exception as e:
        with training_lock:
            training_status[coin_id] = "failed"
            training_errors[coin_id] = str(e)
        logger.error(f"Background training failed for {coin_id}: {e}")

@app.route("/api/train/<coin_id>", methods=["POST"])
def trigger_training(coin_id):
    """
    Launch background thread to retrain the models for a coin.
    """
    coin_id = coin_id.lower().strip()
    
    if coin_id not in DEFAULT_COINS and coin_id not in training_status:
        # Register new coin dynamically in status tracker
        training_status[coin_id] = "idle"
        
    if training_status.get(coin_id) == "training":
        return jsonify({
            "coin_id": coin_id,
            "status": "already_training",
            "message": f"Retraining models for {coin_id} is already in progress."
        })
        
    # Start thread
    thread = threading.Thread(target=async_train_worker, args=(coin_id,))
    thread.daemon = True
    thread.start()
    
    return jsonify({
        "coin_id": coin_id,
        "status": "training_started",
        "message": f"Model training initiated for {coin_id} in background."
    })

@app.route("/api/train/status/<coin_id>")
def get_training_status(coin_id):
    """
    Retrieve current model training status for a coin.
    """
    coin_id = coin_id.lower().strip()
    status = training_status.get(coin_id, "idle")
    error = training_errors.get(coin_id, None)
    
    response = {"coin_id": coin_id, "status": status}
    if error:
        response["error"] = error
        
    return jsonify(response)

if __name__ == "__main__":
    # Standard local debug server config
    app.run(host="0.0.0.0", port=5000, debug=True)
