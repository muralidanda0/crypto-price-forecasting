# CryptoVision - Cryptocurrency Price Forecasting Platform

CryptoVision is an AI-powered, full-stack cryptocurrency price forecasting platform capable of predicting future asset price trends. It dynamically grabs real-time and historical coin data via the CoinGecko API, preprocesses multi-variable closing prices, computes technical indicators, trains/evaluates three machine learning models in parallel (LSTM Deep Learning, Random Forest, and Linear Regression), and serves interactive predictive charts on a premium glassmorphic dark-theme dashboard.

---

## 🚀 Key Features

*   **Real-time & Historical Data Streams:** Full wrapper integration with CoinGecko's REST API, featuring a resilient **10-minute local disk cache** and a **high-fidelity synthetic random-walk generator** as a rate-limit fallback.
*   **Modular ML Architecture:**
    *   **Data Pipeline:** Standardizes features using a saved MinMaxScaler and computes advanced indicators (**SMA-20/50, EMA-12/26, RSI-14, and MACD**) using the `ta` engine.
    *   **Time-Series Sequence Windowing:** Structures inputs into a chronological sliding window ($W=60$ days) to predict tomorrow's price.
    *   **Model Triad:** Fits **LSTM (Keras Sequential)**, **Random Forest Regressor**, and **Linear Regression** side-by-side using a chronological train-test split (no lookahead bias).
*   **Recursive Rolling Projections:** Implements a rolling forecast script to recursively feed yesterday's prediction back into the input sequence, outputting exact **1-day, 7-day, and 30-day forecast lines**.
*   **REST API Layer:** Exposes clean JSON endpoints in Flask to query live prices, historical series, 30-day projections, model performance error metrics (RMSE, MAE, MAPE, $R^2$), and trigger async retraining.
*   **Premium Interactive UX:**
    *   **Sleek Aesthetics:** High-contrast neon glows, true glassmorphism, responsive grid layout, and custom fonts (Outfit, Inter).
    *   **Dynamic Graphics:** Interactive vector trend charts overlaying multiple forecasts using Plotly.js, with toggleable SMA indicators and RSI subplots.
    *   **AI Insight Engine:** Translates real-time momentum indicators (RSI boundary and SMA Golden/Death crossovers) into automated Buy/Sell signals and rotates a responsive gauge pointer.
    *   **Non-Blocking Retraining Control:** Serves background threading so model retraining doesn't freeze the backend, displaying a real-time status banner via UI polling.

---

## 📂 Project Structure

```
crypto-forecasting-platform/
├── app.py                      # Flask Server & REST API Routes
├── requirements.txt            # Python Dependencies
├── README.md                   # Platform Documentation & Setup Guide
├── pretrain.py                 # Initial Model Pre-Training Master Script
│
├── data/                       # CSV cache and serialized evaluation metrics
├── models/                     # Saved scaler (.pkl), LR (.pkl), RF (.pkl), LSTM (.keras) files
│
├── api/
│   ├── __init__.py
│   └── coingecko_api.py        # CoinGecko REST wrapper, Caching, and Simulation Failover
│
├── ml/
│   ├── __init__.py
│   ├── preprocess.py           # Indicators calculations, MinMax Scaling, and Sequence Windows
│   ├── lstm_model.py           # Keras LSTM fitting, EarlyStopping, and metric evaluations
│   ├── regression_model.py     # Linear Regression & Random Forest fitting and metrics
│   └── predict.py              # Rolling multi-step forecasting engine
│
└── templates/
    └── index.html              # Responsive Glassmorphic Dashboard Layout
```

---

## ⚙️ Local Setup and Installation

### 1. Prerequisites
Ensure you have **Python 3.10+** (Python 3.13.5 is fully tested) installed on your system.

### 2. Clone and Install Dependencies
```bash
# Navigate to the workspace
cd "crypto-forecasting-platform"

# (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### 3. Initialize & Pre-train Models
Before booting the server, run the master script to download historical datasets, fit initial models, and serialize assets for Bitcoin, Ethereum, Solana, and Dogecoin:
```bash
python pretrain.py
```
*This script will train all models in under a minute and save the weights/metrics inside the `/models` and `/data` folders.*

### 4. Boot the Web Server
Launch the Flask development server:
```bash
python app.py
```
Open your browser and navigate to **`http://localhost:5000`** to view the live dashboard!

---

## 📡 REST API Documentation

### `GET /api/coins`
Returns a list of supported cryptocurrencies on the platform dashboard.
```json
[
  {"id": "bitcoin", "name": "Bitcoin", "symbol": "BTC", "color": "#f7931a"},
  {"id": "ethereum", "name": "Ethereum", "symbol": "ETH", "color": "#627eea"}
]
```

### `GET /api/market/<coin_id>`
Retrieves real-time rates, percentage changes, volume, market cap, and images for an asset.
```json
{
  "id": "bitcoin",
  "name": "Bitcoin",
  "symbol": "BTC",
  "live_price_usd": 68500.0,
  "market_cap_usd": 1300000000000.0,
  "volume_24h_usd": 25000000000.0,
  "change_24h_percent": 2.5,
  "image": "https://assets.coingecko.com/coins/images/1/large/bitcoin.png"
}
```

### `GET /api/historical/<coin_id>`
Retrieves historical close arrays, moving averages, RSI, and MACD listings.
*   **Query Parameters:** `days` (integer, default: 365)
```json
{
  "coin_id": "bitcoin",
  "dates": ["2026-05-23", "2026-05-24"],
  "prices": [67800.0, 68500.0],
  "sma_20": [66500.0, 66800.0],
  "rsi_14": [54.2, 56.8]
}
```

### `GET /api/forecast/<coin_id>`
Generates a rolling 30-day price forecast for all three ML models and loads pre-calculated testing metrics.
```json
{
  "coin_id": "bitcoin",
  "forecast": {
    "dates": ["2026-05-26", "2026-05-27"],
    "lstm": { "1_day": 68900.0, "7_day": [68900.0, 69200.0], "30_day": [...] }
  },
  "metrics": {
    "lstm": { "rmse": 0.0241, "mae": 0.0182, "mape": 2.14, "r2": 0.962 }
  }
}
```

### `POST /api/train/<coin_id>`
Triggers non-blocking background model retraining.
```json
{
  "coin_id": "bitcoin",
  "status": "training_started",
  "message": "Model training initiated for bitcoin in background."
}
```

---

## 🎨 Design & Theme Guidelines

CryptoVision implements modern web guidelines to achieve a **premium developer-portfolio feel**:
*   **Glassmorphism Layout:** Translucent cards with frosted border effects to support a clean, modern aesthetic.
*   **Vibrant Color Coding:** Neon cyan, neon purple, and emerald elements illuminate interactive panels against deep dark body backdrops.
*   **Smooth Micro-Transitions:** Hover states dynamically raise cards and buttons, trigger glow animations, and stagger load displays.

---

## 🌐 Preparing for Cloud Deployment

This platform is configured for instant cloud deployment:
1.  **Render / Railway:**
    *   Set the startup command to: `gunicorn app:app` (Gunicorn is already specified in `requirements.txt`).
    *   Ensure memory requirements are set to standard sizes (LSTM fitting is extremely lightweight on CPU, running comfortably in under 512MB RAM).
2.  **Hugging Face Spaces:**
    *   Select **Docker** space or **Streamlit/Gradio** (using Python SDK), or directly run Flask utilizing a Hugging Face Docker template.
