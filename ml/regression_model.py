import os
import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Directory configuration
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def train_evaluate_regression_models(X, y, coin_id, test_split=0.2):
    """
    Train and evaluate Linear Regression and Random Forest models on time-series sequences.
    Splits data chronologically (no shuffle) to avoid lookahead bias.
    """
    coin_id = coin_id.lower().strip()
    
    # Calculate split index for sequential split
    split_idx = int(len(X) * (1 - test_split))
    
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Check if we have sufficient data
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(f"Insufficient data to train regression models. Total samples: {len(X)}")

    # 1. Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    
    # Evaluate LR
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_preds))
    lr_mae = mean_absolute_error(y_test, lr_preds)
    lr_r2 = r2_score(y_test, lr_preds)
    lr_mape = np.mean(np.abs((y_test - lr_preds) / np.clip(np.abs(y_test), 1e-8, None))) * 100

    # 2. Random Forest Regressor
    # Using 100 estimators and max_depth=8 to prevent overfitting
    rf_model = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    
    # Evaluate RF
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_preds))
    rf_mae = mean_absolute_error(y_test, rf_preds)
    rf_r2 = r2_score(y_test, rf_preds)
    rf_mape = np.mean(np.abs((y_test - rf_preds) / np.clip(np.abs(y_test), 1e-8, None))) * 100

    # Save models
    lr_path = os.path.join(MODELS_DIR, f"regression_lr_{coin_id}.pkl")
    rf_path = os.path.join(MODELS_DIR, f"regression_rf_{coin_id}.pkl")
    
    joblib.dump(lr_model, lr_path)
    joblib.dump(rf_model, rf_path)
    
    metrics = {
        "linear_regression": {
            "rmse": float(lr_rmse),
            "mae": float(lr_mae),
            "r2": float(lr_r2),
            "mape": float(lr_mape)
        },
        "random_forest": {
            "rmse": float(rf_rmse),
            "mae": float(rf_mae),
            "r2": float(rf_r2),
            "mape": float(rf_mape)
        }
    }
    
    return metrics, lr_model, rf_model

def load_regression_models(coin_id):
    """
    Load saved Linear Regression and Random Forest models.
    """
    coin_id = coin_id.lower().strip()
    lr_path = os.path.join(MODELS_DIR, f"regression_lr_{coin_id}.pkl")
    rf_path = os.path.join(MODELS_DIR, f"regression_rf_{coin_id}.pkl")
    
    lr_model = joblib.load(lr_path) if os.path.exists(lr_path) else None
    rf_model = joblib.load(rf_path) if os.path.exists(rf_path) else None
    
    return lr_model, rf_model
