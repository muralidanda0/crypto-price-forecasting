import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Directory configuration
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

def train_evaluate_lstm_model(X, y, coin_id, test_split=0.2, epochs=25, batch_size=32):
    """
    Train and evaluate a Keras LSTM model on sequential time-series data.
    Reshapes data to 3D tensor: (samples, time_steps, features)
    """
    coin_id = coin_id.lower().strip()
    sequence_length = X.shape[1]
    
    # Reshape input to [samples, time_steps, features] (features = 1)
    X_reshaped = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    # Sequential train-test split
    split_idx = int(len(X_reshaped) * (1 - test_split))
    X_train, X_test = X_reshaped[:split_idx], X_reshaped[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError(f"Insufficient data to train LSTM model. Total samples: {len(X)}")

    # Define LSTM architecture
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
        Dropout(0.2),
        LSTM(50, return_sequences=False),
        Dropout(0.2),
        Dense(25, activation="relu"),
        Dense(1)
    ])
    
    model.compile(optimizer="adam", loss="mean_squared_error")
    
    # Early stopping to prevent overfitting and speed up execution
    early_stop = EarlyStopping(
        monitor="val_loss", 
        patience=5, 
        restore_best_weights=True,
        verbose=1
    )
    
    # Fit model
    history = model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[early_stop],
        verbose=1
    )
    
    # Predict on test set
    lstm_preds = model.predict(X_test)
    
    # Flatten predictions and targets
    y_test_flat = y_test.flatten()
    lstm_preds_flat = lstm_preds.flatten()
    
    # Calculate evaluation metrics (on normalized scale)
    lstm_rmse = np.sqrt(mean_squared_error(y_test_flat, lstm_preds_flat))
    lstm_mae = mean_absolute_error(y_test_flat, lstm_preds_flat)
    lstm_r2 = r2_score(y_test_flat, lstm_preds_flat)
    lstm_mape = np.mean(np.abs((y_test_flat - lstm_preds_flat) / np.clip(np.abs(y_test_flat), 1e-8, None))) * 100
    
    # Save model
    model_path = os.path.join(MODELS_DIR, f"lstm_{coin_id}.keras")
    model.save(model_path)
    
    metrics = {
        "lstm": {
            "rmse": float(lstm_rmse),
            "mae": float(lstm_mae),
            "r2": float(lstm_r2),
            "mape": float(lstm_mape)
        }
    }
    
    return metrics, model, history.history

def load_lstm_model(coin_id):
    """
    Load a pre-trained Keras LSTM model for a specific coin.
    """
    coin_id = coin_id.lower().strip()
    model_path = os.path.join(MODELS_DIR, f"lstm_{coin_id}.keras")
    if os.path.exists(model_path):
        # Disable compile during loading to avoid extra warnings
        return load_model(model_path, compile=False)
    return None
