import subprocess
import time
import requests
import sys

def verify_full_stack():
    print("==================================================")
    print("      CryptoVision Integration Verification       ")
    print("==================================================")
    
    # Force output encoding to UTF-8 to assist Windows terminals if they support it, 
    # but we will also use safe ASCII text to be 100% robust.
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

    # 1. Start Flask app as a subprocess
    print("Starting Flask application server in background...")
    process = subprocess.Popen(
        [sys.executable, "app.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    # Allow server to boot up (takes ~25s due to TensorFlow import on Windows)
    time.sleep(30)
    
    base_url = "http://127.0.0.1:5000"
    success = True
    
    try:
        # Check endpoints
        endpoints = [
            ("/api/coins", "Supported coins listing"),
            ("/api/market/bitcoin", "Market live ticker & metadata"),
            ("/api/historical/bitcoin", "Historical price & indicators"),
            ("/api/forecast/bitcoin", "LSTM + Regression 30-day forecasts")
        ]
        
        for path, description in endpoints:
            url = f"{base_url}{path}"
            print(f"\nTesting {description} ({path})...")
            try:
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    print(f"  [SUCCESS]: Endpoint returned HTTP 200 OK")
                    data = response.json()
                    
                    if "error" in data:
                        print(f"  [FAILED]: Response contains error: {data['error']}")
                        success = False
                    else:
                        # Print compact summary of returned keys/values
                        if path == "/api/coins":
                            print(f"   Supported coins: {[c['id'] for c in data]}")
                        elif path == "/api/market/bitcoin":
                            print(f"   Live Price: ${data['live_price_usd']:.2f}, Symbol: {data['symbol']}")
                        elif path == "/api/historical/bitcoin":
                            print(f"   Historical dates count: {len(data['dates'])}")
                        elif path == "/api/forecast/bitcoin":
                            print(f"   Forecast items returned. Dates: {len(data['forecast']['dates'])}")
                            print(f"   LSTM 1-day prediction: ${data['forecast']['lstm']['1_day']:.2f}")
                            print(f"   LSTM RMSE metric: {data['metrics']['lstm']['rmse']:.4f}")
                else:
                    print(f"  [FAILED]: Endpoint returned status code {response.status_code}")
                    success = False
            except Exception as e:
                print(f"  [FAILED]: Network error hitting endpoint: {e}")
                success = False
                
    except Exception as e:
        print(f"An unexpected error occurred during verification: {e}")
        success = False
        
    finally:
        # Terminate backend process
        print("\nShutting down Flask application server...")
        process.terminate()
        try:
            process.wait(timeout=3)
            print("Server shut down successfully.")
        except subprocess.TimeoutExpired:
            process.kill()
            print("Server force-killed.")
            
    print("\n==================================================")
    if success:
        print("  INTEGRATION VERIFICATION COMPLETE: ALL SYSTEMS GO!")
    else:
        print("  INTEGRATION VERIFICATION FAILED: PLEASE CORRECT ERRORS.")
    print("==================================================")
    
    return success

if __name__ == "__main__":
    verify_full_stack()
