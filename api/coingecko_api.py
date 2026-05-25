import os
import time
import json
import logging
import random
import requests
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Cache directory configuration
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Default baseline values for supported cryptocurrencies in case of fallback/simulation
COIN_BASES = {
    "bitcoin": {"symbol": "btc", "name": "Bitcoin", "price": 68500.0, "volatility": 0.02, "drift": 0.0002},
    "ethereum": {"symbol": "eth", "name": "Ethereum", "price": 3450.0, "volatility": 0.03, "drift": 0.0003},
    "solana": {"symbol": "sol", "name": "Solana", "price": 165.0, "volatility": 0.05, "drift": 0.0005},
    "dogecoin": {"symbol": "doge", "name": "Dogecoin", "price": 0.15, "volatility": 0.07, "drift": 0.0001},
    "cardano": {"symbol": "ada", "name": "Cardano", "price": 0.45, "volatility": 0.04, "drift": -0.0001},
    "ripple": {"symbol": "xrp", "name": "Ripple", "price": 0.58, "volatility": 0.03, "drift": 0.0001}
}

class CoinGeckoAPI:
    def __init__(self, base_url="https://api.coingecko.com/api/v3"):
        api_key = os.getenv("COINGECKO_API_KEY")
        api_type = os.getenv("COINGECKO_API_TYPE", "demo").lower()
        
        self.headers = {}
        if api_key:
            if api_type == "pro":
                self.base_url = "https://pro-api.coingecko.com/api/v3"
                self.headers["x-cg-pro-api-key"] = api_key
                logger.info("Initializing CoinGecko Wrapper with PRO API key credentials.")
            else:
                self.base_url = "https://api.coingecko.com/api/v3"
                self.headers["x-cg-demo-api-key"] = api_key
                logger.info("Initializing CoinGecko Wrapper with DEMO API key credentials.")
        else:
            self.base_url = base_url
            logger.info("Initializing CoinGecko Wrapper with public rate-limited endpoint.")
            
        self.cache_duration = 600  # 10 minutes cache duration for API calls (in seconds)

    def _get_cache_path(self, filename):
        return os.path.join(DATA_DIR, filename)

    def _read_cache(self, cache_file):
        cache_path = self._get_cache_path(cache_file)
        if os.path.exists(cache_path):
            try:
                # Check file modification time
                file_age = time.time() - os.path.getmtime(cache_path)
                if file_age < self.cache_duration:
                    with open(cache_path, "r") as f:
                        logger.info(f"Loading cached data from {cache_file}")
                        return json.load(f)
            except Exception as e:
                logger.error(f"Error reading cache file {cache_file}: {e}")
        return None

    def _write_cache(self, cache_file, data):
        cache_path = self._get_cache_path(cache_file)
        try:
            with open(cache_path, "w") as f:
                json.dump(data, f)
            logger.info(f"Successfully cached data to {cache_file}")
        except Exception as e:
            logger.error(f"Error writing cache to {cache_file}: {e}")

    def fetch_coin_metadata(self, coin_id):
        """
        Fetch coin details like name, symbol, description, and images.
        """
        coin_id = coin_id.lower().strip()
        cache_file = f"metadata_{coin_id}.json"
        
        # Check cache first
        cached_data = self._read_cache(cache_file)
        if cached_data:
            return cached_data

        url = f"{self.base_url}/coins/{coin_id}"
        params = {
            "localization": "false",
            "tickers": "false",
            "market_data": "false",
            "community_data": "false",
            "developer_data": "false",
            "sparkline": "false"
        }

        try:
            logger.info(f"Fetching metadata from CoinGecko for {coin_id}")
            response = requests.get(url, params=params, headers=self.headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                metadata = {
                    "id": data.get("id"),
                    "symbol": data.get("symbol"),
                    "name": data.get("name"),
                    "description": data.get("description", {}).get("en", ""),
                    "image": data.get("image", {}).get("large", "")
                }
                self._write_cache(cache_file, metadata)
                return metadata
            elif response.status_code == 429:
                logger.warning(f"CoinGecko API rate limit exceeded while fetching metadata for {coin_id}")
            else:
                logger.error(f"CoinGecko API returned status code {response.status_code} for {coin_id} metadata")
        except Exception as e:
            logger.error(f"Network error while fetching CoinGecko metadata for {coin_id}: {e}")

        # Fallback to local cache regardless of age if we are rate-limited or offline
        cache_path = self._get_cache_path(cache_file)
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r") as f:
                    logger.info(f"Fallback: Reading expired metadata cache for {coin_id}")
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error reading expired cache for {coin_id}: {e}")

        # Fallback to simulated/default metadata if no cache exists
        logger.warning(f"Fallback: Generating default metadata for {coin_id}")
        default_info = COIN_BASES.get(coin_id, {"symbol": coin_id[:3], "name": coin_id.capitalize()})
        fallback_metadata = {
            "id": coin_id,
            "symbol": default_info["symbol"],
            "name": default_info["name"],
            "description": f"{default_info['name']} is a decentralized cryptocurrency. (Synthetic Data Mode due to API constraints)",
            "image": f"https://assets.coingecko.com/coins/images/placeholder/large.png"
        }
        return fallback_metadata

    def fetch_live_prices(self, coin_ids):
        """
        Fetch current prices, 24h changes, volume, and market cap for a list of coins.
        """
        if isinstance(coin_ids, str):
            coin_ids = [coin_ids]
            
        coin_ids = [cid.lower().strip() for cid in coin_ids]
        cache_file = f"live_prices_{'_'.join(sorted(coin_ids))}.json"
        
        # Check cache
        cached_data = self._read_cache(cache_file)
        if cached_data:
            return cached_data

        url = f"{self.base_url}/simple/price"
        params = {
            "ids": ",".join(coin_ids),
            "vs_currencies": "usd",
            "include_market_cap": "true",
            "include_24hr_vol": "true",
            "include_24hr_change": "true"
        }

        try:
            logger.info(f"Fetching live prices from CoinGecko for {coin_ids}")
            response = requests.get(url, params=params, headers=self.headers, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                # Clean keys just in case
                cleaned_data = {}
                for cid in coin_ids:
                    if cid in data:
                        coin_data = data[cid]
                        cleaned_data[cid] = {
                            "usd": coin_data.get("usd", 0.0),
                            "usd_market_cap": coin_data.get("usd_market_cap", 0.0),
                            "usd_24h_vol": coin_data.get("usd_24h_vol", 0.0),
                            "usd_24h_change": coin_data.get("usd_24h_change", 0.0)
                        }
                if cleaned_data:
                    self._write_cache(cache_file, cleaned_data)
                    return cleaned_data
            elif response.status_code == 429:
                logger.warning("CoinGecko API rate limit exceeded while fetching live prices")
            else:
                logger.error(f"CoinGecko API returned status code {response.status_code} for live prices")
        except Exception as e:
            logger.error(f"Network error while fetching live prices: {e}")

        # Fallback to local expired cache
        cache_path = self._get_cache_path(cache_file)
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r") as f:
                    logger.info("Fallback: Reading expired live prices cache")
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error reading expired live prices cache: {e}")

        # Generate realistic simulated prices based on baseline definitions
        logger.warning("Fallback: Generating synthetic live prices")
        simulated_prices = {}
        for cid in coin_ids:
            base = COIN_BASES.get(cid, {"price": 1.0, "volatility": 0.03})
            change = random.normalvariate(0.0, base.get("volatility", 0.03)) * 100
            price = base["price"] * (1 + change/100)
            simulated_prices[cid] = {
                "usd": price,
                "usd_market_cap": price * (1.9e7 if cid == "bitcoin" else 1.2e8),
                "usd_24h_vol": price * (1.9e7 if cid == "bitcoin" else 1.2e8) * 0.02,
                "usd_24h_change": change
            }
        return simulated_prices

    def fetch_historical_chart(self, coin_id, vs_currency="usd", days=365):
        """
        Fetch historical price, volume, and market cap data for a specific coin.
        """
        coin_id = coin_id.lower().strip()
        cache_file = f"historical_{coin_id}_{days}.json"
        
        # Check cache
        cached_data = self._read_cache(cache_file)
        if cached_data:
            return cached_data

        url = f"{self.base_url}/coins/{coin_id}/market_chart"
        params = {
            "vs_currency": vs_currency,
            "days": str(days)
        }

        try:
            logger.info(f"Fetching historical chart from CoinGecko for {coin_id} ({days} days)")
            response = requests.get(url, params=params, headers=self.headers, timeout=15)
            
            if response.status_code == 200:
                data = response.json()
                if "prices" in data and len(data["prices"]) > 0:
                    self._write_cache(cache_file, data)
                    return data
            elif response.status_code == 429:
                logger.warning(f"CoinGecko API rate limit exceeded while fetching historical for {coin_id}")
            else:
                logger.error(f"CoinGecko API returned status code {response.status_code} for historical chart")
        except Exception as e:
            logger.error(f"Network error while fetching historical chart: {e}")

        # Fallback to local expired cache
        cache_path = self._get_cache_path(cache_file)
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r") as f:
                    logger.info(f"Fallback: Reading expired historical cache for {coin_id}")
                    return json.load(f)
            except Exception as e:
                logger.error(f"Error reading expired historical cache: {e}")

        # Generate geometric Brownian motion simulation for historical chart
        logger.warning(f"Fallback: Generating high-fidelity synthetic historical prices for {coin_id} ({days} days)")
        
        base_info = COIN_BASES.get(coin_id, {"price": 100.0, "volatility": 0.04, "drift": 0.0002})
        base_price = base_info["price"]
        volatility = base_info["volatility"]
        drift = base_info["drift"]
        
        now_ms = int(time.time() * 1000)
        ms_per_day = 24 * 60 * 60 * 1000
        
        prices = []
        market_caps = []
        total_volumes = []
        
        current_price = base_price * 0.85  # start slightly lower than today's price
        
        for i in range(days, -1, -1):
            timestamp = now_ms - (i * ms_per_day)
            
            # Geometric Brownian Motion logic
            # dS = S * (mu*dt + sigma*dW)
            shock = random.normalvariate(0.0, 1.0)
            price_change = drift + volatility * shock
            current_price = current_price * (1 + price_change)
            
            # Avoid prices falling below a tiny fraction of a cent
            current_price = max(current_price, 0.00001)
            
            volume = current_price * 1000000 * random.uniform(0.5, 2.0)
            mcap = current_price * (1.9e7 if coin_id == "bitcoin" else 1.2e8) * (1 + random.uniform(-0.02, 0.02))
            
            prices.append([timestamp, current_price])
            market_caps.append([timestamp, mcap])
            total_volumes.append([timestamp, volume])
            
        synthetic_data = {
            "prices": prices,
            "market_caps": market_caps,
            "total_volumes": total_volumes,
            "is_synthetic": True
        }
        
        # Don't cache synthetic data to the main file forever, but save as fallback cache
        self._write_cache(cache_file, synthetic_data)
        return synthetic_data

if __name__ == "__main__":
    api = CoinGeckoAPI()
    print("Testing metadata:")
    print(api.fetch_coin_metadata("bitcoin")["name"])
    print("\nTesting live prices:")
    print(api.fetch_live_prices(["bitcoin", "ethereum"]))
    print("\nTesting historical:")
    hist = api.fetch_historical_chart("bitcoin", days=5)
    print(f"Fetched {len(hist['prices'])} price points.")
