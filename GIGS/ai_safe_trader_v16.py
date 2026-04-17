# ai_safe_trader_v17_final.py
# Gold Scalping Bot (Final Balanced Version)

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import joblib, os, time, logging
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ---- CONFIG ----
SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M1
MODEL_FILE = "ai_v17_final_model.joblib"

# Trading parameters
BASE_LOT_SIZE = 0.01
MIN_CONF = 0.70  # Lower threshold to catch more signals
SL_ATR_MULT = 1.5
TP_ATR_MULT = 2.0
TRAIL_ATR = 0.8
SLEEP_MAIN = 2
COOLDOWN_AFTER_CLOSE = 8
MAX_OPEN_TRADES = 2

# Spread management - adjusted for current market reality
MAX_SPREAD_PIPS = 40.0  # Realistic for current Gold spreads

# Risk management
MAX_RISK_PER_TRADE = 0.003  # More conservative

# Model parameters
REQUIRED_FEATURES = ["returns", "atr", "macd", "rsi"]

# ---- INIT ----
if not mt5.initialize():
    print("MT5 init failed:", mt5.last_error())
    raise SystemExit

acct = mt5.account_info()
print(f"Connected to MT5. Account: {acct.login}, Balance: {acct.balance:.2f}")

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('gold_bot_final.log'),
        logging.StreamHandler()
    ]
)

# Global variables
last_close_time = datetime.now() - timedelta(seconds=COOLDOWN_AFTER_CLOSE)
trade_count = 0
total_profit = 0.0

# ---- Utility Functions ----
def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def fetch_rates(n=500):
    """Fetch market data from MT5"""
    data = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, n)
    if data is None or len(data) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df

def enhanced_indicators(df):
    """Calculate technical indicators - SIMPLIFIED VERSION"""
    if df.empty or len(df) < 20:
        return df

    df = df.copy()
    
    # Simple ATR calculation
    df['range'] = df['high'] - df['low']
    df["atr"] = df['range'].rolling(14).mean()
    
    # EMAs and MACD
    df["ema_fast"] = df["close"].ewm(span=12).mean()
    df["ema_slow"] = df["close"].ewm(span=26).mean()
    df["macd"] = df["ema_fast"] - df["ema_slow"]

    # RSI - simple calculation
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))
    
    df["returns"] = df["close"].pct_change()
    
    # Fill NaN values
    df = df.ffill().bfill()
    return df

def get_current_spread():
    """Get current spread in pips"""
    symbol_info = mt5.symbol_info(SYMBOL)
    if symbol_info and symbol_info.point > 0:
        return (symbol_info.ask - symbol_info.bid) / symbol_info.point
    return 999

def check_market_conditions():
    """Check if market conditions are suitable for trading"""
    spread = get_current_spread()
    
    if spread > MAX_SPREAD_PIPS:
        logging.info(f"Spread too wide: {spread:.1f} pips")
        return False
        
    # More permissive trading hours
    current_hour = datetime.now().hour
    current_minute = datetime.now().minute
    
    # Only avoid very dead hours
    if current_hour in [0, 1, 23]:
        return False
        
    return True

# ---- Model Management ----
def create_balanced_target(df, prediction_bars=3):
    """
    Create PROPERLY balanced target variable
    Uses both upward and downward movements
    """
    # Calculate future price change
    future_price = df["close"].shift(-prediction_bars)
    price_change_pct = (future_price - df["close"]) / df["close"]
    
    # Use percentiles to ensure balanced classes
    upper_threshold = price_change_pct.quantile(0.6)  # Top 40% are BUY
    lower_threshold = price_change_pct.quantile(0.4)  # Bottom 40% are SELL
    
    # Create ternary target: 1=BUY, 0=HOLD, -1=SELL
    y = np.where(price_change_pct > upper_threshold, 1, 
                np.where(price_change_pct < lower_threshold, -1, 0))
    
    # Convert to binary: 1=BUY, 0=SELL (excluding HOLD)
    binary_mask = y != 0
    y_binary = (y[binary_mask] == 1).astype(int)
    
    return y_binary, df.iloc[binary_mask]

def train_model():
    """Train new model with PROPERLY balanced target"""
    df = fetch_rates(1000)
    if df.empty or len(df) < 200:
        raise RuntimeError("Not enough data to train model")

    df = enhanced_indicators(df)
    if len(df) < 150:
        raise RuntimeError("Not enough data after indicator calculation")

    # Create balanced target
    y, df_filtered = create_balanced_target(df, prediction_bars=3)
    X = df_filtered[REQUIRED_FEATURES].copy()
    
    if len(X) < 100:
        raise RuntimeError("Not enough valid samples after balancing")
    
    # Check class distribution
    class_counts = pd.Series(y).value_counts()
    logging.info(f"Class distribution: {class_counts.to_dict()}")
    
    # If still imbalanced, use manual balancing
    if abs(class_counts.get(1, 0) - class_counts.get(0, 0)) > len(X) * 0.3:
        logging.warning("Significant class imbalance detected, using manual balancing")
        
        # Manual balancing by sampling
        from sklearn.utils import resample
        X_0 = X[y == 0]
        X_1 = X[y == 1]
        y_0 = y[y == 0]
        y_1 = y[y == 1]
        
        # Balance classes
        n_samples = min(len(X_0), len(X_1))
        if n_samples < 50:
            raise RuntimeError("Not enough samples in minority class")
            
        X_0_balanced = resample(X_0, n_samples=n_samples, random_state=42)
        X_1_balanced = resample(X_1, n_samples=n_samples, random_state=42)
        y_0_balanced = resample(y_0, n_samples=n_samples, random_state=42)
        y_1_balanced = resample(y_1, n_samples=n_samples, random_state=42)
        
        X = pd.concat([X_0_balanced, X_1_balanced])
        y = np.concatenate([y_0_balanced, y_1_balanced])
        
        logging.info(f"After manual balancing: {pd.Series(y).value_counts().to_dict()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Simple model with strong regularization
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=6,
        min_samples_split=20,
        min_samples_leaf=10,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    
    logging.info(f"Model trained - Train accuracy: {train_score:.4f}, Test accuracy: {test_score:.4f}")
    logging.info(f"Classes in model: {model.classes_}")

    # Save model
    joblib.dump({"model": model, "scaler": scaler, "feature_names": REQUIRED_FEATURES}, MODEL_FILE)
    return model, scaler, REQUIRED_FEATURES

def load_model():
    """Load existing model or train new one"""
    if os.path.exists(MODEL_FILE):
        try:
            d = joblib.load(MODEL_FILE)
            feature_names = d.get("feature_names", [])
            if feature_names != REQUIRED_FEATURES:
                logging.info("Saved model features mismatch. Retraining.")
                return train_model()
            return d["model"], d["scaler"], feature_names
        except Exception as e:
            logging.error(f"Error loading model ({e}), retraining.")
            return train_model()
    else:
        logging.info("No model found, training new model")
        return train_model()

# Load initial model
model, scaler, feature_names = load_model()

# ---- Trading Functions ----
def send_order(signal, lot_size=BASE_LOT_SIZE):
    """Send trade order"""
    tick = mt5.symbol_info_tick(SYMBOL)
    if not tick:
        return None
    price = tick.ask if signal == "BUY" else tick.bid
    order_type = mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": lot_size,
        "type": order_type,
        "price": price,
        "deviation": 50,
        "magic": 20251012,
        "comment": "GoldBot_final",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC
    }
    return mt5.order_send(req)

def set_sl_tp(ticket, sl, tp):
    """Set stop loss and take profit"""
    req = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol": SYMBOL,
        "sl": sl,
        "tp": tp
    }
    return mt5.order_send(req)

# ---- Main Loop ----
logging.info("GoldBot Final Balanced Version Started")

while True:
    try:
        # Check market conditions
        current_spread = get_current_spread()
        
        if not check_market_conditions():
            time.sleep(SLEEP_MAIN)
            continue

        # Fetch and prepare data
        df = fetch_rates(400)
        if df.empty:
            logging.warning("No data received, waiting...")
            time.sleep(SLEEP_MAIN)
            continue

        df = enhanced_indicators(df)
        if df.empty or len(df) < 50:
            logging.warning("Not enough data after indicators, waiting...")
            time.sleep(SLEEP_MAIN)
            continue

        atr = df["atr"].iloc[-1]
        current_spread = get_current_spread()

        # Build live feature vector
        try:
            X_live = df[feature_names].iloc[-1:].copy()
        except Exception as e:
            logging.error(f"Feature selection error: {e}. Retraining model.")
            model, scaler, feature_names = train_model()
            continue

        # Check for NaN values
        if X_live.isna().any().any():
            logging.warning("NaN values in features, skipping prediction")
            time.sleep(SLEEP_MAIN)
            continue

        Xs = scaler.transform(X_live)
        
        # Get prediction probabilities
        try:
            probs = model.predict_proba(Xs)[0]
        except Exception as e:
            logging.error(f"Prediction error: {e}. Retraining model.")
            model, scaler, feature_names = train_model()
            continue

        # Get signal and confidence - ROBUST VERSION
        if len(model.classes_) == 2:
            # Standard binary classification
            if model.classes_[0] == 0 and model.classes_[1] == 1:
                buy_prob = probs[1]  # class 1 is BUY
                sell_prob = probs[0]  # class 0 is SELL
            else:
                # Fallback: assume first class is SELL, second is BUY
                buy_prob = probs[0] if model.classes_[0] == 1 else probs[1]
                sell_prob = probs[1] if model.classes_[1] == 0 else probs[0]
        else:
            logging.error(f"Unexpected number of classes: {model.classes_}, retraining model.")
            model, scaler, feature_names = train_model()
            continue

        signal = "BUY" if buy_prob > sell_prob else "SELL"
        conf = max(buy_prob, sell_prob)

        logging.info(f"Signal: {signal}, Conf: {conf:.3f}, ATR: {atr:.2f}, Spread: {current_spread:.1f}")

        # Entry logic with spread consideration
        if conf >= MIN_CONF:
            time_since_last = (datetime.now() - last_close_time).total_seconds()
            if time_since_last >= COOLDOWN_AFTER_CLOSE:
                open_pos = mt5.positions_get(symbol=SYMBOL)
                if not open_pos or len(open_pos) < MAX_OPEN_TRADES:
                    # Simple profitability check
                    expected_profit = TP_ATR_MULT * atr
                    spread_cost = current_spread * 0.01
                    
                    if expected_profit > spread_cost * 1.2:
                        res = send_order(signal)
                        if res and hasattr(res, "retcode") and res.retcode == mt5.TRADE_RETCODE_DONE:
                            time.sleep(1)
                            pos = mt5.positions_get(symbol=SYMBOL)
                            if pos:
                                p = max(pos, key=lambda q: q.ticket)
                                ticket = p.ticket
                                entry_price = p.price_open
                                if signal == "BUY":
                                    sl = entry_price - SL_ATR_MULT * atr
                                    tp = entry_price + TP_ATR_MULT * atr
                                else:
                                    sl = entry_price + SL_ATR_MULT * atr
                                    tp = entry_price - TP_ATR_MULT * atr
                                set_sl_tp(ticket, sl, tp)
                                logging.info(f"{signal} order placed (conf={conf:.2f})")
                                logging.info(f"Entry: {entry_price:.2f}, SL: {sl:.2f}, TP: {tp:.2f}")
                    else:
                        logging.info(f"Skip: Profit {expected_profit:.2f} < 1.2x spread {spread_cost:.2f}")

        # Manage open trades
        positions = mt5.positions_get(symbol=SYMBOL)
        if positions:
            tick = mt5.symbol_info_tick(SYMBOL)
            for p in positions:
                profit = p.profit

                # Auto-close with reasonable threshold
                if profit > 1.00:
                    close_req = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": SYMBOL,
                        "volume": p.volume,
                        "type": mt5.ORDER_TYPE_SELL if p.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY,
                        "position": p.ticket,
                        "price": tick.ask if p.type == mt5.ORDER_TYPE_BUY else tick.bid,
                        "deviation": 50,
                        "magic": 20251012,
                        "comment": "AutoClose",
                        "type_time": mt5.ORDER_TIME_GTC,
                        "type_filling": mt5.ORDER_FILLING_IOC
                    }
                    result = mt5.order_send(close_req)
                    if result and hasattr(result, "retcode") and result.retcode == mt5.TRADE_RETCODE_DONE:
                        trade_count += 1
                        total_profit += profit
                        logging.info(f"Closed trade ticket={p.ticket} profit={profit:.2f}")
                        logging.info(f"Session: {trade_count} trades, Total Profit: {total_profit:.2f}")
                        last_close_time = datetime.now()

        time.sleep(SLEEP_MAIN)

    except KeyboardInterrupt:
        logging.info("Bot stopped by user")
        break
    except Exception as e:
        logging.error(f"Main loop exception: {e}")
        time.sleep(SLEEP_MAIN)

# Cleanup
mt5.shutdown()
logging.info("GoldBot Final stopped")