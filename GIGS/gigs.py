# ai_safe_trader_v18_rangetrading.py
# Gold Range Trading Bot (Optimized)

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
MODEL_FILE = "ai_v18_rangetrading_model.joblib"

# RANGE TRADING parameters
BASE_LOT_SIZE = 0.01
MIN_CONF = 0.60
SL_ATR_MULT = 3.0    # Wider SL for range trading
TP_ATR_MULT = 2.0    # Smaller TP for quick scalps
TRAIL_ATR = 1.0
SLEEP_MAIN = 2
COOLDOWN_AFTER_CLOSE = 8
MAX_OPEN_TRADES = 1

# Risk management
MAX_SPREAD_PIPS = 35.0
MAX_RISK_PER_TRADE = 0.003

# Model parameters
REQUIRED_FEATURES = ["returns", "atr", "macd", "rsi", "in_range", "bb_position"]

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
        logging.FileHandler('gold_bot_rangetrading.log'),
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
    """Enhanced indicators for range detection"""
    if df.empty or len(df) < 50:
        return df

    df = df.copy()
    
    # ATR for volatility
    df['range'] = df['high'] - df['low']
    df["atr"] = df['range'].rolling(14).mean()
    
    # Bollinger Bands for range detection
    df['sma_20'] = df['close'].rolling(20).mean()
    bb_std = df['close'].rolling(20).std()
    df['bb_upper'] = df['sma_20'] + (bb_std * 2)
    df['bb_lower'] = df['sma_20'] - (bb_std * 2)
    df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
    
    # EMAs and MACD
    df["ema_fast"] = df["close"].ewm(span=12).mean()
    df["ema_slow"] = df["close"].ewm(span=26).mean()
    df["macd"] = df["ema_fast"] - df["ema_slow"]

    # RSI for momentum
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))
    
    # Price position in range (50-period range)
    df['range_high'] = df['high'].rolling(50).max()
    df['range_low'] = df['low'].rolling(50).min()
    df['in_range'] = (df['close'] - df['range_low']) / (df['range_high'] - df['range_low'])
    
    df["returns"] = df["close"].pct_change()
    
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
        
    # Check trading hours
    current_hour = datetime.now().hour
    if current_hour in [0, 1, 2, 23]:
        return False
        
    return True

def calculate_position_size(balance, atr, spread):
    """Dynamic position sizing"""
    if atr <= 0 or balance <= 0:
        return BASE_LOT_SIZE
        
    risk_per_trade = balance * MAX_RISK_PER_TRADE
    spread_cost = spread * 0.01
    adjusted_risk = max(0.001, risk_per_trade - spread_cost)
    lot_size = adjusted_risk / (atr * 0.1)
    
    return max(BASE_LOT_SIZE, min(lot_size, 0.02))

# ---- Model Management ----
def create_balanced_target(df, prediction_bars=3):
    """Create target variable for range trading"""
    # Calculate future price position in range
    future_price = df["close"].shift(-prediction_bars)
    future_range_pos = (future_price - df['range_low']) / (df['range_high'] - df['range_low'])
    current_range_pos = df['in_range']
    
    # Target: 1 if moving toward range extremes profitably, 0 otherwise
    price_change = (future_price - df["close"]) / df["close"]
    
    # Buy signals: in lower 30% of range and price goes up
    buy_condition = (current_range_pos < 0.3) & (price_change > 0.001)
    # Sell signals: in upper 30% of range and price goes down  
    sell_condition = (current_range_pos > 0.7) & (price_change < -0.001)
    
    y = np.where(buy_condition, 1, np.where(sell_condition, 0, -1))
    
    # Filter out -1 (no trade signals)
    binary_mask = y != -1
    y_binary = y[binary_mask]
    
    return y_binary, df.iloc[binary_mask]

def train_model():
    """Train model with range trading features"""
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
    
    # Manual balancing if needed
    from sklearn.utils import resample
    class_counts = pd.Series(y).value_counts()
    logging.info(f"Class distribution: {class_counts.to_dict()}")
    
    if len(class_counts) == 2 and abs(class_counts[0] - class_counts[1]) > len(X) * 0.3:
        X_0 = X[y == 0]
        X_1 = X[y == 1]
        y_0 = y[y == 0]
        y_1 = y[y == 1]
        
        n_samples = min(len(X_0), len(X_1))
        if n_samples >= 50:
            X_0_balanced = resample(X_0, n_samples=n_samples, random_state=42)
            X_1_balanced = resample(X_1, n_samples=n_samples, random_state=42)
            y_0_balanced = resample(y_0, n_samples=n_samples, random_state=42)
            y_1_balanced = resample(y_1, n_samples=n_samples, random_state=42)
            
            X = pd.concat([X_0_balanced, X_1_balanced])
            y = np.concatenate([y_0_balanced, y_1_balanced])
            logging.info(f"After balancing: {pd.Series(y).value_counts().to_dict()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=8,
        min_samples_split=15,
        min_samples_leaf=8,
        class_weight='balanced',
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    train_score = model.score(X_train_scaled, y_train)
    test_score = model.score(X_test_scaled, y_test)
    
    logging.info(f"Model trained - Train accuracy: {train_score:.4f}, Test accuracy: {test_score:.4f}")
    logging.info(f"Feature importance: {dict(zip(REQUIRED_FEATURES, model.feature_importances_.round(4)))}")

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
        "magic": 20251013,
        "comment": "GoldBot_range",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC
    }
    return mt5.order_send(req)

def set_sl_tp(ticket, sl, tp):
    """Set stop loss and take profit with validation"""
    req = {
        "action": mt5.TRADE_ACTION_SLTP,
        "position": ticket,
        "symbol": SYMBOL,
        "sl": sl,
        "tp": tp
    }
    return mt5.order_send(req)

def get_range_based_signal(df):
    """Generate additional range-based signal for confirmation"""
    current_close = df['close'].iloc[-1]
    current_rsi = df['rsi'].iloc[-1]
    in_range = df['in_range'].iloc[-1]
    bb_position = df['bb_position'].iloc[-1]
    
    # Range trading logic
    range_signal = "HOLD"
    range_confidence = 0.5
    
    # Buy conditions: oversold in lower range
    if (in_range < 0.3 or bb_position < 0.2) and current_rsi < 35:
        range_signal = "BUY"
        range_confidence = 0.6 + (0.3 - in_range) * 0.5
    # Sell conditions: overbought in upper range
    elif (in_range > 0.7 or bb_position > 0.8) and current_rsi > 65:
        range_signal = "SELL"
        range_confidence = 0.6 + (in_range - 0.7) * 0.5
    
    return range_signal, range_confidence

# ---- Main Loop ----
logging.info("GoldBot Range Trading Version Started")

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
        in_range = df['in_range'].iloc[-1]
        bb_position = df['bb_position'].iloc[-1]

        # Build live feature vector
        try:
            X_live = df[feature_names].iloc[-1:].copy()
        except Exception as e:
            logging.error(f"Feature selection error: {e}. Retraining model.")
            model, scaler, feature_names = train_model()
            continue

        if X_live.isna().any().any():
            logging.warning("NaN values in features, skipping prediction")
            time.sleep(SLEEP_MAIN)
            continue

        Xs = scaler.transform(X_live)
        
        # Get model prediction
        try:
            probs = model.predict_proba(Xs)[0]
        except Exception as e:
            logging.error(f"Prediction error: {e}. Retraining model.")
            model, scaler, feature_names = train_model()
            continue

        # Get model signal
        if len(model.classes_) == 2:
            if model.classes_[0] == 0 and model.classes_[1] == 1:
                model_buy_prob = probs[1]
                model_sell_prob = probs[0]
            else:
                model_buy_prob = probs[0] if model.classes_[0] == 1 else probs[1]
                model_sell_prob = probs[1] if model.classes_[1] == 0 else probs[0]
        else:
            logging.error(f"Unexpected classes: {model.classes_}, retraining.")
            model, scaler, feature_names = train_model()
            continue

        model_signal = "BUY" if model_buy_prob > model_sell_prob else "SELL"
        model_conf = max(model_buy_prob, model_sell_prob)

        # Get range-based signal
        range_signal, range_conf = get_range_based_signal(df)
        
        # Combine signals
        final_signal = model_signal
        final_conf = model_conf
        
        # Boost confidence if both signals agree
        if range_signal == model_signal and range_signal != "HOLD":
            final_conf = min(0.95, (model_conf + range_conf) / 2 + 0.1)
            logging.info(f"Signal confirmed by range analysis! Confidence boosted to {final_conf:.3f}")
        elif range_signal != "HOLD" and range_signal != model_signal:
            # Conflicting signals - reduce confidence
            final_conf = max(0.4, model_conf * 0.7)
            logging.info(f"Conflicting signals: model={model_signal}, range={range_signal}. Confidence reduced to {final_conf:.3f}")

        logging.info(f"Final Signal: {final_signal}, Conf: {final_conf:.3f}, ATR: {atr:.2f}, Range: {in_range:.2f}, BB: {bb_position:.2f}, Spread: {current_spread:.1f}")

        # Entry logic
        if final_conf >= MIN_CONF:
            time_since_last = (datetime.now() - last_close_time).total_seconds()
            if time_since_last >= COOLDOWN_AFTER_CLOSE:
                open_pos = mt5.positions_get(symbol=SYMBOL)
                if not open_pos or len(open_pos) < MAX_OPEN_TRADES:
                    # Profitability check
                    expected_profit = TP_ATR_MULT * atr
                    spread_cost = current_spread * 0.01
                    
                    if expected_profit > spread_cost * 1.5:
                        current_balance = mt5.account_info().balance
                        dynamic_lot_size = calculate_position_size(current_balance, atr, current_spread)
                        
                        res = send_order(final_signal, dynamic_lot_size)
                        if res and hasattr(res, "retcode") and res.retcode == mt5.TRADE_RETCODE_DONE:
                            time.sleep(1)
                            pos = mt5.positions_get(symbol=SYMBOL)
                            if pos:
                                p = max(pos, key=lambda q: q.ticket)
                                ticket = p.ticket
                                entry_price = p.price_open
                                if final_signal == "BUY":
                                    sl = entry_price - SL_ATR_MULT * atr
                                    tp = entry_price + TP_ATR_MULT * atr
                                else:
                                    sl = entry_price + SL_ATR_MULT * atr
                                    tp = entry_price - TP_ATR_MULT * atr
                                set_sl_tp(ticket, sl, tp)
                                logging.info(f"{final_signal} order placed (conf={final_conf:.2f}, lot={dynamic_lot_size:.3f})")
                                logging.info(f"Entry: {entry_price:.2f}, SL: {sl:.2f}, TP: {tp:.2f}")
                    else:
                        logging.info(f"Skip: Profit {expected_profit:.2f} < 1.5x spread {spread_cost:.2f}")

        # Manage open trades
        positions = mt5.positions_get(symbol=SYMBOL)
        if positions:
            tick = mt5.symbol_info_tick(SYMBOL)
            for p in positions:
                profit = p.profit

                # Auto-close with range-based logic
                current_in_range = df['in_range'].iloc[-1]
                profit_threshold = 1.00
                
                # Close early if price reaches opposite range extreme
                if p.type == mt5.ORDER_TYPE_BUY and current_in_range > 0.8 and profit > 0.50:
                    profit_threshold = 0.50
                elif p.type == mt5.ORDER_TYPE_SELL and current_in_range < 0.2 and profit > 0.50:
                    profit_threshold = 0.50
                
                if profit > profit_threshold:
                    close_req = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": SYMBOL,
                        "volume": p.volume,
                        "type": mt5.ORDER_TYPE_SELL if p.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY,
                        "position": p.ticket,
                        "price": tick.ask if p.type == mt5.ORDER_TYPE_BUY else tick.bid,
                        "deviation": 50,
                        "magic": 20251013,
                        "comment": "RangeClose",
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
logging.info("GoldBot Range Trading stopped")