# ai_safe_trader_v14_adjusted.py
# Gold Scalping Bot (Adjusted for High Spread Conditions)

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import joblib, os, time, logging
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ---- CONFIG ----
SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M15
MODEL_FILE = "ai_v14_adjusted_model.joblib"

# ADJUSTED parameters for high spread environment
BASE_LOT_SIZE = 0.01
MIN_CONF = 0.78  # Higher confidence threshold
SL_ATR_MULT = 2.0  # Wider SL for high spread
TP_ATR_MULT = 3.0  # Wider TP to overcome spread
TRAIL_ATR = 1.0
BREAKEVEN_ATR_MULT = 1.0
SLEEP_MAIN = 5  # Longer sleep to wait for better conditions
COOLDOWN_AFTER_CLOSE = 30
MAX_OPEN_TRADES = 1  # Only one trade at a time

# ADJUSTED Risk management for high spread
MAX_SPREAD_PIPS = 50.0  # Increased but still filtering extreme spreads
MAX_RISK_PER_TRADE = 0.005  # 0.5% risk per trade
MAX_LOT_SIZE = 0.02
MIN_LOT_SIZE = 0.01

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
        logging.FileHandler('gold_bot_adjusted.log'),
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

def fetch_rates(n=1000):
    """Fetch market data from MT5"""
    data = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, n)
    if data is None or len(data) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df

def enhanced_indicators(df):
    """Calculate technical indicators"""
    if df.empty:
        return df

    # ATR as rolling high-low over 14 bars
    df["atr"] = (df["high"].rolling(14).max() - df["low"].rolling(14).min()).fillna(0)
    df["ema_fast"] = df["close"].ewm(span=8).mean()
    df["ema_slow"] = df["close"].ewm(span=55).mean()
    df["macd"] = df["ema_fast"] - df["ema_slow"]

    # RSI (14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))

    df["returns"] = df["close"].pct_change().fillna(0)
    df.fillna(method='bfill', inplace=True)
    return df

def get_current_spread():
    """Get current spread in pips"""
    symbol_info = mt5.symbol_info(SYMBOL)
    if symbol_info:
        return (symbol_info.ask - symbol_info.bid) / symbol_info.point
    return 999

def check_market_conditions():
    """Check if market conditions are suitable for trading"""
    spread = get_current_spread()
    
    # Only trade during lower spread periods
    if spread > MAX_SPREAD_PIPS:
        logging.info(f"Spread too wide: {spread:.1f} pips (waiting for <{MAX_SPREAD_PIPS})")
        return False
    
    # Check if market is active (avoid dead periods)
    current_hour = datetime.now().hour
    current_minute = datetime.now().minute
    
    # Focus on more active hours (adjust based on your broker's active times)
    if current_hour in [0, 1, 5, 6]:  # Low activity hours
        logging.info(f"Low activity hour: {current_hour}:{current_minute:02d}")
        return False
        
    return True

def calculate_position_size(balance, atr, spread):
    """Dynamic position sizing considering spread"""
    risk_per_trade = balance * MAX_RISK_PER_TRADE
    
    # Account for spread in risk calculation
    spread_cost = spread * 0.01  # Approximate spread cost per 0.01 lot
    adjusted_risk = max(0.001, risk_per_trade - spread_cost)
    
    if atr <= 0:
        return BASE_LOT_SIZE
        
    # More conservative sizing
    lot_size = adjusted_risk / (atr * 0.1)
    return max(MIN_LOT_SIZE, min(lot_size, MAX_LOT_SIZE))

# ---- Model Management ----
def train_model():
    """Train new model with current data"""
    df = fetch_rates(2000)
    if df.empty or len(df) < 150:
        raise RuntimeError("Not enough data to train model")

    df = enhanced_indicators(df)
    if len(df) < 150:
        raise RuntimeError("Not enough data after indicator calculation")

    X = df[REQUIRED_FEATURES].iloc[:-1].copy()
    # Adjusted target: price up after 8 bars more than 0.5*atr (longer timeframe for high spread)
    y = ((df["close"].shift(-8) - df["close"]) > df["atr"] * 0.5).astype(int).iloc[:-1]

    min_length = min(len(X), len(y))
    X = X.iloc[:min_length]
    y = y.iloc[:min_length]

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(Xs, y)

    joblib.dump({"model": model, "scaler": scaler, "feature_names": REQUIRED_FEATURES}, MODEL_FILE)
    accuracy = model.score(Xs, y)
    logging.info(f"Model trained, accuracy={accuracy:.4f}, samples={len(X)}")
    return model, scaler, REQUIRED_FEATURES

def load_model():
    """Load existing model or train new one"""
    if os.path.exists(MODEL_FILE):
        try:
            d = joblib.load(MODEL_FILE)
            feature_names = d.get("feature_names", [])
            if feature_names != REQUIRED_FEATURES:
                logging.info(f"Saved model features mismatch. Retraining.")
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
def send_order(signal, lot_size):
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
        "deviation": 50,  # Higher deviation for high volatility
        "magic": 20251008,
        "comment": "GoldBot_adjusted",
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
logging.info("GoldBot Adjusted for High Spread Started")

while True:
    try:
        # Check market conditions
        current_spread = get_current_spread()
        
        if not check_market_conditions():
            # If spread is too high, wait longer
            if current_spread > 30:
                sleep_time = SLEEP_MAIN * 3
            else:
                sleep_time = SLEEP_MAIN
            time.sleep(sleep_time)
            continue

        # Fetch and prepare data
        df = fetch_rates(1000)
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

        # Only trade if ATR is sufficient to overcome spread
        min_atr_required = current_spread * 0.1 * 2  # ATR should be at least 2x spread cost
        if atr < min_atr_required:
            logging.info(f"ATR too low: {atr:.2f} (need {min_atr_required:.2f}) for spread {current_spread:.1f}")
            time.sleep(SLEEP_MAIN)
            continue

        # Build live feature vector
        try:
            X_live = df[feature_names].iloc[-1:].copy()
        except Exception as e:
            logging.error(f"Feature selection error: {e}. Retraining model.")
            model, scaler, feature_names = train_model()
            continue

        Xs = scaler.transform(X_live)
        probs = model.predict_proba(Xs)[0]

        # Signal mapping
        idx_buy = np.where(model.classes_ == 1)[0][0]
        idx_sell = np.where(model.classes_ == 0)[0][0]

        buy_prob = probs[idx_buy]
        sell_prob = probs[idx_sell]

        signal = "BUY" if buy_prob > sell_prob else "SELL"
        conf = max(buy_prob, sell_prob)

        logging.info(f"Signal: {signal}, Conf: {conf:.3f}, ATR: {atr:.2f}, Spread: {current_spread:.1f}")

        # Entry logic with stricter conditions
        if conf >= MIN_CONF:
            if (datetime.now() - last_close_time).total_seconds() >= COOLDOWN_AFTER_CLOSE:
                open_pos = mt5.positions_get(symbol=SYMBOL)
                if not open_pos or len(open_pos) < MAX_OPEN_TRADES:
                    # Calculate position size considering spread
                    current_balance = mt5.account_info().balance
                    dynamic_lot_size = calculate_position_size(current_balance, atr, current_spread)
                    
                    # Additional filter: only trade if expected profit > spread cost
                    expected_profit = TP_ATR_MULT * atr
                    spread_cost = current_spread * 0.01
                    if expected_profit > spread_cost * 3:  # 3:1 reward:spread ratio
                        res = send_order(signal, dynamic_lot_size)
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
                                logging.info(f"{signal} order placed (conf={conf:.2f}, lot={dynamic_lot_size:.3f})")
                                logging.info(f"Entry: {entry_price:.2f}, SL: {sl:.2f}, TP: {tp:.2f}")
                    else:
                        logging.info(f"Expected profit {expected_profit:.2f} too low vs spread cost {spread_cost:.2f}")

        # Manage open trades
        positions = mt5.positions_get(symbol=SYMBOL)
        if positions:
            tick = mt5.symbol_info_tick(SYMBOL)
            for p in positions:
                profit = p.profit

                # Less aggressive auto-close for high spread environment
                if profit > 1.50:  # Higher profit threshold
                    close_req = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": SYMBOL,
                        "volume": p.volume,
                        "type": mt5.ORDER_TYPE_SELL if p.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY,
                        "position": p.ticket,
                        "price": tick.ask if p.type == mt5.ORDER_TYPE_BUY else tick.bid,
                        "deviation": 50,
                        "magic": 20251008,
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

                # Trailing stop (less sensitive)
                if p.type == mt5.ORDER_TYPE_BUY:
                    profit_distance = tick.bid - p.price_open
                    if profit_distance > TRAIL_ATR * atr:
                        new_sl = p.price_open + TRAIL_ATR * atr
                        try:
                            current_sl = p.sl if hasattr(p, 'sl') else 0.0
                            if new_sl > current_sl:
                                set_sl_tp(p.ticket, new_sl, p.tp)
                        except Exception as e:
                            logging.error(f"Error trailing SL: {e}")

                elif p.type == mt5.ORDER_TYPE_SELL:
                    profit_distance = p.price_open - tick.ask
                    if profit_distance > TRAIL_ATR * atr:
                        new_sl = p.price_open - TRAIL_ATR * atr
                        try:
                            current_sl = p.sl if hasattr(p, 'sl') else 0.0
                            if new_sl < current_sl or current_sl == 0.0:
                                set_sl_tp(p.ticket, new_sl, p.tp)
                        except Exception as e:
                            logging.error(f"Error trailing SL: {e}")

        time.sleep(SLEEP_MAIN)

    except KeyboardInterrupt:
        logging.info("Bot stopped by user")
        break
    except Exception as e:
        logging.error(f"Main loop exception: {e}")
        time.sleep(SLEEP_MAIN)

# Cleanup
mt5.shutdown()
logging.info("GoldBot stopped")