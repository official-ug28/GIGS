# ai_safe_trader_v10_gold_fixed.py
# Gold Scalping Bot (v10 FIXED - Feature Mismatch Fix)
# ✅ Auto close profitable trades
# ✅ Confidence filter (0.65)
# ✅ Trail stop (0.5 ATR)
# ✅ Fixed lot (0.20)
# ✅ Fixed feature mismatch

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import joblib, os, csv, time
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ---- CONFIG ----
SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M1
MODEL_FILE = "ai_v15_gold_model.joblib"
TRADE_JOURNAL = "trade_journal_v15_gold.csv"

LOT_SIZE = 0.01
MIN_CONF = 0.75
SL_ATR_MULT = 1.2
TP_ATR_MULT = 2.0
TRAIL_ATR = 0.5
SLEEP_MAIN = 2
COOLDOWN_AFTER_CLOSE = 20
MAX_OPEN_TRADES = 10

# ---- INIT ----
if not mt5.initialize():
    print("MT5 init failed:", mt5.last_error())
    raise SystemExit
acct = mt5.account_info()
print(f"Connected to MT5. Account: {acct.login}, Balance: {acct.balance:.2f}")

last_close_time = datetime.now() - timedelta(seconds=COOLDOWN_AFTER_CLOSE)

# ---- Utility ----
def now(): return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def fetch_rates(n=1000):
    data = mt5.copy_rates_from_pos(SYMBOL, TIMEFRAME, 0, n)
    if data is None or len(data) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df

def enhanced_indicators(df):
    if df.empty or len(df) < 55:
        return df
        
    # Calculate True Range for ATR
    df['prev_close'] = df['close'].shift(1)
    df['tr1'] = df['high'] - df['low']
    df['tr2'] = abs(df['high'] - df['prev_close'])
    df['tr3'] = abs(df['low'] - df['prev_close'])
    df['tr'] = df[['tr1', 'tr2', 'tr3']].max(axis=1)
    df['atr'] = df['tr'].rolling(14).mean()
    
    # EMAs and MACD
    df["ema_fast"] = df["close"].ewm(span=8).mean()
    df["ema_slow"] = df["close"].ewm(span=55).mean()
    df["macd"] = df["ema_fast"] - df["ema_slow"]
    df["macd_signal"] = df["macd"].ewm(span=9).mean()
    df["macd_histogram"] = df["macd"] - df["macd_signal"]
    
    # RSI calculation
    delta = df["close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["rsi"] = 100 - (100 / (1 + rs))
    
    # Additional features that might match your saved model
    df["volatility"] = df["close"].rolling(20).std()
    df["momentum"] = df["close"] - df["close"].shift(5)
    
    # Price range features
    df["price_range"] = (df["high"] - df["low"]) / df["close"]
    df["body_size"] = abs(df["close"] - df["open"]) / df["close"]
    
    # Volume profile approximation (using tick volume)
    df["volume_profile"] = df["tick_volume"].rolling(20).mean()
    
    # Price position in range
    df["price_position"] = (df["close"] - df["low"].rolling(20).min()) / (df["high"].rolling(20).max() - df["low"].rolling(20).min())
    
    df["returns"] = df["close"].pct_change().fillna(0)
    df.dropna(inplace=True)
    return df

# ---- Train model if needed ----
def train_model():
    print(f"{now()} Starting model training...")
    df = fetch_rates(2000)
    if df.empty or len(df) < 200:
        raise RuntimeError("Not enough data to train model")
        
    df = enhanced_indicators(df)
    if len(df) < 100:
        raise RuntimeError("Not enough data after indicator calculation")
    
    # Define feature sets - try different combinations
    feature_sets = [
        # Current features
        ["returns", "atr", "macd", "rsi", "volatility", "momentum", "price_range", "volume_profile"],
        # Minimal features
        ["returns", "atr", "macd", "rsi"],
        # Extended features
        ["returns", "atr", "macd", "rsi", "volatility", "momentum", "price_range", "volume_profile", "macd_histogram", "price_position"]
    ]
    
    # Try each feature set until we find one that works
    for feature_names in feature_sets:
        try:
            # Filter to only include features that exist in the dataframe
            available_features = [f for f in feature_names if f in df.columns]
            if len(available_features) < 4:
                continue
                
            print(f"{now()} Trying features: {available_features}")
            
            # Create target variable
            future_bars = 3
            df['future_max'] = df['close'].shift(-future_bars).rolling(5).max()
            df['target'] = ((df['future_max'] - df['close']) / df['close'] > 0.001).astype(int)
            
            X = df[available_features].iloc[:-future_bars]
            y = df["target"].iloc[:-future_bars]
            
            # Remove any remaining NaN values
            mask = ~(X.isna().any(axis=1) | y.isna())
            X = X[mask]
            y = y[mask]
            
            if len(X) < 50:
                continue
                
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X)
            model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')
            model.fit(Xs, y)
            
            accuracy = model.score(Xs, y)
            print(f"{now()} Model trained with features {available_features}, acc={accuracy:.4f}")
            print(f"{now()} Class distribution: {np.bincount(y)}")
            
            joblib.dump({"model": model, "scaler": scaler, "feature_names": available_features}, MODEL_FILE)
            return model, scaler, available_features
            
        except Exception as e:
            print(f"{now()} Failed with features {feature_names}: {e}")
            continue
    
    raise RuntimeError("Could not train model with any feature set")

def load_model():
    if os.path.exists(MODEL_FILE):
        try:
            d = joblib.load(MODEL_FILE)
            model = d["model"]
            scaler = d["scaler"]
            saved_feature_names = d.get("feature_names", [])
            
            print(f"{now()} Model loaded with features: {saved_feature_names}")
            
            # Verify these features exist in current data
            test_df = fetch_rates(100)
            if not test_df.empty:
                test_df = enhanced_indicators(test_df)
                missing_features = [f for f in saved_feature_names if f not in test_df.columns]
                
                if missing_features:
                    print(f"{now()} Missing features in current data: {missing_features}. Retraining...")
                    return train_model()
                else:
                    return model, scaler, saved_feature_names
            else:
                print(f"{now} Could not verify features, retraining...")
                return train_model()
                
        except Exception as e:
            print(f"{now()} Error loading model, retraining: {e}")
            return train_model()
    else:
        print(f"{now()} No model found, training new model")
        return train_model()

model, scaler, feature_names = load_model()
print(f"{now()} Using features: {feature_names}")

# ---- Trading ----
def send_order(signal):
    tick = mt5.symbol_info_tick(SYMBOL)
    if not tick: 
        print(f"{now()} Error: Cannot get tick data")
        return None
    price = tick.ask if signal == "BUY" else tick.bid
    order_type = mt5.ORDER_TYPE_BUY if signal == "BUY" else mt5.ORDER_TYPE_SELL
    req = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": LOT_SIZE,
        "type": order_type,
        "price": price,
        "deviation": 30,
        "magic": 20251007,
        "comment": "GoldBot_v10",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC
    }
    result = mt5.order_send(req)
    if result and result.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"{now()} Order failed: {result.retcode}")
    return result

def set_sl_tp(ticket, sl, tp):
    req = {"action": mt5.TRADE_ACTION_SLTP, "position": ticket, "symbol": SYMBOL, "sl": sl, "tp": tp}
    return mt5.order_send(req)

# ---- Main loop ----
print(f"{now()} Enhanced GoldBot v10 fixed started (auto scalp ON)")
trade_count = 0
total_profit = 0.0
cycle_count = 0

while True:
    try:
        cycle_count += 1
        df = fetch_rates()
        if df.empty: 
            print(f"{now()} No data received, waiting...")
            time.sleep(SLEEP_MAIN)
            continue
            
        df = enhanced_indicators(df)
        if df.empty or len(df) < 2:
            print(f"{now()} No data after indicators, waiting...")
            time.sleep(SLEEP_MAIN)
            continue
        
        # Retrain model every 500 cycles to adapt to market conditions
        if cycle_count % 500 == 0:
            print(f"{now()} Periodic model retraining...")
            try:
                model, scaler, feature_names = train_model()
            except Exception as e:
                print(f"{now()} Retraining failed: {e}")
            
        atr = df["atr"].iloc[-1]
        
        # Prepare features for prediction - only use available features
        available_features = [f for f in feature_names if f in df.columns]
        if len(available_features) < 3:
            print(f"{now()} Not enough features available, retraining...")
            model, scaler, feature_names = train_model()
            available_features = [f for f in feature_names if f in df.columns]
            
        X_live = df[available_features].iloc[-1:]
        
        # Check for NaN values in features
        if X_live.isna().any().any():
            print(f"{now()} NaN values in features, skipping prediction")
            time.sleep(SLEEP_MAIN)
            continue
            
        try:
            Xs = scaler.transform(X_live)
            probs = model.predict_proba(Xs)[0]
            
            # For binary classification: [prob_class_0, prob_class_1]
            # Assuming class 1 is "BUY" and class 0 is "SELL"
            if len(probs) == 2:
                sell_prob, buy_prob = probs[0], probs[1]
            else:
                # Fallback if model has different structure
                buy_prob = probs[1] if len(probs) > 1 else probs[0]
                sell_prob = 1 - buy_prob
            
            # Determine signal based on higher probability
            if buy_prob > sell_prob:
                signal = "BUY"
                conf = buy_prob
            else:
                signal = "SELL" 
                conf = sell_prob

            print(f"{now()} Signal: {signal}, Conf: {conf:.3f}, BuyProb: {buy_prob:.3f}, SellProb: {sell_prob:.3f}, ATR: {atr:.2f}")

            if conf < MIN_CONF:
                print(f"{now()} Conf {conf:.3f} < {MIN_CONF}, skip")
            else:
                if (datetime.now() - last_close_time).total_seconds() < COOLDOWN_AFTER_CLOSE:
                    print(f"{now()} Cooldown active, skip entry")
                else:
                    open_pos = mt5.positions_get(symbol=SYMBOL)
                    if open_pos and len(open_pos) >= MAX_OPEN_TRADES:
                        print(f"{now()} Max open trades reached, skip")
                    else:
                        res = send_order(signal)
                        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                            time.sleep(1)
                            pos = mt5.positions_get(symbol=SYMBOL)
                            if pos:
                                ticket = max(pos, key=lambda p: p.ticket).ticket
                                entry_price = max(pos, key=lambda p: p.ticket).price_open
                                if signal == "BUY":
                                    sl = entry_price - SL_ATR_MULT * atr
                                    tp = entry_price + TP_ATR_MULT * atr
                                else:
                                    sl = entry_price + SL_ATR_MULT * atr
                                    tp = entry_price - TP_ATR_MULT * atr
                                set_sl_tp(ticket, sl, tp)
                                print(f"{now()} {signal} order placed (conf={conf:.2f}) SL={sl:.2f} TP={tp:.2f}")
                                    
        except Exception as e:
            print(f"{now()} Prediction error: {e}")
            # If prediction fails, retrain model
            try:
                model, scaler, feature_names = train_model()
            except Exception as retrain_error:
                print(f"{now()} Retraining also failed: {retrain_error}")
            time.sleep(SLEEP_MAIN)
            continue

        # --- Manage open trades ---
        positions = mt5.positions_get(symbol=SYMBOL)
        if positions:
            tick = mt5.symbol_info_tick(SYMBOL)
            for p in positions:
                profit = p.profit
                if profit > 0.0:  # auto close profitable trades
                    close_req = {
                        "action": mt5.TRADE_ACTION_DEAL,
                        "symbol": SYMBOL,
                        "volume": p.volume,
                        "type": mt5.ORDER_TYPE_SELL if p.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY,
                        "position": p.ticket,
                        "price": tick.ask if p.type == mt5.ORDER_TYPE_BUY else tick.bid,
                        "deviation": 30,
                        "magic": 20251007,
                        "comment": "AutoClose",
                        "type_time": mt5.ORDER_TIME_GTC,
                        "type_filling": mt5.ORDER_FILLING_IOC
                    }
                    result = mt5.order_send(close_req)
                    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                        trade_count += 1
                        total_profit += profit
                        print(f"{now()} Closed profitable trade ticket={p.ticket} profit={profit:.2f}")
                        print(f"{now()} Session: {trade_count} trades, Total Profit: {total_profit:.2f}")
                        last_close_time = datetime.now()
                
                # trailing stop
                if p.type == mt5.ORDER_TYPE_BUY and tick.bid - p.price_open > TRAIL_ATR * atr:
                    new_sl = p.price_open + TRAIL_ATR * atr
                    if new_sl > p.sl or p.sl == 0:
                        set_sl_tp(p.ticket, new_sl, p.tp)
                        print(f"{now()} Trailing SL moved for BUY {p.ticket}")
                elif p.type == mt5.ORDER_TYPE_SELL and p.price_open - tick.ask > TRAIL_ATR * atr:
                    new_sl = p.price_open - TRAIL_ATR * atr
                    if new_sl < p.sl or p.sl == 0:
                        set_sl_tp(p.ticket, new_sl, p.tp)
                        print(f"{now()} Trailing SL moved for SELL {p.ticket}")

        time.sleep(SLEEP_MAIN)

    except Exception as e:
        print(f"{now()} Main loop exception:", e)
        time.sleep(5)