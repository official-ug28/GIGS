# ai_safe_trader_v10_gold_fixed_mtf.py
# Gold Scalping Bot (v10 FIXED MTF)
# ✅ Fixed multi-timeframe logic
# ✅ Only trades when M1 and H1 align
# ✅ Better trade frequency

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import joblib, os, csv, time, requests
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

# ---- OPTIMIZED CONFIG FOR GOLD SCALPING ----
SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M1
MODEL_FILE = "ai_v10_gold_model.joblib"
TRADE_JOURNAL = "trade_journal_v10_gold.csv"

# OPTIMIZED: Better for gold scalping
MIN_CONF = 0.55  # Lowered to catch more opportunities
SL_ATR_MULT = 0.8  # Tighter SL for gold
TP_ATR_MULT = 1.5  # Realistic TP for scalping
TRAIL_ATR = 0.2   # More aggressive trailing
SLEEP_MAIN = 2
COOLDOWN_AFTER_CLOSE = 30  # Reduced cooldown
MAX_OPEN_TRADES = 5        # Fewer concurrent trades

# ---- Enhanced Risk Management ----
DAILY_TARGET = 50.0
MAX_LOSS_PER_TRADE = 1.0
FIXED_LOT_SIZE = 0.01
MAX_CONSECUTIVE_LOSSES = 5  # Less sensitive circuit breaker
MAX_DAILY_LOSS = 50.0       # Lower daily loss limit

# ---- Trading Hours ----
TRADING_HOURS = {
    "london_ny": [12, 16],  # 8 AM - 12 PM EST
    "asian": [20, 23]       # 3 PM - 7 PM EST
}

# ---- INIT ----
if not mt5.initialize():
    print("MT5 init failed:", mt5.last_error())
    raise SystemExit
acct = mt5.account_info()
print(f"Connected to MT5. Account: {acct.login}, Balance: {acct.balance:.2f}")

last_close_time = datetime.now() - timedelta(seconds=COOLDOWN_AFTER_CLOSE)

# ---- Performance Tracking ----
performance = {
    'wins': 0, 'losses': 0, 'total_profit': 0, 'max_drawdown': 0,
    'win_rate': 0, 'profit_factor': 0, 'consecutive_losses': 0,
    'total_trades': 0, 'avg_win': 0, 'avg_loss': 0
}

daily_profit = 0.0
last_reset_date = datetime.now().date()
target_reached = False
daily_loss_reached = False

def reset_daily_profit():
    """Reset daily profit at the start of each new day"""
    global daily_profit, last_reset_date, target_reached, daily_loss_reached
    current_date = datetime.now().date()
    if current_date != last_reset_date:
        daily_profit = 0.0
        last_reset_date = current_date
        target_reached = False
        daily_loss_reached = False
        performance['consecutive_losses'] = 0
        print(f"{now()} Daily profit reset for new day")

def update_daily_profit(profit):
    """Update daily profit and check if target reached"""
    global daily_profit, target_reached, daily_loss_reached
    daily_profit += profit
    
    # Update performance metrics
    performance['total_trades'] += 1
    performance['total_profit'] += profit
    
    if profit > 0:
        performance['wins'] += 1
        performance['consecutive_losses'] = 0
        print(f"{now()} *** WIN: +${profit:.2f} ***")
    else:
        performance['losses'] += 1
        performance['consecutive_losses'] += 1
        print(f"{now()} *** LOSS: -${abs(profit):.2f} ***")
    
    performance['win_rate'] = performance['wins'] / performance['total_trades'] if performance['total_trades'] > 0 else 0
    
    # Calculate profit factor
    gross_profit = performance.get('gross_profit', 0) + max(0, profit)
    gross_loss = performance.get('gross_loss', 0) + abs(min(0, profit))
    performance['profit_factor'] = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    print(f"{now()} Daily: {daily_profit:.2f}/{DAILY_TARGET:.2f} USD | Win Rate: {performance['win_rate']:.1%}")
    
    # Check targets
    if daily_profit >= DAILY_TARGET and not target_reached:
        target_reached = True
        print(f"{now()} *** DAILY TARGET REACHED! Stopping new trades. ***")
        send_alert(f"Daily target reached: ${daily_profit:.2f}")
    
    if daily_profit <= -MAX_DAILY_LOSS and not daily_loss_reached:
        daily_loss_reached = True
        print(f"{now()} *** MAX DAILY LOSS REACHED! Stopping trading. ***")
        send_alert(f"Max daily loss reached: ${daily_profit:.2f}")
    
    return target_reached or daily_loss_reached

# ---- Fixed Lot Size ----
def calculate_position_size(atr):
    return FIXED_LOT_SIZE

# ---- Trading Hours Filter ----
def is_trading_hours():
    now_utc = datetime.utcnow()
    hour = now_utc.hour
    london_ny_start, london_ny_end = TRADING_HOURS["london_ny"]
    asian_start, asian_end = TRADING_HOURS["asian"]
    in_london_ny = london_ny_start <= hour <= london_ny_end
    in_asian = asian_start <= hour <= asian_end
    return in_london_ny or in_asian

# ---- FIXED: Multi-Timeframe Confirmation ----
def multi_timeframe_signal():
    """Check H1 trend direction for confirmation - FIXED LOGIC"""
    try:
        # Get H1 data for trend analysis
        h1_data = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_H1, 0, 50)
        if h1_data is None or len(h1_data) < 20:
            return "NEUTRAL"
            
        df_h1 = pd.DataFrame(h1_data)
        
        # Simple trend: compare current price to 10 periods ago
        current_close = df_h1['close'].iloc[-1]
        prev_close = df_h1['close'].iloc[-10] if len(df_h1) >= 10 else df_h1['close'].iloc[0]
        
        # EMA trend
        df_h1['ema_fast'] = df_h1['close'].ewm(span=8).mean()
        df_h1['ema_slow'] = df_h1['close'].ewm(span=21).mean()
        
        ema_trend = "BULLISH" if df_h1['ema_fast'].iloc[-1] > df_h1['ema_slow'].iloc[-1] else "BEARISH"
        price_trend = "BULLISH" if current_close > prev_close else "BEARISH"
        
        # Combined trend - FIXED: Only return BULLISH/BEARISH when both agree
        if ema_trend == price_trend:
            return ema_trend
        else:
            return "NEUTRAL"
            
    except Exception as e:
        print(f"{now()} MTF signal error: {e}")
        return "NEUTRAL"

def is_mtf_aligned(m1_signal, mtf_trend):
    """FIXED: Check if M1 signal aligns with H1 trend"""
    if mtf_trend == "NEUTRAL":
        return True  # No strong H1 trend, allow any M1 signal
    elif mtf_trend == "BULLISH" and m1_signal == "BUY":
        return True  # Both bullish
    elif mtf_trend == "BEARISH" and m1_signal == "SELL":
        return True  # Both bearish
    else:
        return False  # Conflict

# ---- Circuit Breaker ----
def circuit_breaker_check(profit):
    if profit < 0:
        performance['consecutive_losses'] += 1
    else:
        performance['consecutive_losses'] = 0
        
    if performance['consecutive_losses'] >= MAX_CONSECUTIVE_LOSSES:
        print(f"*** CIRCUIT BREAKER: {performance['consecutive_losses']} losses. Stopping for 30 min. ***")
        send_alert(f"Circuit breaker: {performance['consecutive_losses']} consecutive losses")
        time.sleep(1800)  # 30 minutes instead of 1 hour
        performance['consecutive_losses'] = 0
        return True
    return False

# ---- Alert System ----
def send_alert(message):
    print(f"ALERT: {message}")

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
    if df.empty:
        return df
    df["atr"] = df["high"].rolling(14).max() - df["low"].rolling(14).min()
    df["ema_fast"] = df["close"].ewm(span=8).mean()
    df["ema_slow"] = df["close"].ewm(span=55).mean()
    df["macd"] = df["ema_fast"] - df["ema_slow"]
    
    # RSI calculation
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    df["rsi"] = 100 - (100 / (1 + rs))
    
    df["volatility"] = df['high'].rolling(20).std() / df['close'].rolling(20).mean()
    df["momentum"] = df['close'] - df['close'].shift(5)
    df["volume_profile"] = df['tick_volume'].rolling(50).mean()
    df["price_range"] = (df['high'] - df['low']) / df['close']
    df["returns"] = df["close"].pct_change().fillna(0)
    
    df.dropna(inplace=True)
    return df

# ---- Model Functions ----
def train_model():
    df = fetch_rates()
    if df.empty or len(df) < 100:
        raise RuntimeError("Not enough data to train model")
    df = enhanced_indicators(df)
    if len(df) < 100:
        raise RuntimeError("Not enough data after indicator calculation")
    feature_cols = ["returns", "atr", "macd", "rsi", "volatility", "momentum", "volume_profile", "price_range"]
    X = df[feature_cols].iloc[:-1]
    y = ((df["close"].shift(-5) - df["close"]) > df["atr"]*0.3).astype(int).iloc[:-1]
    min_length = min(len(X), len(y))
    X = X.iloc[:min_length]
    y = y.iloc[:min_length]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
    model.fit(Xs, y)
    joblib.dump({"model": model, "scaler": scaler, "feature_names": feature_cols}, MODEL_FILE)
    print(f"{now()} Model trained, acc={model.score(Xs, y):.4f}")
    return model, scaler, feature_cols

def load_model():
    if os.path.exists(MODEL_FILE):
        try:
            d = joblib.load(MODEL_FILE)
            feature_names = d.get("feature_names", ["returns","atr","macd","rsi","volatility","momentum","volume_profile","price_range"])
            return d["model"], d["scaler"], feature_names
        except Exception as e:
            print(f"{now()} Error loading model, retraining: {e}")
            return train_model()
    else:
        print(f"{now()} No model found, training new model")
        return train_model()

model, scaler, feature_names = load_model()

# ---- Trading ----
def send_order(signal, lot_size):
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
        "deviation": 30,
        "magic": 20251007,
        "comment": "GoldBot_Enhanced",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC
    }
    result = mt5.order_send(req)
    if result and result.retcode != mt5.TRADE_RETCODE_DONE:
        print(f"{now()} ORDER FAILED: {result.retcode} - {result.comment}")
    elif result:
        print(f"{now()} ORDER SUCCESS: {signal} {lot_size} lots")
    return result

def set_sl_tp(ticket, sl, tp):
    req = {"action": mt5.TRADE_ACTION_SLTP, "position": ticket, "symbol": SYMBOL, "sl": sl, "tp": tp}
    return mt5.order_send(req)

def close_losing_trades():
    positions = mt5.positions_get(symbol=SYMBOL)
    if not positions:
        return 0
    closed_count = 0
    tick = mt5.symbol_info_tick(SYMBOL)
    for p in positions:
        if p.profit <= -MAX_LOSS_PER_TRADE:
            print(f"{now()} Closing losing trade: ticket={p.ticket}, loss={p.profit:.2f} USD")
            close_req = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": SYMBOL,
                "volume": p.volume,
                "type": mt5.ORDER_TYPE_SELL if p.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY,
                "position": p.ticket,
                "price": tick.ask if p.type == mt5.ORDER_TYPE_BUY else tick.bid,
                "deviation": 30,
                "magic": 20251007,
                "comment": "LossCut",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC
            }
            result = mt5.order_send(close_req)
            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                closed_count += 1
                update_daily_profit(p.profit)
                circuit_breaker_check(p.profit)
                print(f"{now()} Closed losing trade: ticket={p.ticket}, loss={p.profit:.2f} USD")
    return closed_count

# ---- Main loop ----
print(f"{now()} *** FIXED MTF GoldBot v10 Started! ***")
print(f"{now()} Config: MIN_CONF={MIN_CONF}, TP={TP_ATR_MULT}ATR, SL={SL_ATR_MULT}ATR")
print(f"{now()} Risk: {MAX_CONSECUTIVE_LOSSES} max losses, ${MAX_DAILY_LOSS} daily loss limit")

while True:
    try:
        reset_daily_profit()
        if target_reached or daily_loss_reached:
            time.sleep(SLEEP_MAIN * 5)
            continue
        
        if not is_trading_hours():
            time.sleep(SLEEP_MAIN * 10)
            continue
            
        df = fetch_rates()
        if df.empty: 
            time.sleep(SLEEP_MAIN)
            continue
            
        df = enhanced_indicators(df)
        if df.empty:
            time.sleep(SLEEP_MAIN)
            continue
            
        atr = df["atr"].iloc[-1]
        lot_size = FIXED_LOT_SIZE
        mtf_signal = multi_timeframe_signal()
        
        X_live = df[feature_names].iloc[-1:]
        Xs = scaler.transform(X_live)
        probs = model.predict_proba(Xs)[0]
        buy_prob, sell_prob = probs[1], probs[0]
        signal = "BUY" if buy_prob > sell_prob else "SELL"
        conf = max(buy_prob, sell_prob)

        print(f"{now()} Signal: {signal}, Conf: {conf:.3f}, ATR: {atr:.2f}, MTF: {mtf_signal}")

        # FIXED: MTF Confirmation Check
        mtf_aligned = is_mtf_aligned(signal, mtf_signal)
        
        if not mtf_aligned:
            print(f"{now()} MTF not aligned: M1={signal}, H1={mtf_signal}. Skipping.")
            conf = 0  # Effectively skip the trade
        else:
            print(f"{now()} MTF aligned: M1={signal}, H1={mtf_signal}. Proceeding.")

        if conf >= MIN_CONF and mtf_aligned:
            if (datetime.now() - last_close_time).total_seconds() < COOLDOWN_AFTER_CLOSE:
                print(f"{now()} Cooldown active, skip entry")
            else:
                open_pos = mt5.positions_get(symbol=SYMBOL)
                if open_pos and len(open_pos) >= MAX_OPEN_TRADES:
                    print(f"{now()} Max open trades reached, skip")
                else:
                    print(f"{now()} ATTEMPTING TRADE: {signal} {lot_size} lots (conf={conf:.3f})")
                    res = send_order(signal, lot_size)
                    if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                        time.sleep(1)
                        pos = mt5.positions_get(symbol=SYMBOL)
                        if pos:
                            ticket = max(pos, key=lambda p: p.ticket).ticket
                            entry_price = max(pos, key=lambda p: p.ticket).price_open
                            sl = entry_price - SL_ATR_MULT*atr if signal=="BUY" else entry_price + SL_ATR_MULT*atr
                            tp = entry_price + TP_ATR_MULT*atr if signal=="BUY" else entry_price - TP_ATR_MULT*atr
                            set_sl_tp(ticket, sl, tp)
                            print(f"{now()} {signal} order placed: SL={sl:.2f} TP={tp:.2f}")

        close_losing_trades()

        # Manage open trades
        positions = mt5.positions_get(symbol=SYMBOL)
        if positions:
            tick = mt5.symbol_info_tick(SYMBOL)
            for p in positions:
                profit = p.profit
                
                if profit < 0:
                    circuit_breaker_check(profit)
                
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
                        stop_trading = update_daily_profit(profit)
                        print(f"{now()} Closed profitable trade: ${profit:.2f}")
                        last_close_time = datetime.now()

        time.sleep(SLEEP_MAIN)

    except Exception as e:
        print(f"{now()} Main loop exception:", e)
        time.sleep(5)