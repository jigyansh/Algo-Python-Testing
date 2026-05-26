import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf

# ─────────────────────────────────────────────────────────────────────────────
# 🛠️ TECHNICAL INDICATORS FROM SCRATCH
# ─────────────────────────────────────────────────────────────────────────────
def calculate_wma(series, period):
    weights = np.arange(1, period + 1)
    return (
        series.rolling(period)
        .apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)
    )

def calculate_hma(series, period):
    half_len = int(period / 2)
    sqrt_len = int(math.sqrt(period))
    wma_half = calculate_wma(series, half_len)
    wma_full = calculate_wma(series, period)
    raw_hma = wma_half * 2 - wma_full
    return calculate_wma(raw_hma, sqrt_len)

def calculate_indicators(df, fast_len=14, slow_len=45, atr_len=14, adx_len=14):
    print("[DEBUG LOG] Starting Indicator Calculations...")
    df = df.copy()

    # Ensure we are working with 1D series, not DataFrames
    print(f"[DEBUG LOG] 'Close' column type before math: {type(df['Close'])}")
    
    df["fastMA"] = calculate_hma(df["Close"], fast_len)
    df["slowMA"] = df["Close"].ewm(span=slow_len, adjust=False).mean()

    # True Range & Average True Range (ATR)
    high_low = df["High"] - df["Low"]
    high_cp = np.abs(df["High"] - df["Close"].shift(1))
    low_cp = np.abs(df["Low"] - df["Close"].shift(1))

    df["TR"] = np.max(
        np.array([high_low.values, high_cp.values, low_cp.values]), axis=0
    )
    df["ATR"] = df["TR"].rolling(window=atr_len).mean()

    # Directional Movement & ADX
    df["up"] = df["High"].diff()
    df["down"] = -df["Low"].diff()

    df["+DM"] = np.where((df["up"] > df["down"]) & (df["up"] > 0), df["up"], 0)
    df["-DM"] = np.where((df["down"] > df["up"]) & (df["down"] > 0), df["down"], 0)

    tr_sum = df["TR"].rolling(window=adx_len).sum()
    plus_di = 100 * (df["+DM"].rolling(window=adx_len).sum() / tr_sum)
    minus_di = 100 * (df["-DM"].rolling(window=adx_len).sum() / tr_sum)

    df["DX"] = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di)
    df["ADX"] = df["DX"].rolling(window=adx_len).mean()

    print("[DEBUG LOG] Indicators calculated successfully.")
    return df.dropna()

# ─────────────────────────────────────────────────────────────────────────────
# 🧠 THE ENGINE: EVENT-DRIVEN SIMULATOR
# ─────────────────────────────────────────────────────────────────────────────
def run_backtest(df, initial_capital=100000, qty=100, adx_thresh=14, atr_mult=3.5):
    print("[DEBUG LOG] Preparing Backtest Engine...")
    position = 0  
    entry_price = 0.0
    trailing_stop = np.nan
    capital = initial_capital
    equity_curve = []
    trade_log = []

    # Shift columns by 1 to prevent look-ahead bias
    df["prev_fastMA"] = df["fastMA"].shift(1)
    df["prev_slowMA"] = df["slowMA"].shift(1)
    df["prev2_fastMA"] = df["fastMA"].shift(2)
    df["prev2_slowMA"] = df["slowMA"].shift(2)
    df["prev_adx"] = df["ADX"].shift(1)
    df["prev_atr"] = df["ATR"].shift(1)
    df = df.dropna()

    print(f"[DEBUG LOG] Checking dataframe columns for duplicates: {df.columns.duplicated().any()}")
    print("[DEBUG LOG] Entering Row-by-Row Simulation Loop...")

    for idx, row in df.iterrows():
        try:
            current_close = float(row["Close"])
            current_open = float(row["Open"])

            # 🛑 CHECK EXITS FIRST
            if position == 1:  
                if current_close < trailing_stop or (row["prev_fastMA"] < row["prev_slowMA"]):
                    capital += (current_open - entry_price) * qty
                    trade_log.append({"Type": "Long Exit", "Price": current_open, "Date": idx, "P&L": (current_open - entry_price) * qty})
                    position = 0
                    trailing_stop = np.nan
                else:
                    new_stop = current_close - (row["prev_atr"] * atr_mult)
                    trailing_stop = max(trailing_stop, new_stop)

            elif position == -1: 
                if current_close > trailing_stop or (row["prev_fastMA"] > row["prev_slowMA"]):
                    capital += (entry_price - current_open) * qty
                    trade_log.append({"Type": "Short Exit", "Price": current_open, "Date": idx, "P&L": (entry_price - current_open) * qty})
                    position = 0
                    trailing_stop = np.nan
                else:
                    new_stop = current_close + (row["prev_atr"] * atr_mult)
                    trailing_stop = min(trailing_stop, new_stop)

            # 🚥 CHECK NEW ENTRIES
            if position == 0:
                # -> THIS IS WHERE THE ERROR WAS HAPPENING <-
                prev_fast = float(row["prev_fastMA"])
                prev_slow = float(row["prev_slowMA"])
                prev2_fast = float(row["prev2_fastMA"])
                prev2_slow = float(row["prev2_slowMA"])

                cross_long = (prev_fast > prev_slow) and (prev2_fast <= prev2_slow)
                cross_short = (prev_fast < prev_slow) and (prev2_fast >= prev2_slow)
                filter_ok = float(row["prev_adx"]) > adx_thresh

                if cross_long and filter_ok:
                    position = 1
                    entry_price = current_open
                    trailing_stop = entry_price - (float(row["prev_atr"]) * atr_mult)
                    trade_log.append({"Type": "Long Entry", "Price": entry_price, "Date": idx})

                elif cross_short and filter_ok:
                    position = -1
                    entry_price = current_open
                    trailing_stop = entry_price + (float(row["prev_atr"]) * atr_mult)
                    trade_log.append({"Type": "Short Entry", "Price": entry_price, "Date": idx})

            # Record current equity calculation
            current_equity = capital
            if position == 1:
                current_equity += (current_close - entry_price) * qty
            elif position == -1:
                current_equity += (entry_price - current_close) * qty
            equity_curve.append(current_equity)

        except Exception as e:
            # 🚨 IF IT CRASHES, IT WILL PRINT EXACTLY WHY HERE 🚨
            print("\n" + "❌"*20)
            print("[CRITICAL CRASH LOG] The code failed at row index:", idx)
            print(f"Error Message: {str(e)}")
            print("-" * 40)
            print("VARIABLE TYPES:")
            print(f"row['prev_fastMA'] type : {type(row.get('prev_fastMA'))}")
            print(f"row['prev_slowMA'] type : {type(row.get('prev_slowMA'))}")
            print(f"row['Close'] type       : {type(row.get('Close'))}")
            print("-" * 40)
            print("RAW ROW DATA CAUSING CRASH:")
            print(row)
            print("❌"*20 + "\n")
            raise e  # Stop execution so you can read the logs

    print("[DEBUG LOG] Backtest Engine Completed Successfully.")
    df["Equity"] = equity_curve
    return df, trade_log

# ─────────────────────────────────────────────────────────────────────────────
# 📈 EXECUTION & VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("[DEBUG LOG] 📥 Fetching historical data from Yahoo Finance...")
    ticker = "RELIANCE.NS"
    raw_data = yf.download(ticker, start="2015-01-01", end="2026-05-01")

    # 🛠️ THE ULTIMATE FLATTENING FIX 🛠️
    print(f"[DEBUG LOG] Raw yfinance columns type: {type(raw_data.columns)}")
    
    # 1. If it's a MultiIndex (which yfinance now uses), drop the ticker name
    if isinstance(raw_data.columns, pd.MultiIndex):
        raw_data.columns = raw_data.columns.get_level_values(0)
    
    # 2. Drop any accidental duplicate columns yfinance might have created
    raw_data = raw_data.loc[:, ~raw_data.columns.duplicated()]

    # 3. Create a brand new clean dataframe, forcibly extracting 1D Series (using .squeeze())
    clean_data = pd.DataFrame(index=pd.to_datetime(raw_data.index))
    try:
        clean_data["Open"] = raw_data["Open"].squeeze()
        clean_data["High"] = raw_data["High"].squeeze()
        clean_data["Low"] = raw_data["Low"].squeeze()
        clean_data["Close"] = raw_data["Close"].squeeze()
    except KeyError as e:
        print("\n[CRITICAL CRASH LOG] Could not find OHLC columns in downloaded data.")
        print("Available columns are:", raw_data.columns)
        raise e

    print("[DEBUG LOG] Data cleaned and flattened successfully. Shape:", clean_data.shape)

    processed_df = calculate_indicators(clean_data)
    final_df, trades = run_backtest(processed_df)

    # 📊 Compute Quick Performance Metrics
    pnl_df = pd.DataFrame([t for t in trades if "Exit" in t["Type"]])
    if not pnl_df.empty:
        net_profit = pnl_df["P&L"].sum()
        total_trades = len(pnl_df)
        win_rate = (pnl_df["P&L"] > 0).sum() / total_trades * 100

        print("\n" + "=" * 40)
        print(f"       📊 PERFORMANCE REPORT: {ticker}")
        print("=" * 40)
        print(f"Total Net P&L     : ₹{net_profit:,.2f}")
        print(f"Total Closed Trades: {total_trades}")
        print(f"Win Rate          : {win_rate:.2f}%")
        print(f"Final Capital Value: ₹{final_df['Equity'].iloc[-1]:,.2f}")
        print("=" * 40)
    else:
        print("\nNo trades were generated based on parameters.")

    # 🎨 Plot Results
    plt.figure(figsize=(12, 6))
    plt.plot(final_df["Equity"], label="Strategy Equity Curve", color="teal")
    plt.title(f"10+ Year Equity Curve - {ticker} Optimization")
    plt.xlabel("Timeline")
    plt.ylabel("Portfolio Value (INR)")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.show()