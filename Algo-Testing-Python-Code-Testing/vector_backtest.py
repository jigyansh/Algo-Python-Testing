import yfinance as yf
import vectorbt as vbt
import pandas as pd

print("📥 Fetching historical data...")
# Fetching 5 years of daily data for Reliance
ticker = "RELIANCE.NS"
raw_data = yf.download(ticker, start="2019-01-01", end="2024-01-01")

# Clean the multi-index if yfinance downloaded it that way
if isinstance(raw_data.columns, pd.MultiIndex):
    raw_data.columns = raw_data.columns.get_level_values(0)

# We only need the 'Close' price for this basic strategy
close_prices = raw_data['Close'].squeeze()

print("⚙️ Processing Strategy: 20 SMA vs 50 SMA Crossover...")

# -----------------------------------------------------------------
# STEP 1: THE "OK OK" DEMO STRATEGY
# -----------------------------------------------------------------
# Calculate Moving Averages natively in vectorbt
fast_ma = vbt.MA.run(close_prices, 20)
slow_ma = vbt.MA.run(close_prices, 50)

# Generate Entry and Exit Signals (True/False arrays)
entries = fast_ma.ma_crossed_above(slow_ma)
exits = fast_ma.ma_crossed_below(slow_ma)

# -----------------------------------------------------------------
# STEP 2: THE BACKTEST & METRICS
# -----------------------------------------------------------------
# Set initial capital to ₹100,000. 
# We simulate buying with 100% of our available cash on every signal.
portfolio = vbt.Portfolio.from_signals(
    close_prices, 
    entries, 
    exits, 
    init_cash=100000, 
    size=1.0,         # 1.0 means 100% of equity per trade
    size_type='percent' 
)

print("\n" + "="*50)
print(f"📈 BACKTEST RESULTS: {ticker}")
print("="*50)

# Extracting specific requested metrics
start_date = portfolio.wrapper.index[0].strftime('%Y-%m-%d')
end_date = portfolio.wrapper.index[-1].strftime('%Y-%m-%d')
initial_cap = portfolio.init_cash
final_cap = portfolio.final_value()
net_profit = final_cap - initial_cap
max_dd = portfolio.max_drawdown() * 100 # Convert to percentage

print(f"Backtested Period : {start_date} to {end_date}")
print(f"Initial Capital   : ₹{initial_cap:,.2f}")
print(f"Final Capital     : ₹{final_cap:,.2f}")
print(f"Total Profit      : ₹{net_profit:,.2f}")
print(f"Max Drawdown      : {max_dd:.2f}%")
print("="*50)

# Uncomment the line below if you want to see a massive list of advanced stats
# print(portfolio.stats())

# -----------------------------------------------------------------
# VISUALIZATION (Optional but highly recommended)
# -----------------------------------------------------------------
# This generates an interactive HTML chart with your entries, exits, and equity curve
fig = portfolio.plot()
fig.show()