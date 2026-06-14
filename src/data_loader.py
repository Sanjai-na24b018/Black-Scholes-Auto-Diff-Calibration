import os
import pandas as pd
import yfinance as yf
from datetime import datetime
import config
from fredapi import Fred
from dotenv import load_dotenv

load_dotenv()

def fetch_options_data(ticker_symbol, min_volume=10, moneyness_range=(0.7, 1.3)):
    """
    Fetches and cleans options chain data for all available expiries.
    Uses a 24-hour cache to avoid redundant API hits.
    """
    if os.path.exists(config.OPTIONS_CACHE_PATH):
        mtime = os.path.getmtime(config.OPTIONS_CACHE_PATH)
        age_hours = (datetime.now().timestamp() - mtime) / 3600
        if age_hours < 24:
            print(f"Loading options data from cache (age: {age_hours:.1f}h)")
            return pd.read_csv(config.OPTIONS_CACHE_PATH)

    print(f"Fetching fresh options data for {ticker_symbol}...")
    ticker = yf.Ticker(ticker_symbol)
    spot_price = ticker.history(period="1d")["Close"].iloc[-1]
    expiries = ticker.options
    
    all_chains = []
    today = datetime.now()

    for expiry in expiries:
        chain = ticker.option_chain(expiry)
        
        for option_type, df in [('call', chain.calls), ('put', chain.puts)]:
            df = df.copy()
            df['option_type'] = option_type
            df['expiry'] = expiry
            
            # Cleaning
            df = df[df['volume'] >= min_volume]
            df = df[df['bid'] > 0]
            df['mid_price'] = (df['bid'] + df['ask']) / 2
            
            df['moneyness'] = df['strike'] / spot_price
            df = df[(df['moneyness'] >= moneyness_range[0]) & (df['moneyness'] <= moneyness_range[1])]
            
            expiry_dt = datetime.strptime(expiry, "%Y-%m-%d")
            df['time_to_expiry_years'] = (expiry_dt - today).days / 365.25
            df = df[df['time_to_expiry_years'] > 0] # Filter expired
            
            # Select required columns
            cols = ['expiry', 'option_type', 'strike', 'mid_price', 'volume', 
                    'openInterest', 'moneyness', 'time_to_expiry_years', 'impliedVolatility']
            all_chains.append(df[cols])

    full_df = pd.concat(all_chains).rename(columns={'impliedVolatility': 'market_implied_vol'})
    full_df.to_csv(config.OPTIONS_CACHE_PATH, index=False)
    return full_df

def fetch_spot_price(ticker_symbol):
    ticker = yf.Ticker(ticker_symbol)
    return ticker.history(period="1d")["Close"].iloc[-1]

def fetch_risk_free_rate():
    """
    Fetches the 3-month T-bill rate from FRED.
    Falls back to config.py value if API key is missing or request fails.
    """
    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        print("FRED_API_KEY not found in .env, using config value.")
        return config.RISK_FREE_RATE
    
    try:
        fred = Fred(api_key=api_key)
        rate_series = fred.get_series(config.FRED_SERIES_RISKFREE)
        latest_rate = rate_series.iloc[-1] / 100.0
        return latest_rate
    except Exception as e:
        print(f"Error fetching from FRED: {e}. Using config value.")
        return config.RISK_FREE_RATE

def print_data_summary(df, spot_price, r):
    print("\n" + "="*40)
    print("DATA SUMMARY")
    print("="*40)
    print(f"Spot Price:     {spot_price:.2f}")
    print(f"Risk-Free Rate: {r:.4%}")
    print(f"Expiry Dates:   {df['expiry'].nunique()}")
    print(f"Total Contracts: {len(df)}")
    print(f"Avg Bid-Ask:    {((df['market_implied_vol']).mean()):.2%}") # Placeholder for spread logic
    print("Moneyness Range: {:.2f} - {:.2f}".format(df['moneyness'].min(), df['moneyness'].max()))
    print("="*40 + "\n")
