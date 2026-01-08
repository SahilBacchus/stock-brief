import json
import pandas as pd
import yfinance as yf

from langchain_core.tools import tool



# === Tool Definitions === #
@tool
def fetch_ticker_info(ticker: str, history_period: str = "1wk", history_interval: str = "1d") -> str:
    """
    Fetch current financial/market data for a stock ticker with comprehensive info and price history.

    Args:
        ticker (str): Stock ticker symbol.
        history_period (str): Period for historical price data (e.g., "1wk", "1mo").
        history_interval (str): Interval for historical price data (e.g., "1d", "1h").

    Returns:
        str: JSON string with structured info data.
    """
    # Create Ticker object
    stock = yf.Ticker(ticker)

    # 1. Get comprehensive stock info 
    try:
        info = stock.info
    except Exception as e:
        # Fallback if .info fails
        info = {"error": f"failed to fetch info: {str(e)}"}

    # 2. Get price history (OHLCV)
    try:
        hist_df = stock.history(period=history_period, interval=history_interval, actions=False)
        hist_df = hist_df.reset_index()
        hist_df["Date"] = hist_df["Date"].astype(str)
        history_data = hist_df.to_dict(orient="records")
    except Exception as e:
        history_data = []


    result = {
        "ticker": ticker.upper(),
        "info": info,
        "historical_prices": history_data
    }

    # Return structured JSON
    return json.dumps(result, indent=2)


if __name__ == "__main__":
    data_json = fetch_ticker_info("AAPL")
    print(data_json)