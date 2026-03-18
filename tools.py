import yfinance as yf
import pandas as pd
import logging
from typing import Dict, Any

# Setup logging for the tools layer
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("DataTools")

def resolve_symbol(symbol: str) -> str:
    """Standardizes ticker for NSE/BSE if only ticker is provided."""
    clean_symbol = symbol.strip().upper()
    # If it already has an exchange suffix, return as is
    if "." in clean_symbol:
        return clean_symbol
    # Default to NSE for Indian markets
    return f"{clean_symbol}.NS"

def get_stock_price(symbol: str) -> Dict[str, Any]:
    """
    Fetches the latest CMP (Current Market Price) and day change.
    """
    try:
        ticker_symbol = resolve_symbol(symbol)
        ticker = yf.Ticker(ticker_symbol)
        
        # Using fast_info for speed on M1
        info = ticker.fast_info
        
        return {
            "symbol": ticker_symbol,
            "current_price": round(float(info.last_price), 2),
            "day_high": round(float(info.day_high), 2),
            "day_low": round(float(info.day_low), 2),
            "currency": info.currency
        }
    except Exception as e:
        logger.error(f"Error fetching price for {symbol}: {e}")
        return {"error": f"Could not fetch price: {str(e)}"}

def calculate_rsi(symbol: str, window: int = 14) -> Dict[str, Any]:
    """
    RSI calculation with robust error handling for M1 performance.
    """
    try:
        ticker_symbol = resolve_symbol(symbol)
        # Fetching 1 month of daily data
        df = yf.download(ticker_symbol, period="1mo", interval="1d", progress=False)
        
        if df.empty or len(df) <= window:
            return {"rsi": "N/A", "condition": "Insufficient Data"}

        # Coerce to Series if yfinance returns a DataFrame with MultiIndex
        if isinstance(df['Close'], pd.DataFrame):
            close_series = df['Close'].iloc[:, 0]
        else:
            close_series = df['Close']

        # RSI Logic
        delta = close_series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        
        # Avoid division by zero
        rs = gain / loss.replace(0, 1e-9)
        rsi_series = 100 - (100 / (1 + rs))
        
        last_rsi_val = rsi_series.iloc[-1]
        
        # Handle cases where result might still be a series/array
        if hasattr(last_rsi_val, "item"):
            last_rsi_val = last_rsi_val.item()

        if pd.isna(last_rsi_val):
            return {"rsi": "N/A", "condition": "Data Gap"}
            
        current_rsi = round(float(last_rsi_val), 2)

        # Basic Technical Interpretation
        condition = "Neutral"
        if current_rsi >= 70: condition = "Overbought"
        elif current_rsi <= 30: condition = "Oversold"

        return {
            "rsi": current_rsi,
            "condition": condition,
            "period": f"{window}D"
        }
    except Exception as e:
        logger.error(f"Error calculating RSI for {symbol}: {e}")
        return {"rsi": "Error", "condition": "Data Unavailable"}

def get_news_sentiment_raw(symbol: str) -> str:
    """
    Grabs the latest news headlines to feed into the Sentiment Agent.
    """
    try:
        ticker_symbol = resolve_symbol(symbol)
        ticker = yf.Ticker(ticker_symbol)
        news = ticker.news[:5]  # Top 5 headlines

        # Log the raw structure so we can see exactly what yfinance returns
        logger.info(f"[{symbol}] Raw news item count: {len(news)}")
        if news:
            logger.info(f"[{symbol}] Sample news item keys: {list(news[0].keys())}")
            logger.info(f"[{symbol}] Sample news item: {news[0]}")

        headlines = []
        for item in news:
            # yfinance v0.2.x+ nests content under 'content' -> 'title'
            # Try multiple known structures gracefully
            if 'title' in item:
                headlines.append(item['title'])
            elif 'content' in item and isinstance(item['content'], dict):
                title = item['content'].get('title', '')
                if title:
                    headlines.append(title)
            else:
                logger.warning(f"[{symbol}] Unrecognized news item structure: {list(item.keys())}")

        logger.info(f"[{symbol}] Extracted {len(headlines)} headlines: {headlines}")
        return " | ".join(headlines) if headlines else "No recent news found."

    except Exception as e:
        logger.error(f"[{symbol}] News fetch failed: {e}", exc_info=True)
        return f"News unavailable: {str(e)}"