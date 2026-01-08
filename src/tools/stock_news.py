import json
from datetime import datetime
import feedparser

from langchain_core.tools import tool




# === Tool Definition === #
@tool
def fetch_ticker_rss_news(ticker: str, limit: int = 10) -> str:
    """
    Fetches the latest ticker-specific news using public RSS feeds.

    Args:
        ticker (str): Stock ticker symbol.
        limit (int): Maximum number of articles to return.

    Returns:
        str: JSON string with structured RSS news items.
    """
    # Build ticker RSS URL
    rss_url = (
        f"https://feeds.finance.yahoo.com/rss/2.0/headline?"
        f"s={ticker.upper()}&region=US&lang=en-US"
    )

    # Parse the RSS feed
    feed = feedparser.parse(rss_url)

    articles = []
    count = 0

    for entry in feed.entries:
        if count >= limit:
            break

        # Safely parse published date
        try:
            published = datetime(*entry.published_parsed[:6]).isoformat()
        except Exception:
            published = entry.get("published", "")

        articles.append({
            "ticker": ticker.upper(),
            "title": entry.get("title", ""),
            "link": entry.get("link", ""),
            "summary": entry.get("summary", ""),
            "published": published
        })
        count += 1

    result = {
        "ticker": ticker.upper(),
        "rss_url": rss_url,
        "article_count": len(articles),
        "articles": articles
    }

    return json.dumps(result, indent=2)





# === Example usage === #
if __name__ == "__main__":
    news_json = fetch_ticker_rss_news("AAPL", limit=5)
    print(news_json)