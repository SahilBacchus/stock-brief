from langchain.agents import create_agent
from llm import make_llm
from tools.stock_news import fetch_ticker_rss_news


NEWS_PROMPT = """You are a financial news analyst.
Identify major themes, sentiment, and key risks or catalysts.
Use NewsRSS tool as needed.
"""

news_agent = create_agent(
    model=make_llm(),
    tools=[fetch_ticker_rss_news],
    system_prompt=NEWS_PROMPT,
)
