from langchain.agents import create_agent
from llm import make_llm
from tools.market_data import fetch_ticker_info


MARKET_PROMPT = """You are a financial market analyst.
Summarize recent price action, highlight valuation metrics, and note unusual signals.
Use MarketData tool as needed.
"""

market_agent = create_agent(
    model=make_llm(),
    tools=[fetch_ticker_info],
    system_prompt=MARKET_PROMPT,
)
