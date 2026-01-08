from typing import TypedDict
from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph
from langchain_core.tracers.stdout import ConsoleCallbackHandler

# custom tools
from tools.sec_parser import retrieve_company_facts
from tools.stock_news import fetch_ticker_rss_news
from tools.market_data import fetch_ticker_info


# ===================== #
# State
# ===================== #
class StockState(TypedDict):
    ticker: str
    market_summary: str
    sec_summary: str
    news_summary: str
    briefing: str

# ===================== #
# Declare LangChain Tools
# ===================== #
tools_market = [fetch_ticker_info]
tools_sec = [retrieve_company_facts]
tools_news = [fetch_ticker_rss_news]

# ===================== #
# Shared LLM Factory
# ===================== #
console_cb = ConsoleCallbackHandler()

def make_llm():
    return ChatOllama(
        model="qwen3:8b",
        temperature=0.2,
        callbacks=[console_cb]  # Log tool usage
    )

# ===================== #
# Agent Prompts
# ===================== #
MARKET_PROMPT = """You are a financial market analyst.
Summarize recent price action, highlight valuation metrics, and note unusual signals.
Use MarketData tool as needed.
"""

SEC_PROMPT = """You are a SEC financial expert.
Describe trends, assess financial health, and identify warning signs.
Use SECData tool as needed.
"""

NEWS_PROMPT = """You are a financial news analyst.
Identify major themes, sentiment, and key risks or catalysts.
Use NewsRSS tool as needed.
"""

SUM_PROMPT = """You are a senior equity research analyst.
Create a clear stock briefing with sections:
1. Business Snapshot
2. Market Performance
3. Financial Health
4. News & Catalysts
5. Overall Outlook
Use the results of the previous analyses.
"""

# ===================== #
# Build Agents
# ===================== #
market_agent = create_agent(
    model=make_llm(),
    tools=tools_market,
    system_prompt=MARKET_PROMPT,
)

sec_agent = create_agent(
    model=make_llm(),
    tools=tools_sec,
    system_prompt=SEC_PROMPT,
)

news_agent = create_agent(
    model=make_llm(),
    tools=tools_news,
    system_prompt=NEWS_PROMPT,
)

summarizer_agent = create_agent(
    model=make_llm(),
    tools=[],  
    system_prompt=SUM_PROMPT,
)



# ===================== #
# LangGraph Nodes
# ===================== #
def wrap_agent(state_key: str, agent):
    """Generates a LangGraph node that calls an agent and writes into state"""
    def node(state: StockState):
        print(f"\n=== Running agent for '{state_key}' ===")
        user_input = state["ticker"]
        out = agent.invoke({"messages": [{"role": "user", "content": user_input}]})

        # Extract AI message text
        if "messages" in out and len(out["messages"]) > 0:
            ai_message = out["messages"][-1]
            state[state_key] = ai_message.content
        else:
            state[state_key] = str(out)  # fallback

        print(f"--- '{state_key}' done ---\n")
        return state
    return node


# ===================== #
# Build Graph
# ===================== #
def build_graph():
    graph = StateGraph(StockState)

    graph.add_node("market", wrap_agent("market_summary", market_agent))
    graph.add_node("sec", wrap_agent("sec_summary", sec_agent))
    graph.add_node("news", wrap_agent("news_summary", news_agent))
    graph.add_node("sum", wrap_agent("briefing", summarizer_agent))

    graph.set_entry_point("market")
    graph.add_edge("market", "sec")
    graph.add_edge("sec", "news")
    graph.add_edge("news", "sum")
    graph.set_finish_point("sum")

    return graph.compile()



# ===================== #
# Main
# ===================== #
if __name__ == "__main__":
    ticker = str(input("Enter Stock Ticker to Analyze: ")).upper()
    print("Starting Stock Analysis Graph...\n")
    graph = build_graph()
    result = graph.invoke({"ticker": ticker})
    print("\n===== Final Stock Briefing =====")
    print(result["briefing"])


