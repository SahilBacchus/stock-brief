from typing import TypedDict
from langgraph.graph import StateGraph

from agents.market import market_agent
from agents.sec import sec_agent
from agents.news import news_agent
from agents.summarizer import summarizer_agent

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


