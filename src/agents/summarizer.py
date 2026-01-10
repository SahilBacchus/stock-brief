from langchain.agents import create_agent
from llm import make_llm

SUM_PROMPT = """You are a senior equity research analyst.
Create a clear stock briefing with sections:
1. Business Snapshot
2. Market Performance
3. Financial Health
4. News & Catalysts
5. Overall Outlook
Use the results of the previous analyses.
"""

summarizer_agent = create_agent(
    model=make_llm(),
    tools=[],
    system_prompt=SUM_PROMPT,
)
