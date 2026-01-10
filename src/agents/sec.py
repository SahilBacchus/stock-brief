from langchain.agents import create_agent
from llm import make_llm
from tools.sec_parser import retrieve_company_facts


SEC_PROMPT = """You are a SEC financial expert.
Describe trends, assess financial health, and identify warning signs.
Use SECData tool as needed.
"""

sec_agent = create_agent(
    model=make_llm(),
    tools=[retrieve_company_facts],
    system_prompt=SEC_PROMPT,
)
