import zipfile
import json
from pathlib import Path

from langchain_core.tools import tool



# === Paths === #
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SEC_DIR = DATA_DIR / "sec"

TICKERS_FILE = SEC_DIR / "company_tickers.json"
ZIP_PATH = SEC_DIR / "companyfacts.zip"



# === Helper Functions === #
def load_tickers() -> dict:
    """Load ticker-to-CIK mapping once"""
    with TICKERS_FILE.open("r") as f:
        ticker_data = json.load(f)
    return {v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in ticker_data.values()}


def get_cik_from_ticker(ticker: str) -> str:
    """Return the 10-digit CIK string for a given ticker"""
    cik = load_tickers().get(ticker.upper())
    if not cik:
        raise ValueError(f"Ticker '{ticker}' not found.")
    return cik



# === Tool Definitions === #
@tool
def retrieve_company_facts(ticker: str, fact_name: str = "Assets", last_n: int = 5) -> str:
    """
    Retrieves the last N financial facts from SEC data (companyfacts.zip) for a company in structured JSON.
    
    Args:
        ticker (str): Stock ticker symbol.
        fact_name (str): Financial fact to retrieve (e.g., "Assets", "Revenues").
        last_n (int): Number of most recent entries to return.
    
    Returns:
        str: JSON string with requested facts
    """
    cik = get_cik_from_ticker(ticker)
    target_file = f"CIK{cik}.json"

    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"{ZIP_PATH} does not exist.")

    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        if target_file not in z.namelist():
            raise KeyError(f"CIK {cik} not found in archive.")

        with z.open(target_file) as f:
            data = json.load(f)
            facts = data.get("facts", {}).get("us-gaap", {}).get(fact_name, {})
            usd_facts = facts.get("units", {}).get("USD", [])

            # Select last N entries
            recent_facts = usd_facts[-last_n:]

            result = {
                "ticker": ticker.upper(),
                "cik": cik,
                "fact_name": fact_name,
                "description": facts.get("description", ""),
                "facts": recent_facts
            }

            return json.dumps(result, indent=2)





# === Example usage === #
if __name__ == "__main__":
    rev = retrieve_company_facts("BAM", "Revenues")
    print("Revenue JSON:\n", rev)

    assets = retrieve_company_facts("NVDA", "Assets")
    print("Assets JSON:\n", assets)

