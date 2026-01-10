from langchain_ollama import ChatOllama
from langchain_core.tracers.stdout import ConsoleCallbackHandler

console_cb = ConsoleCallbackHandler()

def make_llm():
    return ChatOllama(
        model="qwen3:8b",
        temperature=0.2,
        callbacks=[console_cb]  # Log tool usage
    )