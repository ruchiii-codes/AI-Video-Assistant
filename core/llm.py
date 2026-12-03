from langchain_groq import ChatGroq

MODEL = "openai/gpt-oss-120b"


def get_llm(temperature: float = 0.3):
    return ChatGroq(model=MODEL, temperature=temperature, max_retries=6)
