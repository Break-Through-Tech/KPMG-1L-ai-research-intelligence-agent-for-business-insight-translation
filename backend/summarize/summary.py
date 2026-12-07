import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

SUMMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DECISION_MODEL = os.getenv("DECISION_MODEL", SUMMARY_MODEL)
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "gemma-4-31b-it")


def get_api_key() -> str | None:
    """Single place for the Gemini key (GEMINI_API_KEY, or legacy API_KEY)."""
    return os.getenv("GEMINI_API_KEY") or os.getenv("API_KEY")


def get_llm_summarizer(model: str = SUMMARY_MODEL) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=model, temperature=0, api_key=get_api_key())


def get_llm_decider(model: str = DECISION_MODEL) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=model, temperature=0, api_key=get_api_key())
