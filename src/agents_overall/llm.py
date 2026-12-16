from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI

from agents_overall.schemas import NextAction
from agents_overall.settings import Settings


def create_llm(settings: Settings) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        api_key=settings.gemini_api_key.get_secret_value(),
        vertexai=False,
        timeout=30,
        max_retries=2,
    )


def create_decision_model(llm: ChatGoogleGenerativeAI) -> Runnable:
    return llm.with_structured_output(
        NextAction,
        method="json_schema",
        include_raw=True,
    )
