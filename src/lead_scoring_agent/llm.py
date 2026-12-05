import os

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
}


def provider_and_model() -> tuple[str, str]:
    """Read LLM_PROVIDER (gemini|openai|anthropic) and LLM_MODEL from the environment / .env."""
    load_dotenv()
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider not in DEFAULT_MODELS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}'. Choose from: {', '.join(DEFAULT_MODELS)}"
        )
    return provider, os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]


def make_rate_limiter() -> InMemoryRateLimiter:
    """Client-side throttle so we stay under the provider's requests-per-minute limit.

    LLM_REQUESTS_PER_MINUTE defaults to 12, safely below the Gemini free tier limit of 15 RPM.
    Raise it on a paid tier.
    """
    rpm = float(os.getenv("LLM_REQUESTS_PER_MINUTE", "12"))
    return InMemoryRateLimiter(
        requests_per_second=rpm / 60,
        check_every_n_seconds=0.1,
        max_bucket_size=1,  # no bursts: requests are spread evenly
    )


def get_llm(temperature: float = 0.0) -> BaseChatModel:
    """Build a chat model for the configured provider, throttled by a client-side rate limiter."""
    provider, model = provider_and_model()
    rate_limiter = make_rate_limiter()

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model, temperature=temperature, rate_limiter=rate_limiter)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model, temperature=temperature, rate_limiter=rate_limiter)

    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=model, temperature=temperature, rate_limiter=rate_limiter)
