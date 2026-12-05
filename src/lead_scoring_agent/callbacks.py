import logging

from langchain_core.callbacks import BaseCallbackHandler

# Loggers where provider SDKs report a retry before sleeping (429, 5xx, network errors).
SDK_RETRY_LOGGERS = ("google_genai._api_client", "openai._base_client", "anthropic._base_client")


class ErrorCounter(BaseCallbackHandler):
    """LangChain callback: collects LLM calls that failed for good (after the SDK gave up retrying)."""

    def __init__(self) -> None:
        self.errors: list[str] = []

    def on_llm_error(self, error: BaseException, **kwargs) -> None:
        self.errors.append(f"{type(error).__name__}: {error}"[:200])


class RetryLogCollector(logging.Handler):
    """Logging handler: collects the retry messages provider SDKs write before each backoff sleep.

    Use as a context manager around one lead so retries are attributed to that lead:

        with RetryLogCollector() as retries:
            graph.invoke(...)
        retries.messages  # ["Retrying ... in 4.2 seconds as it raised ClientError: 429 ...", ...]
    """

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if "retry" in record.getMessage().lower():
            self.messages.append(record.getMessage()[:300])

    def __enter__(self) -> "RetryLogCollector":
        for name in SDK_RETRY_LOGGERS:
            logger = logging.getLogger(name)
            logger.setLevel(logging.INFO)
            logger.addHandler(self)
        return self

    def __exit__(self, *exc) -> None:
        for name in SDK_RETRY_LOGGERS:
            logging.getLogger(name).removeHandler(self)
