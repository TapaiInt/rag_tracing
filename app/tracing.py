import logging
import time
from functools import lru_cache

from langfuse import Langfuse

from app.config import get_settings

logger = logging.getLogger("rag_api.tracing")

COOLDOWN_SECONDS = 30


class Cooldown:
    """After a Langfuse call fails, skip that call for a while instead of waiting on it again."""

    def __init__(self, name: str, seconds: float = COOLDOWN_SECONDS):
        self.name = name
        self.seconds = seconds
        self.until = 0.0  # time.monotonic() value; 0 means "not tripped"

    def active(self) -> bool:
        return time.monotonic() < self.until

    def trip(self, reason: str) -> None:
        if not self.active():
            logger.warning("%s failed (%s). Skipping it for %ds.", self.name, reason, self.seconds)
        self.until = time.monotonic() + self.seconds

    def ok(self) -> None:
        if self.until:
            logger.info("%s works again.", self.name)
            self.until = 0.0


PROMPT_COOLDOWN = Cooldown("Langfuse prompt fetch")
TRACE_URL_COOLDOWN = Cooldown("Langfuse trace URL lookup")


@lru_cache
def get_langfuse() -> Langfuse:
    s = get_settings()
    return Langfuse(
        public_key=s.langfuse_public_key,
        secret_key=s.langfuse_secret_key.get_secret_value(),
        base_url=s.langfuse_base_url,
        environment=s.environment,
        release=s.app_version,
    )


def check_langfuse() -> bool:
    s = get_settings()
    try:
        get_langfuse().auth_check()
    except Exception as exc:
        logger.warning(
            "Langfuse check failed (%s). The app will keep running, but traces may be lost.",
            type(exc).__name__,
        )
        PROMPT_COOLDOWN.trip("Langfuse unreachable at startup")
        TRACE_URL_COOLDOWN.trip("Langfuse unreachable at startup")
        return False
    logger.info("Langfuse connected: %s (environment=%s, release=%s)",
                s.langfuse_base_url, s.environment, s.app_version)
    return True


def shutdown_langfuse() -> None:
    try:
        get_langfuse().shutdown()
        logger.info("Langfuse flushed and shut down")
    except Exception as exc:
        logger.warning("Langfuse shutdown failed (%s); some traces may be lost", type(exc).__name__)


def trace_url(trace_id: str | None) -> str | None:
    if not trace_id or TRACE_URL_COOLDOWN.active():
        return None
    try:
        url = get_langfuse().get_trace_url(trace_id=trace_id)
    except Exception as exc:
        TRACE_URL_COOLDOWN.trip(type(exc).__name__)
        return None
    TRACE_URL_COOLDOWN.ok()
    return url
