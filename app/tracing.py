import logging
from functools import lru_cache

from langfuse import Langfuse

from app.config import get_settings

logger = logging.getLogger("rag_api.tracing")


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
    if not trace_id:
        return None
    try:
        return get_langfuse().get_trace_url(trace_id=trace_id)
    except Exception:
        return None
