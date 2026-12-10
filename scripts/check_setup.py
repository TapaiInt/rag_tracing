import sys

import cohere 
import httpx
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langfuse import get_client

from app.config import Settings, get_settings

def check_langfuse_server(s: Settings) -> str:
    response = httpx.get(f"{s.langfuse_base_url}/api/public/health", timeout=5)
    response.raise_for_status()
    return f"server {responsejson().get('version')} is healthy at {s.langfuse_base_url}"

def check_langfuse_keys(s: Settings) -> str:
    if not get_client().auth_check():
        raise RuntimeError("Langfuse rejected the public/secret key pair")
    return "public/secret key pair accepted"

def check_openai_chat(s: Settings) -> str:
    llm = ChatOpenAI(
        model=s.llm_model,
        api_key=s.openai_api_key,
        temperature=0,
    )
    message = llm.invoke("Reply with exactly one word: pong")
    usage = message.usage_metadata or {} 
    return (
        f"{s.llm_model} replied {message.content!r} "
        f"(input tokens={usage.get('input_tokens')}, output tokens={usage.get('output_tokens')})"
    )

def check_openai_embeddings(s: Settings) -> str:
    embeddings = OpenAIEmbeddings(model=s.embedding_model, api_key=s.openai_api_key)
    vector = embeddings.embed_query("hello world")
    return f"{s.embedding_model} returned a vector of {len(vector)} numbers"


def check_cohere_rerank(s: Settings) -> str:
    client = cohere.ClientV2(api_key=s.cohere_api_key.get_secret_value())
    documents = [
        "Berlin is the capital of Germany.",
        "Paris is the capital of France.",
        "Bananas are yellow.",
    ]
    response = client.rerank(
        model=s.rerank_model,
        query="What is the capital of France?",
        documents=documents,
        top_n=2,
    )
    best = response.results[0]
    return f"{s.rerank_model} ranked first: {documents[best.index]!r} (score {best.relevance_score:.3f})"


def check_langfuse_trace(s: Settings) -> str:
    langfuse = get_client()
    with langfuse.start_as_current_observation(name="smoke-test", input={"check": "setup"}) as span:
        span.update(output={"status": "ok"})
        trace_id = langfuse.get_current_trace_id()
    langfuse.flush()
    return f"trace sent, open it: {langfuse.get_trace_url(trace_id=trace_id)}"


def short_error(exc: Exception) -> str:
    status = getattr(exc, "status_code", None)
    detail = getattr(exc, "body", None) or exc
    prefix = f"{type(exc).__name__} (HTTP {status})" if status else type(exc).__name__
    return f"{prefix}: {str(detail)[:200]}"


CHECKS = [
    ("Langfuse server", check_langfuse_server),
    ("Langfuse keys", check_langfuse_keys),
    ("OpenAI chat", check_openai_chat),
    ("OpenAI embeddings", check_openai_embeddings),
    ("Cohere rerank", check_cohere_rerank),
    ("Langfuse trace", check_langfuse_trace),
]


def main() -> None:
    settings = get_settings()
    failed = 0
    for name, check in CHECKS:
        try:
            print(f"[ OK ] {name}: {check(settings)}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}: {short_error(exc)}")
    get_client().shutdown()

    if failed:
        print(f"\n{failed} of {len(CHECKS)} checks failed.")
        sys.exit(1)
    print(f"\nAll {len(CHECKS)} checks passed.")


if __name__ == "__main__":
    main()