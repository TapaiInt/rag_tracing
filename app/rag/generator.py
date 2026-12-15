import argparse
from functools import lru_cache

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI
from langfuse.langchain import CallbackHandler  # F3.5
from langfuse.model import ChatPromptClient

from app.config import get_settings
from app.rag.prompts import REFUSAL_TEXT, build_prompt, format_context
from app.tracing import get_langfuse  # F3.5


@lru_cache
def get_llm() -> ChatOpenAI:
    s = get_settings()
    return ChatOpenAI(
        model=s.llm_model,
        api_key=s.openai_api_key,
        temperature=0,
        timeout=30,
        max_retries=2,
    )


def is_refusal(answer: str) -> bool:
    normalized = answer.replace("’", "'").strip().lower()
    return REFUSAL_TEXT.lower() in normalized


def generate(question: str, chunks: list[dict],
             callbacks: list[BaseCallbackHandler] | None = None,
             prompt: ChatPromptClient | None = None) -> dict:

    s = get_settings()
    if not chunks:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "model": s.llm_model,
            "finish_reason": "no_context",
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }

    # F3.5: make sure the client exists, then create a fresh handler for this call
    get_langfuse()
    handler = CallbackHandler(public_key=s.langfuse_public_key)

    chain = build_prompt(prompt) | get_llm()

    message = chain.invoke(
        {"context": format_context(chunks), "question": question},
        config={
            "run_name": "generate",
            "callbacks": [handler, *(callbacks or [])],
        },
    )

    answer = message.text.strip()
    usage = message.usage_metadata or {}
    return {
        "answer": answer,
        "refused": is_refusal(answer),
        "model": message.response_metadata.get("model_name", s.llm_model),
        "finish_reason": message.response_metadata.get("finish_reason"),
        "usage": {
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }


def main() -> None:
    from app.rag.reranker import rerank
    from app.rag.retriever import retrieve

    parser = argparse.ArgumentParser(description="Retrieve, rerank and answer one question.")
    parser.add_argument("question")
    args = parser.parse_args()

    chunks = rerank(args.question, retrieve(args.question))
    result = generate(args.question, chunks)
    print(result["answer"])
    print("-" * 60)
    print(f"model={result['model']}  finish_reason={result['finish_reason']}  refused={result['refused']}")
    print(f"tokens: {result['usage']}")
    get_langfuse().flush()  # F3.5: send traces before the script exits


if __name__ == "__main__":
    main()
