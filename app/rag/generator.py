import argparse

from functools import lru_cache

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

from app.config import get_settings, Settings
from app.rag.prompts import REFUSAL_TEXT, build_prompt, format_context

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

def generate(question: str, chunks: list[dict], callbacks: list[BaseCallbackHandler] | None = None) -> dict:
    s = get_settings()
    if not chunks:
        return {
            "answer": REFUSAL_TEXT,
            "refused": True,
            "model": s.llm_model,
            "finish_reason": "no_context",
            "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        }
    chain = build_prompt() | get_llm()
    message = chain.invoke(
        {
            "question": question,
            "context": format_context(chunks),
        },
        config={"callbacks": callbacks or []},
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


if __name__ == "__main__":
    main()