import argparse
import json
import time

from langchain_core.callbacks import BaseCallbackHandler
from langfuse.model import ChatPromptClient

from app.config import get_settings
from app.rag.generator import generate
# from app.rag.prompts import PROMPT_VERSION
from app.rag.reranker import rerank
from app.rag.retriever import retrieve
from app.rag.vectorstore import load_index_meta
from app.rag.prompts import load_prompt, prompt_version

from langfuse import propagate_attributes
from app.tracing import get_langfuse, trace_url



def pipeline_config(prompt: ChatPromptClient) -> dict:
    s = get_settings()
    index_meta = load_index_meta()
    return {
        "app_version": s.app_version,
        "prompt_name": prompt.name,
        "prompt_version": prompt_version(prompt),
        "llm_model": s.llm_model,
        "embedding_model": s.embedding_model,
        "rerank_model": s.rerank_model,
        "top_k": s.top_k,
        "rerank_top_n": s.rerank_top_n,
        "chunk_size": index_meta.get("chunk_size"),
        "chunk_overlap": index_meta.get("chunk_overlap"),
        "index_version": index_meta.get("index_version"),
    }


def ms_since(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


def answer_question(question: str,
                    user_id: str | None = None,
                    session_id: str | None = None,
                    callbacks: list[BaseCallbackHandler] | None = None) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("question must not be empty")

    prompt = load_prompt()
    config = pipeline_config(prompt)
    langfuse = get_langfuse()

    with langfuse.start_as_current_observation(name="rag-request", input={"question": question}) as root:
        with propagate_attributes(
            trace_name="rag-request",
            user_id=user_id,
            session_id=session_id,
            metadata=config,
            tags=[f"prompt:{config['prompt_version']}", f"index:{config['index_version']}"],
        ):
            timings = {}
            started = time.perf_counter()

            step = time.perf_counter()
            candidates = retrieve(question)
            timings["retrieve"] = ms_since(step)

            step = time.perf_counter()
            context_chunks = rerank(question, candidates)
            timings["rerank"] = ms_since(step)

            step = time.perf_counter()
            generation = generate(question, context_chunks, callbacks=callbacks, prompt=prompt)
            timings["generate"] = ms_since(step)

            timings["total"] = ms_since(started)

            root.update(
                output={
                    "answer": generation["answer"],
                    "refused": generation["refused"],
                    "sources": [c["chunk_id"] for c in context_chunks],
                },
                metadata={"timings_ms": timings},
            )
            trace_id = langfuse.get_current_trace_id()

    return {
        "trace_id": trace_id,
        "question": question,
        "answer": generation["answer"],
        "refused": generation["refused"],
        "sources": [c["chunk_id"] for c in context_chunks],
        "retrieved": candidates,
        "reranked": context_chunks,
        "llm": {
            "model": generation["model"],
            "finish_reason": generation["finish_reason"],
            "usage": generation["usage"],
        },
        "timings_ms": timings,
        "config": config,
    }



def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full RAG pipeline for one question.")
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true", help="print the full result as JSON")
    parser.add_argument("--user-id", default="cli")
    args = parser.parse_args()

    result = answer_question(args.question, user_id=args.user_id)
    get_langfuse().flush()
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return

    print(result["answer"])
    print("-" * 60)
    print("sources:", ", ".join(result["sources"]) or "(none)")
    print("refused:", result["refused"])
    print("tokens: ", result["llm"]["usage"])
    print("timings:", result["timings_ms"])
    print("config: ", result["config"])
    print("trace:  ", trace_url(result["trace_id"]) or result["trace_id"])


if __name__ == "__main__":
    main()
