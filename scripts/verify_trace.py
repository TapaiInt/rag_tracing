import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone

from app.tracing import get_langfuse, trace_url

FIELDS = "basic,io,metadata,model,usage,prompt,trace_context"
CONFIG_KEYS = ("app_version", "prompt_name", "prompt_version", "llm_model", "embedding_model",
               "rerank_model", "top_k", "rerank_top_n", "chunk_size", "chunk_overlap", "index_version")

results: list[tuple[str, str, str]] = []


def check(status: str, label: str, detail: str = "") -> None:
    results.append((status, label, detail))


def parse(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def latest_trace_id() -> str:
    roots = get_langfuse().api.observations.get_many(
        name="rag-request", is_root_observation=True, limit=1, fields="basic")
    if not roots.data:
        raise SystemExit("No rag-request traces found. Run the pipeline or /ask first.")
    return roots.data[0].trace_id


def fetch_observations(trace_id: str, wait: int) -> dict:
    deadline = time.monotonic() + wait
    while True:
        page = get_langfuse().api.observations.get_many(trace_id=trace_id, limit=100, fields=FIELDS)
        by_name = {o.name: o for o in page.data}
        root = by_name.get("rag-request")
        settled = root is not None and datetime.now(timezone.utc) - root.start_time > timedelta(minutes=2)
        if "ChatOpenAI" in by_name or settled or time.monotonic() >= deadline:
            return by_name
        print("  waiting for ingestion ...")
        time.sleep(3)


def verify(obs: dict) -> None:
    root = obs.get("rag-request")
    retrieve, rerank = obs.get("retrieve"), obs.get("rerank")
    generate, llm = obs.get("generate"), obs.get("ChatOpenAI")

    # 0. structure
    missing = [n for n in ("rag-request", "retrieve", "rerank", "generate", "ChatOpenAI") if n not in obs]
    if missing:
        check("FAIL", "0. trace tree", f"missing: {', '.join(missing)}")
        return
    wrong_parent = [o.name for o in (retrieve, rerank, generate) if o.parent_observation_id != root.id]
    check("FAIL" if wrong_parent else "PASS", "0. trace tree",
          f"not under rag-request: {wrong_parent}" if wrong_parent else "retrieve, rerank, generate under rag-request")

    # 1. retrieved chunks with scores
    chunks = parse(retrieve.output) or []
    scored = [c for c in chunks if c.get("chunk_id") and isinstance(c.get("vector_score"), (int, float))]
    check("PASS" if chunks and len(scored) == len(chunks) else "FAIL", "1. retrieved chunks + scores",
          f"{len(chunks)} chunks, top {chunks[0]['chunk_id']} ({chunks[0]['vector_score']})" if chunks else "no chunks")

    # 2. reranked order
    rr = parse(rerank.output) or {}
    kept = rr.get("reranked", [])
    order = ", ".join(f"{c['chunk_id']} ({c['vector_rank']}->{c['rerank_rank']})" for c in kept)
    check("PASS" if kept and all("rerank_rank" in c and "vector_rank" in c for c in kept) else "FAIL",
          "2. reranked order", f"{order}; dropped {len(rr.get('dropped', []))}")

    # 3. exact prompt, and it contains the reranked chunks
    messages = parse(llm.input) or []
    system = next((m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "system"), "")
    absent = [c["chunk_id"] for c in kept if f"[{c['chunk_id']}]" not in system]
    check("FAIL" if not system or absent else "PASS", "3. exact prompt sent",
          f"chunks missing from prompt: {absent}" if absent else f"{len(messages)} messages, all {len(kept)} reranked chunks in context")

    # 4. response matches the API answer
    content = (parse(llm.output) or {}).get("content", "").strip()
    answer = (parse(root.output) or {}).get("answer", "")
    check("PASS" if content and content == answer else "FAIL", "4. response",
          content[:70] + ("..." if len(content) > 70 else "") if content == answer else "LLM output differs from root answer")

    # 5. tokens and cost
    usage = llm.usage_details or {}
    cost = llm.total_cost or 0
    check("PASS" if usage.get("total", 0) > 0 and cost > 0 else "FAIL", "5. tokens + cost",
          f"{usage.get('input')} in / {usage.get('output')} out, ${cost:.6f} ({llm.model})")

    # 6. prompt version
    meta = root.metadata or {}
    if llm.prompt_name:
        same = meta.get("prompt_version") == f"v{llm.prompt_version}"
        check("PASS" if same else "FAIL", "6. prompt version linked",
              f"{llm.prompt_name} v{llm.prompt_version}" + ("" if same else f" but metadata says {meta.get('prompt_version')}"))
    else:
        check("WARN", "6. prompt version linked",
              f"not linked; metadata prompt_version={meta.get('prompt_version')} (fallback? run scripts.push_prompt)")

    # extras
    absent_keys = [k for k in CONFIG_KEYS if k not in meta]
    check("FAIL" if absent_keys else "PASS", "   trace metadata",
          f"missing {absent_keys}" if absent_keys else f"{len(CONFIG_KEYS)} config keys, tags {root.tags}")
    check("PASS" if root.user_id else "INFO", "   user / session",
          f"user={root.user_id or '-'} session={root.session_id or '-'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that a trace answers every Part A question.")
    parser.add_argument("trace_id", nargs="?", help="default: the latest rag-request trace")
    parser.add_argument("--wait", type=int, default=30, help="seconds to wait for ingestion")
    args = parser.parse_args()

    trace_id = args.trace_id or latest_trace_id()
    print(f"Trace {trace_id}")
    obs = fetch_observations(trace_id, args.wait)
    if not obs:
        raise SystemExit("Trace not found (yet). Check the ID, or wait and retry.")
    verify(obs)

    scores = get_langfuse().api.scores.get_many(trace_id=trace_id, limit=50).data
    check("INFO", "   scores", ", ".join(f"{s.name}={s.value}" for s in scores) or "none yet")

    for status, label, detail in results:
        print(f"  [{status:<4}] {label:<32} {detail}")
    print(f"  {trace_url(trace_id) or ''}")
    sys.exit(1 if any(status == "FAIL" for status, _, _ in results) else 0)


if __name__ == "__main__":
    main()
