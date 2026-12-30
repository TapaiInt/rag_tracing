"""F4.3: read finished rag-request traces from Langfuse and turn them into evaluation samples.

A sample holds exactly what the judges need (question, chunks, answer) plus what the
results store needs (time, user, cost, config).
"""
import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from app.config import get_settings
from app.tracing import get_langfuse

TRACE_NAME = "rag-request"
MIN_AGE = timedelta(minutes=2)   # younger traces may still be arriving
PAGE_SIZE = 100
ROOT_FIELDS = "basic,io,metadata"
CHILD_FIELDS = "basic,io,usage"


@dataclass
class Sample:
    trace_id: str
    trace_time: datetime
    question: str
    answer: str
    refused: bool
    chunks: list[dict]            # reranked chunks, with text: what the LLM saw
    config: dict
    user_id: str | None = None
    session_id: str | None = None
    latency_ms: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    top_rerank_score: float | None = None
    retrieved_ids: list[str] = field(default_factory=list)


class SkipTrace(Exception):
    """This trace can't be evaluated; the message says why."""


def parse(value):
    """Langfuse returns input/output as JSON strings."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def list_roots(since: datetime, until: datetime) -> list:
    """All rag-request root observations that started in [since, until), oldest first."""
    api = get_langfuse().api
    roots, cursor = [], None
    while True:
        page = api.observations.get_many(
            name=TRACE_NAME,
            is_root_observation=True,
            environment=get_settings().environment,
            from_start_time=since,
            to_start_time=until,
            fields=ROOT_FIELDS,
            limit=PAGE_SIZE,
            cursor=cursor,
        )
        roots.extend(page.data)
        cursor = page.meta.cursor
        if not cursor:
            break
    return sorted(roots, key=lambda o: o.start_time)


def fetch_children(trace_id: str) -> dict:
    page = get_langfuse().api.observations.get_many(trace_id=trace_id, fields=CHILD_FIELDS, limit=100)
    return {o.name: o for o in page.data}


def config_from(metadata: dict) -> dict:
    """Keep our own flat config keys; drop timings_ms.* and resourceAttributes.* (they contain a dot)."""
    return {k: v for k, v in (metadata or {}).items() if "." not in k}


def build_sample(root, children: dict) -> Sample:
    output = parse(root.output)
    if root.level == "ERROR" or not isinstance(output, dict) or "answer" not in output:
        raise SkipTrace(f"no answer (level={root.level}): the request failed")
    question = (parse(root.input) or {}).get("question")
    if not question:
        raise SkipTrace("no question in root input")

    retrieve = children.get("retrieve")
    if retrieve is None:
        raise SkipTrace("no retrieve span (trace from before F3.3?)")
    retrieved = parse(retrieve.output) or []
    text_by_id = {c["chunk_id"]: c.get("text", "") for c in retrieved}

    rerank = children.get("rerank")
    if rerank is None and retrieved:
        raise SkipTrace("no rerank span (trace from before F3.4?)")
    reranked = (parse(rerank.output) or {}).get("reranked", []) if rerank else []
    chunks = [{**c, "text": text_by_id.get(c["chunk_id"], "")} for c in reranked]
    if any(not c["text"] for c in chunks):
        raise SkipTrace("reranked chunk without text in retrieve output")

    llm = children.get("ChatOpenAI")   # missing when there was no context (no LLM call)
    usage = (llm.usage_details or {}) if llm else {}
    meta = root.metadata or {}

    return Sample(
        trace_id=root.trace_id,
        trace_time=root.start_time,
        question=question,
        answer=output["answer"],
        refused=bool(output.get("refused")),
        chunks=chunks,
        config=config_from(meta),
        user_id=root.user_id or None,
        session_id=root.session_id or None,
        latency_ms=meta.get("timings_ms.total"),
        total_tokens=usage.get("total", 0),
        cost_usd=(llm.total_cost or 0.0) if llm else 0.0,
        top_rerank_score=chunks[0]["rerank_score"] if chunks else None,
        retrieved_ids=[c["chunk_id"] for c in retrieved],
    )


def fetch_samples(hours: float = 24, skip: set[str] | None = None,
                  limit: int | None = None) -> tuple[list[Sample], list[tuple[str, str]]]:
    """Samples for finished traces from the last `hours`, minus the trace IDs in `skip`.

    Returns (samples, skipped), where skipped is a list of (trace_id, reason).
    """
    now = datetime.now(timezone.utc)
    roots = list_roots(since=now - timedelta(hours=hours), until=now - MIN_AGE)
    skip = skip or set()
    samples, skipped = [], []
    for root in roots:
        if root.trace_id in skip:
            continue
        if limit is not None and len(samples) >= limit:
            break
        try:
            samples.append(build_sample(root, fetch_children(root.trace_id)))
        except SkipTrace as exc:
            skipped.append((root.trace_id, str(exc)))
    return samples, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Show the evaluation samples the eval job would get.")
    parser.add_argument("--hours", type=float, default=24, help="look back this many hours (default 24)")
    parser.add_argument("--limit", type=int, help="stop after this many samples")
    parser.add_argument("--show", action="store_true", help="print the newest sample in full")
    args = parser.parse_args()

    samples, skipped = fetch_samples(hours=args.hours, limit=args.limit)
    print(f"{len(samples)} sample(s), {len(skipped)} skipped, last {args.hours:g}h "
          f"(env={get_settings().environment}, traces younger than {MIN_AGE} wait)")
    for s in samples:
        print(f"  {s.trace_time:%Y-%m-%d %H:%M} {s.trace_id[:8]}  chunks={len(s.chunks)} "
              f"refused={s.refused!s:5} prompt={s.config.get('prompt_version')}  {s.question[:50]}")
    for trace_id, reason in skipped:
        print(f"  SKIP {trace_id[:8]}  {reason}")
    if args.show and samples:
        s = samples[-1]
        print(json.dumps({**s.__dict__, "trace_time": s.trace_time.isoformat(),
                          "chunks": [{**c, "text": c["text"][:80] + "..."} for c in s.chunks]},
                         indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
