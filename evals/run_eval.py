"""F4.4: the eval job.

New finished traces -> judge each one -> save to SQLite -> push scores to Langfuse.
Safe to run any number of times: evaluated traces are skipped, and score IDs are fixed.
"""
import argparse
import logging
import time
from dataclasses import asdict

from langfuse import propagate_attributes
from langfuse.langchain import CallbackHandler

from app.config import get_settings
from app.tracing import get_langfuse
from evals import store
from evals.fetch import Sample, fetch_samples
from evals.heuristics import heuristic_scores
from evals.judges import JUDGE_VERSION, judge_all

logger = logging.getLogger("evals.run_eval")


def judge_scores(sample: Sample) -> list[dict]:
    """Run the three judges for one sample, traced in Langfuse as an 'eval-judge' trace."""
    s = get_settings()
    langfuse = get_langfuse()
    with langfuse.start_as_current_observation(
        name="eval-judge",
        as_type="evaluator",
        input={"trace_id": sample.trace_id, "question": sample.question, "answer": sample.answer},
    ) as span:
        with propagate_attributes(
            trace_name="eval-judge",
            tags=["eval", JUDGE_VERSION],
            metadata={"evaluated_trace_id": sample.trace_id, "judge_version": JUDGE_VERSION,
                      "judge_model": s.judge_model},
        ):
            handler = CallbackHandler(public_key=s.langfuse_public_key)
            results = judge_all(sample.question, sample.chunks, sample.answer, callbacks=[handler])
            span.update(output={name: r.score for name, r in results.items()})

    return [
        {"name": name, "value": r.score, "source": "judge",
         "judge_version": JUDGE_VERSION, "comment": r.reasoning}
        for name, r in results.items()
    ]


def push_scores(sample: Sample, scores: list[dict]) -> None:
    """Attach the scores to the original trace. Fixed IDs: a re-push replaces, never duplicates."""
    langfuse = get_langfuse()
    for score in scores:
        langfuse.create_score(
            name=score["name"],
            value=score["value"],
            data_type=score.get("data_type", "NUMERIC"),
            trace_id=sample.trace_id,
            score_id=f"{sample.trace_id}-{score['name']}",
            comment=score.get("comment"),
            metadata={"source": score["source"], "judge_version": score.get("judge_version")},
            timestamp=sample.trace_time,  # charts by when the user asked, not when we judged
        )

def backfill_heuristics(hours: float) -> int:
    """Add heuristic scores to traces that were judged before F4.5. Free: no judge calls."""
    conn = store.connect()
    done = store.evaluated_trace_ids(conn)
    samples, _ = fetch_samples(hours=hours)
    samples = [s for s in samples if s.trace_id in done]  # only already-judged traces
    for sample in samples:
        scores = heuristic_scores(sample)
        store.save_evaluation(conn, asdict(sample), scores)
        push_scores(sample, scores)
    get_langfuse().flush()
    print(f"Heuristic scores added to {len(samples)} already-evaluated trace(s)")
    store.summary(conn)
    conn.close()
    return 0


def run(hours: float, limit: int | None, dry_run: bool, max_errors: int) -> int:
    conn = store.connect()
    done = store.evaluated_trace_ids(conn)
    samples, skipped = fetch_samples(hours=hours, skip=done, limit=limit)
    print(f"{len(samples)} new trace(s) to evaluate, {len(done)} already in the store, {len(skipped)} skipped")
    for trace_id, reason in skipped:
        print(f"  SKIP {trace_id[:8]}  {reason}")
    if dry_run or not samples:
        conn.close()
        return 0

    ok = failed = errors_in_a_row = 0
    started = time.perf_counter()
    for i, sample in enumerate(samples, start=1):
        try:
            scores = judge_scores(sample) + heuristic_scores(sample)
        except Exception as exc:
            failed += 1
            errors_in_a_row += 1
            logger.warning("Judge failed for %s: %s: %s", sample.trace_id, type(exc).__name__, exc)
            if errors_in_a_row >= max_errors:
                print(f"Stopping: {errors_in_a_row} failures in a row (check OPENAI_API_KEY / network).")
                break
            continue
        errors_in_a_row = 0
        store.save_evaluation(conn, asdict(sample), scores)   # local first: the source for M5
        push_scores(sample, scores)                            # then Langfuse (queued, non-blocking)
        ok += 1
        values = "  ".join(f"{sc['name']}={sc['value']:.2f}" for sc in scores)
        print(f"  [{i}/{len(samples)}] {sample.trace_id[:8]}  {values}  {sample.question[:40]}")

    get_langfuse().flush()
    print(f"\nEvaluated {ok}, failed {failed} (failed ones are retried next run), "
          f"{time.perf_counter() - started:.0f}s")
    store.summary(conn)
    conn.close()
    return 1 if failed else 0


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Judge new rag-request traces and store the scores.")
    parser.add_argument("--hours", type=float, default=24, help="look back this many hours (default 24)")
    parser.add_argument("--limit", type=int, help="evaluate at most this many traces")
    parser.add_argument("--dry-run", action="store_true", help="only show what would be evaluated")
    parser.add_argument("--max-errors", type=int, default=3, help="stop after this many failures in a row")
    parser.add_argument("--heuristics-only", action="store_true",help="only add heuristic scores to traces judged earlier (free)")
    args = parser.parse_args()
    if args.heuristics_only:
        raise SystemExit(backfill_heuristics(args.hours))
    raise SystemExit(run(args.hours, args.limit, args.dry_run, args.max_errors))

if __name__ == "__main__":
    main()
