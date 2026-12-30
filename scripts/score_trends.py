"""F5.1: the numbers behind the Langfuse quality dashboard, read with the Metrics API.

One row per day: traffic, how much of it was scored, the average of each score, and cost.
Use it to check that the dashboard shows what you expect, or when you don't want to open the UI.
"""
import argparse
import json
from datetime import datetime, timedelta, timezone

from app.tracing import get_langfuse

TRACE_NAME = "rag-request"
SCORES = ("faithfulness", "context_relevance", "answer_relevance", "refusal", "top_rerank_score", "user_feedback")
SHORT = {"faithfulness": "faith", "context_relevance": "ctx_rel", "answer_relevance": "ans_rel",
         "refusal": "refusal", "top_rerank_score": "top_rr", "user_feedback": "thumbs"}


def query(view: str, metrics: list[dict], dimensions: list[str], filters: list[dict], days: int) -> list[dict]:
    """One Metrics API v2 call, grouped by UTC day. Empty days come back as rows with count 0."""
    now = datetime.now(timezone.utc)
    body = {
        "view": view,
        "dimensions": [{"field": d} for d in dimensions],
        "metrics": metrics,
        "filters": filters,
        "timeDimension": {"granularity": "day"},
        "fromTimestamp": (now - timedelta(days=days)).isoformat(),
        "toTimestamp": now.isoformat(),
        "config": {"row_limit": 1000},
    }
    return get_langfuse().api.metrics.metrics(query=json.dumps(body)).data


def eq(column: str, value) -> dict:
    kind = "boolean" if isinstance(value, bool) else "string"
    return {"column": column, "operator": "=", "value": value, "type": kind}


def collect(days: int) -> dict[str, dict]:
    """{day: {"traces": n, "scored": n, "<score>": avg, "app_cost": $, "eval_cost": $}}"""
    table: dict[str, dict] = {}

    # 1. traffic: root rag-request observations per day
    for r in query("observations", [{"measure": "count", "aggregation": "count"}], [],
                   [eq("traceName", TRACE_NAME), eq("isRootObservation", True)], days):
        if r["count_count"]:
            table.setdefault(r["time_dimension"], {})["traces"] = r["count_count"]

    # 2. scores on rag-request traces: average per name per day (BOOLEAN avg = rate of True)
    for r in query("scores-numeric",
                   [{"measure": "value", "aggregation": "avg"}, {"measure": "count", "aggregation": "count"}],
                   ["name"], [eq("traceName", TRACE_NAME)], days):
        if r["count_count"] and r["name"] in SCORES:
            day = table.setdefault(r["time_dimension"], {})
            day[r["name"]] = r["avg_value"]
            if r["name"] == "faithfulness":
                day["scored"] = r["count_count"]

    # 3. LLM cost: generations of the app vs. of the eval job
    for r in query("observations", [{"measure": "totalCost", "aggregation": "sum"}], ["traceName"],
                   [eq("type", "GENERATION")], days):
        if r["sum_totalCost"] and r["traceName"] in (TRACE_NAME, "eval-judge"):
            key = "app_cost" if r["traceName"] == TRACE_NAME else "eval_cost"
            table.setdefault(r["time_dimension"], {})[key] = r["sum_totalCost"]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily quality, traffic and cost from Langfuse.")
    parser.add_argument("--days", type=int, default=14, help="how many days back (default 14)")
    args = parser.parse_args()

    table = collect(args.days)
    print(f"Quality per day, last {args.days} days (UTC days, {TRACE_NAME} traces, by score timestamp)\n")
    header = f"{'day':10} {'traces':>6} {'scored':>6} " + " ".join(f"{SHORT[s]:>7}" for s in SCORES) \
             + f" {'app $':>9} {'eval $':>9}"
    print(header)
    print("-" * len(header))
    for day in sorted(table):
        row = table[day]
        cells = " ".join(f"{row[s]:7.2f}" if s in row else f"{'-':>7}" for s in SCORES)
        print(f"{day:10} {row.get('traces', 0):>6} {row.get('scored', 0):>6} {cells} "
              f"{row.get('app_cost', 0):9.5f} {row.get('eval_cost', 0):9.5f}")
    if not table:
        print("(no data in this window)")
    print("\nscored < traces: the eval job hasn't judged everything yet (2-minute rule, schedule, or failures).")


if __name__ == "__main__":
    main()
