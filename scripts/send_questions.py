import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = PROJECT_ROOT / "data" / "eval_questions.json"
LOGS_DIR = PROJECT_ROOT / "logs"


def load_questions(ids: list[str] | None, limit: int | None) -> list[dict]:
    questions = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    if ids:
        questions = [q for q in questions if q["id"] in ids]
    if limit:
        questions = questions[:limit]
    return questions


def check_answer(question: dict, data: dict) -> dict:
    expected = set(question["expected_sources"])
    got = {c["source"] for c in data["context"]}
    return {
        "source_hit": bool(expected & got) if expected else None,
        "refusal_ok": data["refused"] == (not expected),
    }


def send_one(client: httpx.Client, url: str, question: dict, session_id: str) -> dict:
    record = {"id": question["id"], "category": question["category"]}
    payload = {"question": question["question"], "user_id": "batch-sender", "session_id": session_id}
    started = time.perf_counter()
    try:
        response = client.post(f"{url}/ask", json=payload)
    except httpx.HTTPError as exc:
        return {**record, "status": "error", "error": type(exc).__name__}
    record["latency_ms"] = round((time.perf_counter() - started) * 1000)

    if response.status_code != 200:
        return {**record, "status": response.status_code, "error": response.text[:200]}

    data = response.json()
    return {
        **record,
        "status": 200,
        "trace_id": data.get("trace_id"),
        "refused": data["refused"],
        "sources": data["sources"],
        "total_tokens": data["usage"]["total_tokens"],
        **check_answer(question, data),
    }


def print_row(r: dict) -> None:
    if r["status"] != 200:
        print(f"  {r['id']}  {r['category']:<12} ERROR {r['status']}: {r.get('error', '')[:80]}")
        return
    hit = {True: "yes", False: "NO", None: "-"}[r["source_hit"]]
    ok = "ok" if r["refusal_ok"] else "WRONG"
    print(f"  {r['id']}  {r['category']:<12} source_hit={hit:<3} refusal={ok:<5} "
          f"tokens={r['total_tokens']:<5} {r['latency_ms']} ms")


def print_summary(results: list[dict]) -> None:
    answered = [r for r in results if r["status"] == 200]
    with_sources = [r for r in answered if r["source_hit"] is not None]
    print("\nSummary")
    print(f"  answered:      {len(answered)}/{len(results)}  (errors: {len(results) - len(answered)})")
    if with_sources:
        hits = sum(r["source_hit"] for r in with_sources)
        print(f"  source hit:    {hits}/{len(with_sources)}")
    if answered:
        refusal_ok = sum(r["refusal_ok"] for r in answered)
        print(f"  refusal ok:    {refusal_ok}/{len(answered)}")
        print(f"  total tokens:  {sum(r['total_tokens'] for r in answered)}")
        print(f"  avg latency:   {round(sum(r['latency_ms'] for r in answered) / len(answered))} ms")


def main() -> None:
    parser = argparse.ArgumentParser(description="Send the golden questions to the running API.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--delay", type=float, default=7.0, help="seconds between requests (Cohere trial: 10/min)")
    parser.add_argument("--repeat", type=int, default=1, help="send the whole set this many times")
    parser.add_argument("--ids", nargs="*", help="only these question ids, e.g. --ids q01 q13")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--save", action="store_true", help="save results to logs/<session_id>.jsonl")
    args = parser.parse_args()

    questions = load_questions(args.ids, args.limit)
    if not questions:
        raise SystemExit("No questions selected.")
    session_id = datetime.now().strftime("batch-%Y%m%d-%H%M%S")

    with httpx.Client(timeout=60) as client:
        try:
            health = client.get(f"{args.url}/health").json()
        except httpx.HTTPError:
            raise SystemExit(f"API not reachable at {args.url}. Start it: uvicorn app.main:app --port 8000")
        print(f"API ok: index_version={health['index_version']}, chunks={health['chunks_in_index']}")
        print(f"Sending {len(questions)} questions x {args.repeat} (session_id={session_id})")

        results = []
        total = len(questions) * args.repeat
        for round_no in range(args.repeat):
            for question in questions:
                result = send_one(client, args.url, question, session_id)
                result["round"] = round_no + 1
                results.append(result)
                print_row(result)
                if len(results) < total:
                    time.sleep(args.delay)

    print_summary(results)

    if args.save:
        LOGS_DIR.mkdir(exist_ok=True)
        path = LOGS_DIR / f"{session_id}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(f"\nSaved {len(results)} results to {path}")


if __name__ == "__main__":
    main()
