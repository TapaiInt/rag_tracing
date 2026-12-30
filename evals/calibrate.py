"""F4.7: check the LLM judge against your own labels.

  python -m evals.calibrate label    # grade traces yourself, blind (you never see the judge's score)
  python -m evals.calibrate report   # compare: agreement, bias, kappa, worst disagreements

Labels live in data/human_labels.jsonl (committed to git), NOT in eval_results.db,
because the database is disposable and your labels are not.
"""
import argparse
import json
import textwrap
from datetime import datetime, timezone

from app.config import PROJECT_ROOT
from app.rag.prompts import format_context
from evals import store
from evals.fetch import SkipTrace, build_sample, fetch_children
from evals.judges import METRICS

LABELS_FILE = PROJECT_ROOT / "data" / "human_labels.jsonl"
GOOD = 4  # a raw score of 4 or 5 counts as "good" for the pass/fail comparison


# --- labels file -------------------------------------------------------------

def load_labels() -> dict[tuple[str, str], int]:
    """{(trace_id, metric): raw 1-5}. A later line for the same key wins (you changed your mind)."""
    labels = {}
    if LABELS_FILE.exists():
        for line in LABELS_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                labels[(row["trace_id"], row["metric"])] = row["raw_score"]
    return labels


def append_label(trace_id: str, metric: str, raw_score: int) -> None:
    LABELS_FILE.parent.mkdir(exist_ok=True)
    row = {"trace_id": trace_id, "metric": metric, "raw_score": raw_score,
           "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with open(LABELS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


# --- labeling ------------------------------------------------------------------

def ask(metric_name: str) -> int | str:
    metric = METRICS[metric_name]
    print(f"\n  {metric.name}: {metric.definition}")
    for line in metric.rubric.splitlines():
        print(f"    {line}")
    while True:
        answer = input(f"  your grade for {metric.name} [1-5, s=skip trace, q=quit]: ").strip().lower()
        if answer in {"1", "2", "3", "4", "5"}:
            return int(answer)
        if answer in {"s", "q"}:
            return answer
        print("  please type 1-5, s or q")


def label(n: int) -> None:
    labels = load_labels()
    conn = store.connect()
    rows = conn.execute("SELECT trace_id FROM evaluations ORDER BY random()").fetchall()
    conn.close()
    todo = [r["trace_id"] for r in rows
            if any((r["trace_id"], m) not in labels for m in METRICS)][:n]
    print(f"{len(todo)} trace(s) to label ({len(labels)} labels so far, file: {LABELS_FILE.name})")

    for i, trace_id in enumerate(todo, start=1):
        children = fetch_children(trace_id)
        try:
            sample = build_sample(children["rag-request"], children)
        except (KeyError, SkipTrace) as exc:
            print(f"\n[{i}/{len(todo)}] {trace_id[:8]}: can't load ({exc}), skipped")
            continue

        print("\n" + "=" * 78)
        print(f"[{i}/{len(todo)}] trace {trace_id}")
        print(f"\nQUESTION:\n  {sample.question}")
        print("\nCONTEXT (what the LLM saw):")
        print(textwrap.indent(format_context(sample.chunks) or "(no context was retrieved)", "  "))
        print(f"\nANSWER:\n  {sample.answer}")

        for metric_name in METRICS:
            if (trace_id, metric_name) in labels:
                continue
            grade = ask(metric_name)
            if grade == "q":
                print("Saved. Bye.")
                return
            if grade == "s":
                break
            append_label(trace_id, metric_name, grade)
    print("\nDone. Now run: python -m evals.calibrate report")


# --- report --------------------------------------------------------------------

def cohen_kappa(pairs: list[tuple[bool, bool]]) -> float | None:
    """Agreement on good/bad, corrected for the agreement you'd get by chance. 1 = perfect, 0 = chance."""
    n = len(pairs)
    if n == 0:
        return None
    observed = sum(a == b for a, b in pairs) / n
    p_judge = sum(a for a, _ in pairs) / n
    p_human = sum(b for _, b in pairs) / n
    expected = p_judge * p_human + (1 - p_judge) * (1 - p_human)
    if expected == 1:
        return None  # everyone said the same thing every time: kappa is undefined
    return (observed - expected) / (1 - expected)


def report(show: int) -> int:
    labels = load_labels()
    conn = store.connect()
    judged = {(r["trace_id"], r["name"]): (r["value"], r["comment"], r["judge_version"])
              for r in conn.execute("SELECT trace_id, name, value, comment, judge_version FROM scores "
                                    "WHERE source = 'judge'")}
    questions = {r["trace_id"]: r["question"] for r in conn.execute("SELECT trace_id, question FROM evaluations")}
    conn.close()

    print(f"{len(labels)} human labels, file {LABELS_FILE.name}\n")
    print(f"{'metric':18} {'n':>3} {'exact':>6} {'within1':>8} {'bias':>6} {'kappa':>6}  verdict")
    disagreements = []
    needs_work = False
    for metric_name in METRICS:
        pairs = []  # (judge raw, human raw)
        for (trace_id, name), human in labels.items():
            if name == metric_name and (trace_id, name) in judged:
                value, comment, version = judged[(trace_id, name)]
                judge = round(value * 4 + 1)  # back from 0-1 to 1-5
                pairs.append((judge, human))
                if abs(judge - human) >= 2:
                    disagreements.append((abs(judge - human), metric_name, trace_id, judge, human, comment))
        n = len(pairs)
        if n == 0:
            print(f"{metric_name:18} {0:>3}  (no labels yet)")
            continue
        exact = sum(j == h for j, h in pairs) / n
        within1 = sum(abs(j - h) <= 1 for j, h in pairs) / n
        bias = sum(j - h for j, h in pairs) / n  # > 0: the judge is more generous than you
        kappa = cohen_kappa([(j >= GOOD, h >= GOOD) for j, h in pairs])
        ok = n >= 20 and within1 >= 0.8 and abs(bias) <= 0.5 and (kappa is None or kappa >= 0.4)
        needs_work |= not ok
        verdict = "trust" if ok else ("too few labels" if n < 20 else "check the rubric")
        kappa_text = f"{kappa:6.2f}" if kappa is not None else "     -"
        print(f"{metric_name:18} {n:>3} {exact:6.0%} {within1:8.0%} {bias:+6.2f} {kappa_text}  {verdict}")

    if disagreements:
        print(f"\nBiggest disagreements (judge vs you, off by 2 or more), top {show}:")
        for gap, metric_name, trace_id, judge, human, comment in sorted(disagreements, reverse=True)[:show]:
            print(f"\n  {metric_name}  judge {judge} / you {human}  trace {trace_id}")
            print(f"    Q: {questions.get(trace_id, '')[:90]}")
            print(f"    judge said: {(comment or '')[:200]}")
    return 1 if needs_work else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate the LLM judge against your own labels.")
    sub = parser.add_subparsers(dest="command", required=True)
    p_label = sub.add_parser("label", help="grade traces yourself (blind)")
    p_label.add_argument("-n", type=int, default=10, help="how many traces this session (default 10)")
    p_report = sub.add_parser("report", help="compare the judge with your labels")
    p_report.add_argument("--show", type=int, default=5, help="how many disagreements to print")
    args = parser.parse_args()
    if args.command == "label":
        label(args.n)
    else:
        raise SystemExit(report(args.show))


if __name__ == "__main__":
    main()
