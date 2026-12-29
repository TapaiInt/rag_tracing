"""F4.2: local results store (SQLite).

One row per evaluated trace (with its time and config), one row per score.
Primary keys make writes idempotent: saving the same trace twice updates it, never duplicates it.
"""
import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.config import PROJECT_ROOT, get_settings

SCHEMA_VERSION = 1

# The config keys the pipeline puts on every trace (F3.2 / F3.6 pipeline_config).
CONFIG_FIELDS = (
    "app_version", "prompt_name", "prompt_version", "llm_model", "embedding_model",
    "rerank_model", "top_k", "rerank_top_n", "chunk_size", "chunk_overlap", "index_version",
)

# Everything we keep about one evaluated trace, besides the config.
TRACE_FIELDS = (
    "trace_id", "trace_time", "user_id", "session_id", "question", "answer",
    "refused", "latency_ms", "total_tokens", "cost_usd",
)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS evaluations (
    trace_id      TEXT PRIMARY KEY,
    trace_time    TEXT NOT NULL,          -- when the user asked (UTC, ISO 8601)
    evaluated_at  TEXT NOT NULL,          -- when the eval job judged it
    user_id       TEXT,
    session_id    TEXT,
    question      TEXT NOT NULL,
    answer        TEXT NOT NULL,
    refused       INTEGER,                -- 0 / 1
    latency_ms    INTEGER,
    total_tokens  INTEGER,
    cost_usd      REAL,
    {", ".join(f"{name} TEXT" for name in CONFIG_FIELDS)},
    config_json   TEXT NOT NULL           -- the full metadata, in case we add keys later
);

CREATE TABLE IF NOT EXISTS scores (
    trace_id      TEXT NOT NULL REFERENCES evaluations(trace_id) ON DELETE CASCADE,
    name          TEXT NOT NULL,          -- faithfulness, refusal, ...
    value         REAL NOT NULL,          -- always 0..1
    source        TEXT NOT NULL,          -- judge / heuristic
    judge_version TEXT,                   -- NULL for heuristics
    comment       TEXT,                   -- judge reasoning
    created_at    TEXT NOT NULL,
    PRIMARY KEY (trace_id, name)
);

CREATE INDEX IF NOT EXISTS idx_evaluations_time ON evaluations(trace_time);

CREATE VIEW IF NOT EXISTS score_rows AS
SELECT s.trace_id, s.name, s.value, s.source, s.judge_version,
       e.trace_time, e.user_id, e.refused, e.latency_ms, e.total_tokens, e.cost_usd,
       {", ".join(f"e.{name}" for name in CONFIG_FIELDS)}
FROM scores s JOIN evaluations e USING (trace_id);
"""


def utc_iso(value: datetime | str | None = None) -> str:
    """One timestamp format everywhere, so text sorting = time sorting."""
    if value is None:
        value = datetime.now(timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError(f"timestamp without timezone: {value!r}")
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def db_path() -> Path:
    path = Path(get_settings().eval_db_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version not in (0, SCHEMA_VERSION):
        raise RuntimeError(f"{path or db_path()} has schema v{version}, code expects v{SCHEMA_VERSION}. "
                           "Delete the file and rerun the eval job.")
    conn.executescript(SCHEMA)
    conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    return conn


def evaluated_trace_ids(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT trace_id FROM evaluations")}


def save_evaluation(conn: sqlite3.Connection, trace: dict, scores: list[dict]) -> None:
    """Save one trace and all its scores in one transaction: all or nothing."""
    config = trace.get("config") or {}
    row = {name: trace.get(name) for name in TRACE_FIELDS}
    row["trace_time"] = utc_iso(trace["trace_time"])
    row["refused"] = None if row["refused"] is None else int(bool(row["refused"]))
    row["evaluated_at"] = utc_iso()
    row.update({name: None if config.get(name) is None else str(config[name]) for name in CONFIG_FIELDS})
    row["config_json"] = json.dumps(config, sort_keys=True, default=str)

    columns = list(row)
    updates = ", ".join(f"{c} = excluded.{c}" for c in columns if c != "trace_id")
    now = utc_iso()
    with conn:  # commits at the end, rolls back on any error
        conn.execute(
            f"INSERT INTO evaluations ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))}) "
            f"ON CONFLICT(trace_id) DO UPDATE SET {updates}",
            [row[c] for c in columns],
        )
        for s in scores:
            value = float(s["value"])
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"score {s['name']}={value} is outside 0..1")
            conn.execute(
                "INSERT INTO scores (trace_id, name, value, source, judge_version, comment, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(trace_id, name) DO UPDATE SET value = excluded.value, source = excluded.source, "
                "judge_version = excluded.judge_version, comment = excluded.comment, created_at = excluded.created_at",
                (row["trace_id"], s["name"], value, s["source"], s.get("judge_version"), s.get("comment"), now),
            )


def summary(conn: sqlite3.Connection) -> None:
    n, first, last = conn.execute(
        "SELECT COUNT(*), MIN(trace_time), MAX(trace_time) FROM evaluations").fetchone()
    print(f"evaluated traces: {n}" + (f"  ({first} .. {last})" if n else ""))
    for r in conn.execute(
            "SELECT name, source, COUNT(*) AS n, AVG(value) AS avg, MIN(value) AS lo, MAX(value) AS hi "
            "FROM scores GROUP BY name, source ORDER BY source, name"):
        print(f"  {r['name']:18} {r['source']:9} n={r['n']:<4} avg={r['avg']:.2f}  min={r['lo']:.2f}  max={r['hi']:.2f}")


def self_test() -> None:
    """Exercise the store in memory: no file, no Langfuse, no OpenAI."""
    conn = connect(":memory:")
    trace = {
        "trace_id": "a" * 32, "trace_time": "2026-12-29T09:30:00Z", "user_id": "u1", "session_id": None,
        "question": "How many leave days?", "answer": "24 days.", "refused": False,
        "latency_ms": 1840, "total_tokens": 344, "cost_usd": 0.000074,
        "config": {"prompt_version": "v1", "top_k": 6, "index_version": "idx-1", "brand_new_key": "kept in json"},
    }
    scores = [
        {"name": "faithfulness", "value": 1.0, "source": "judge", "judge_version": "judge-v1", "comment": "All supported."},
        {"name": "refusal", "value": 0, "source": "heuristic"},
    ]
    save_evaluation(conn, trace, scores)
    save_evaluation(conn, trace, scores)  # second run: must not duplicate
    print("1. saved twice ->", conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0], "trace,",
          conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0], "scores (expect 1, 2)")
    print("2. already evaluated:", evaluated_trace_ids(conn))

    try:
        save_evaluation(conn, {**trace, "trace_id": "b" * 32}, [{"name": "faithfulness", "value": 4, "source": "judge"}])
    except ValueError as exc:
        print("3. bad score rejected:", exc)
    print("   trace b stored?", "b" * 32 in evaluated_trace_ids(conn), "(expect False: rolled back)")

    row = conn.execute("SELECT trace_time, prompt_version, top_k, config_json FROM evaluations").fetchone()
    print("4. row:", dict(row))
    print("5. view:", [dict(r) for r in conn.execute("SELECT name, value, trace_time, prompt_version FROM score_rows")])
    summary(conn)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the local eval results store.")
    parser.add_argument("--self-test", action="store_true", help="run a quick in-memory test")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    print(f"database: {db_path()}")
    conn = connect()  # creates the file and tables if missing
    summary(conn)
    conn.close()


if __name__ == "__main__":
    main()
