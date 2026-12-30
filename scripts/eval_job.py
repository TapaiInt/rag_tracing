"""F4.6: one scheduled run of the eval job, for Windows Task Scheduler (or cron).

Everything the job prints goes to logs/eval-job.log, so it can run with pythonw.exe
(no console window). The exit code is run_eval's: 0 = ok, 1 = some traces failed, 2 = crashed.
"""
import contextlib
import logging
import sys
import traceback
from datetime import datetime

from app.config import PROJECT_ROOT

LOG_FILE = PROJECT_ROOT / "logs" / "eval-job.log"
MAX_LOG_BYTES = 5_000_000
HOURS = 48  # look-back window: catches up after the PC was off for up to 2 days


def rotate_log() -> None:
    """Keep one old log: eval-job.log -> eval-job.log.1 when it gets big."""
    if LOG_FILE.exists() and LOG_FILE.stat().st_size > MAX_LOG_BYTES:
        LOG_FILE.replace(LOG_FILE.with_name(LOG_FILE.name + ".1"))


def main() -> int:
    LOG_FILE.parent.mkdir(exist_ok=True)
    rotate_log()
    with open(LOG_FILE, "a", encoding="utf-8") as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        logging.basicConfig(stream=log, level=logging.WARNING, force=True,
                            format="%(asctime)s %(levelname)s %(name)s: %(message)s")
        started = datetime.now().astimezone()
        print(f"===== {started:%Y-%m-%d %H:%M:%S %z} eval job start")
        try:
            from evals.run_eval import run
            code = run(hours=HOURS, limit=None, dry_run=False, max_errors=3)
        except Exception:
            traceback.print_exc()
            code = 2
        seconds = (datetime.now().astimezone() - started).total_seconds()
        print(f"===== exit {code} after {seconds:.0f}s\n", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
