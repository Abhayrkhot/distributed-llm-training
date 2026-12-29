"""A hard budget for rented GPUs: refuse a launch whose worst case could take the total past the cap.

Two views of what has been spent, and the larger one counts: the provider's own metered figure (which can
lag) and a local ledger. A launch enters the ledger at its worst case (start-up limit plus time limit, at
list price) before it starts, and drops to its elapsed time only when it is seen to finish. A launch that
is lost track of therefore stays booked at its worst case, so the guard errs towards refusing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

CAP_USD = 30.0
RESERVE_USD = 0.50  # volume storage and rounding
# Modal list prices, USD per hour (`modal billing rates`, checked 2026-12-28)
GPU_HOUR = {"H200": 4.99, "A100-80GB": 2.69, "A10": 0.99}
CPU_CORE_HOUR, MEM_GIB_HOUR = 0.0473, 0.008


def hourly(gpu: str, count: int, cores: float, mem_gib: float) -> float:
    return GPU_HOUR[gpu] * count + cores * CPU_CORE_HOUR + mem_gib * MEM_GIB_HOUR


def read(ledger: Path) -> list[dict]:
    return json.loads(ledger.read_text()) if ledger.exists() else []


def _write(ledger: Path, rows: list[dict]) -> None:
    tmp = ledger.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1) + "\n")
    tmp.replace(ledger)


def booked(ledger: Path) -> float:
    return sum(r["usd"] for r in read(ledger))


def reserve(ledger: Path, launch: str, usd_hour: float, max_s: float, metered: float, cap: float) -> float:
    """Book the launch at its worst case, or exit without booking it. Returns what is left after it."""
    worst = usd_hour * max_s / 3600
    spent = max(metered, booked(ledger))
    left = cap - RESERVE_USD - spent - worst
    print(
        f"budget: ${spent:.2f} counted so far (Modal says ${metered:.2f}), this launch at most ${worst:.2f}, "
        f"cap ${cap:.2f}",
        flush=True,
    )
    if left < 0:
        raise SystemExit(f"budget: refused, the worst case is ${-left:.2f} over the cap")
    row = {
        "launch": launch,
        "usd_hour": round(usd_hour, 4),
        "start": time.time(),
        "usd": worst,
        "done": False,
    }
    _write(ledger, [*read(ledger), row])
    return left


def settle(ledger: Path, launch: str) -> None:
    """The launch has finished: replace its worst case with its elapsed time (queueing included)."""
    rows = read(ledger)
    for r in rows:
        if r["launch"] == launch and not r["done"]:
            r["usd"] = min(r["usd"], r["usd_hour"] * (time.time() - r["start"]) / 3600)
            r["done"] = True
    _write(ledger, rows)
