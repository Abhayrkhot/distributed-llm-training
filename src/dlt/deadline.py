"""Run a command under a wall-clock limit that survives restarts of the machine it runs on.

    python -m dlt.deadline --clock FILE --stop-after 3300 --kill-after 3480 -- python -m dlt.sweep X.yaml

The first call writes its start time to ``--clock``; a later call with the same file (a preempted cloud
container restarted on the same input) counts from that time, so restarts never extend the limit. At
``--stop-after`` seconds the command gets SIGUSR1 (dlt.sweep: launch nothing new, workers checkpoint at the
next step); at ``--kill-after`` its whole process tree is killed. A SIGTERM or SIGINT to this process also
becomes a SIGUSR1. Exit code: the command's own, 124 if it was killed, 125 if no time was left to start.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

KILLED, NO_TIME = 124, 125


def start_time(clock: Path) -> float:
    if clock.exists():
        return float(clock.read_text())
    clock.parent.mkdir(parents=True, exist_ok=True)
    now = time.time()
    tmp = clock.with_suffix(".tmp")
    tmp.write_text(repr(now))
    tmp.replace(clock)
    return now


def descendants(pid: int) -> list[int]:
    """Every process below pid. Sweep runs start their own sessions, so killing one group misses them."""
    parents: dict[int, list[int]] = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        with contextlib.suppress(OSError, ValueError, IndexError):
            ppid = int(stat.read_text().rpartition(")")[2].split()[1])
            parents.setdefault(ppid, []).append(int(stat.parent.name))
    out, todo = [], [pid]
    while todo:
        kids = parents.get(todo.pop(), [])
        out += kids
        todo += kids
    return out


def run(cmd: list[str], clock: Path, stop_after: float, kill_after: float) -> int:
    t0 = start_time(clock)
    if time.time() - t0 >= stop_after:
        print(f"deadline: {time.time() - t0:.0f}s used of {stop_after:.0f}s, not starting", flush=True)
        return NO_TIME
    print(f"deadline: {stop_after - (time.time() - t0):.0f}s left before the stop signal", flush=True)
    asked = [False]

    def ask(signum, frame):  # noqa: ARG001
        asked[0] = True

    old = {s: signal.signal(s, ask) for s in (signal.SIGTERM, signal.SIGINT)}
    proc = subprocess.Popen(cmd, start_new_session=True)
    stopped = False
    try:
        while proc.poll() is None:
            used = time.time() - t0
            if not stopped and (asked[0] or used >= stop_after):
                print(f"deadline: stopping after {used:.0f}s", flush=True)
                proc.send_signal(signal.SIGUSR1)
                stopped = True
            if used >= kill_after:
                print(f"deadline: killing after {used:.0f}s", flush=True)
                for pid in [*descendants(proc.pid), proc.pid]:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(pid, signal.SIGKILL)
                proc.wait()
                return KILLED
            time.sleep(0.5)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    return proc.returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clock", type=Path, required=True)
    ap.add_argument("--stop-after", type=float, required=True)
    ap.add_argument("--kill-after", type=float, required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd or args.kill_after <= args.stop_after:
        ap.error("needs a command, and --kill-after greater than --stop-after")
    return run(cmd, args.clock, args.stop_after, args.kill_after)


if __name__ == "__main__":
    sys.exit(main())
