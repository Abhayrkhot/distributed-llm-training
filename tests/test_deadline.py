"""The wall-clock limit: stop signal, tree kill, restarts that do not extend it, and a 4-rank sweep that is
interrupted by it, then resumed to the same losses as an uninterrupted one."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from dlt.deadline import KILLED, NO_TIME, run

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs /proc")


def test_returns_the_commands_exit_code(tmp_path):
    assert run([sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "clock", 60, 90) == 3


def test_kills_the_whole_tree_including_other_sessions(tmp_path):
    pid_file = tmp_path / "pid"
    code = (
        "import signal, subprocess, sys, time\n"
        "signal.signal(signal.SIGUSR1, signal.SIG_IGN)\n"
        "p = subprocess.Popen(['sleep', '300'], start_new_session=True)\n"
        f"open({str(pid_file)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(300)\n"
    )
    t0 = time.time()
    assert run([sys.executable, "-c", code], tmp_path / "clock", 2, 4) == KILLED
    assert time.time() - t0 < 15
    stat = Path(f"/proc/{pid_file.read_text()}/stat")
    time.sleep(0.5)
    assert not stat.exists() or stat.read_text().rpartition(")")[2].split()[0] == "Z"


def test_a_restart_does_not_get_a_new_hour(tmp_path):
    clock = tmp_path / "clock"
    clock.write_text(repr(time.time() - 100))
    assert run([sys.executable, "-c", "pass"], clock, 99, 200) == NO_TIME
    assert run([sys.executable, "-c", "pass"], clock, 160, 200) == 0


def test_four_rank_sweep_stops_at_the_limit_and_resumes(tmp_path):
    tokens = tmp_path / "train.bin"
    np.random.default_rng(0).integers(0, 512, size=200_000, dtype=np.uint32).tofile(tokens)
    base = {
        "data": str(tokens),
        "init": "tiny",
        "seq_len": 64,
        "global_batch": 16,
        "micro_batch": 1,
        "steps": 400,
        "warmup_steps": 1,
        "backend": "ddp",
        "ckpt_dir": str(tmp_path / "ckpt" / "{run_name}"),
        "ckpt_every": 50,
    }

    def sweep(name: str, clock: str, stop: float) -> tuple[int, str]:
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump({"name": name, "base": base, "runs": [{"name": "four", "gpus": 4}]}))
        env = {
            **os.environ,
            "DLT_RESULTS": str(tmp_path / "res"),
            "DLT_HOME": str(tmp_path),
            "DLT_JOB_ID": clock,
            "PYTHONPATH": str(ROOT / "src"),
            "OMP_NUM_THREADS": "1",
            "CUDA_VISIBLE_DEVICES": "0,1,2,3",
        }
        limits = ["--clock", str(tmp_path / clock), "--stop-after", str(stop), "--kill-after", str(stop + 60)]
        py = [sys.executable, "-m"]
        cmd = [*py, "dlt.deadline", *limits, "--", *py, "dlt.sweep", str(path)]
        out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        return out.returncode, out.stdout + out.stderr

    def steps(name: str) -> dict[int, float]:
        lines = (tmp_path / "ckpt" / f"{name}.four.r0" / "steps.jsonl").read_text().splitlines()
        rows = [json.loads(line) for line in lines]
        assert len(rows) == 400 and {r["world_size"] for r in rows} == {4}
        return {r["step"]: r["loss"] for r in rows}

    rc, log = sweep("whole", "w", 300)
    assert rc == 0, log
    # stop once training is under way: poll the step log rather than guess the start-up time
    clock, step_log = "p1", tmp_path / "ckpt" / "cut.four.r0" / "steps.jsonl"
    (tmp_path / clock).write_text(repr(time.time()))

    def expire():
        while not (step_log.exists() and len(step_log.read_text().splitlines()) > 60):
            time.sleep(0.05)
        for p in Path("/proc").glob("[0-9]*/cmdline"):
            with contextlib.suppress(OSError):
                if b"dlt.deadline" in p.read_bytes():
                    os.kill(int(p.parent.name), signal.SIGTERM)

    th = threading.Thread(target=expire, daemon=True)
    th.start()
    rc, log = sweep("cut", clock, 300)
    assert rc == 0 and "sweep: stopped cut.four.r0" in log, log
    rc, log = sweep("cut", "p2", 300)
    assert rc == 0 and "sweep: ok cut.four.r0" in log, log
    a, b = steps("whole"), steps("cut")
    # Not bit-exact as with 2 ranks: summing 4 gradients depends on the order, which gloo takes from the
    # bucket layout, and a restarted DDP begins from its initial layout again. Differences are one FP32 ulp.
    np.testing.assert_allclose([b[k] for k in sorted(a)], [a[k] for k in sorted(a)], rtol=1e-6)
