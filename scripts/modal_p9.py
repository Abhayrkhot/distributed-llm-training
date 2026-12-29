"""Phase 9 on Modal: one container with 4 H200s, stopped after one hour, resumable from a Volume.

    modal run scripts/modal_p9.py::data                         upload the BIRD jsonl files (no GPU)
    modal run scripts/modal_p9.py::model                        72B to NF4, both storage forms (1 A100)
    modal run scripts/modal_p9.py::smoke --sha SHA              rehearsal on 4 A10s, with a forced resume
    modal run --detach scripts/modal_p9.py::run --sha SHA       the 4 x H200 sweep
    modal volume get dlt-p9 results results/modal               fetch the records

Everything that must outlive a container is on the Volume (DLT_HOME): model, checkpoints, records, logs.
Modal commits it every few seconds while a function runs, and again here whenever a step finishes.

Time limits, from the inside out. The start time of a launch is on the Volume, so a container that Modal
preempts and restarts on the same input continues the same hour instead of getting a new one:
  55 min  the sweep starts nothing new and the running training checkpoints and stops
  58 min  every process is killed
  60 min  Modal's own function timeout
Budget: every launch is refused if its worst case (start-up limit plus time limit) could take the total
for this project past $30 (dlt.spend; the ledger is .modal_ledger.json, next to this repo's .gitignore).

No retries, and one container at most. Relaunching is always a decision by hand: it skips finished runs,
resumes the interrupted one, and has its own hour.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent.parent
APP, HOME = "/root/dlt", "/vol"
LOCAL = modal.is_local()

app = modal.App("dlt-p9")
vol = modal.Volume.from_name("dlt-p9", create_if_missing=True, version=2)
image = modal.Image.debian_slim(python_version="3.12")
if LOCAL:
    image = (
        image.uv_sync(str(ROOT), frozen=True, extra_options="--no-dev --no-install-project")
        .env({"PYTHONPATH": f"{APP}/src", "PYTHONUNBUFFERED": "1", "HF_HOME": "/tmp/hf", "DLT_HOME": HOME})
        .add_local_dir(ROOT / "src", f"{APP}/src", ignore=["**/__pycache__"])
        .add_local_dir(ROOT / "configs", f"{APP}/configs")
        .add_local_dir(ROOT / "scripts", f"{APP}/scripts", ignore=["**/__pycache__"])
        .add_local_file(ROOT / "uv.lock", f"{APP}/uv.lock")
    )
# no retries, one container, and it exits as soon as its one input is done
ONCE = dict(image=image, volumes={HOME: vol}, retries=0, max_containers=1, single_use_containers=True)
BIRD = ("train.jsonl", "val.jsonl", "schemas.json", "manifest.json")
NF4 = f"{HOME}/models/qwen2.5-72b-nf4"
START_S = 300  # start-up limit of every function, on top of its time limit
# gpu type, count, CPU cores, memory (GiB), time limit (s): the functions below and the budget use these
MODEL = ("A100-80GB", 1, 8, 64, 2400)
SMOKE = ("A10", 4, 8, 32, 900)
RUN = ("H200", 4, 16, 192, 3600)


def _shape(spec: tuple) -> dict:
    gpu, count, cores, gib, limit = spec
    return dict(
        gpu=f"{gpu}:{count}", cpu=cores, memory=gib * 1024, timeout=limit, startup_timeout=START_S, **ONCE
    )


def _env(sha: str, launch: str, gpus: int) -> dict[str, str]:
    import hashlib

    lock = hashlib.sha256(Path(APP, "uv.lock").read_bytes()).hexdigest()[:12]
    return {
        **os.environ,
        "DLT_RESULTS": f"{HOME}/results",
        "DLT_GIT_SHA": sha,
        "DLT_LOCK_HASH": lock,
        "DLT_JOB_ID": launch,
        "DLT_PROVIDER": "modal",
        # Modal leaves this unset, unlike Slurm; dlt.sweep reads the GPUs it may use from it
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(gpus))),
    }


def _call(args: list[str], env: dict[str, str]) -> int:
    print("+", " ".join(args), flush=True)
    rc = subprocess.run([sys.executable, *args], cwd=APP, env=env).returncode
    vol.commit()
    return rc


def _limited(cmd: list[str], env: dict, clock: str, stop: int, kill: int) -> int:
    """``cmd`` (python arguments) under dlt.deadline, with its clock on the Volume."""
    limits = ["--clock", f"{HOME}/clock/{clock}", "--stop-after", str(stop), "--kill-after", str(kill)]
    return _call(["-m", "dlt.deadline", *limits, "--", sys.executable, *cmd], env)


def _node_facts(launch: str) -> None:
    out = Path(HOME, "results", "node")
    out.mkdir(parents=True, exist_ok=True)
    text = ""
    for line in ("nvidia-smi", "nvidia-smi topo -m", "nvidia-smi -q", "lscpu", "free -g"):
        cmd = line.split()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            text += f"$ {' '.join(cmd)}\n{r.stdout}{r.stderr}\n"
        except (OSError, subprocess.SubprocessError) as e:
            text += f"$ {' '.join(cmd)}\n{e}\n"
    (out / f"{launch}.txt").write_text(text)
    print(text[:3500], flush=True)


@app.function(**_shape(MODEL))
def prepare_model(launch: str) -> None:
    """Quantize the pinned BF16 checkpoint once, as in Phase 5, and store its BF16-packed copy (Phase 7)."""
    import hashlib
    import shutil

    env = _env("model", launch, MODEL[1])
    if not Path(NF4, "READY").exists():
        shutil.rmtree(NF4, ignore_errors=True)
        if _limited(["-m", "dlt.qlora.nf4", "quantize", "--out", NF4], env, launch, 1900, 1960):
            raise RuntimeError("quantize failed")
        Path(NF4, "READY").touch()
        vol.commit()
    if not Path(f"{NF4}-bf16", "READY").exists():
        shutil.rmtree(f"{NF4}-bf16", ignore_errors=True)
        if _limited(["scripts/nf4_storage.py", NF4, f"{NF4}-bf16"], env, launch, 2200, 2260):
            raise RuntimeError("storage conversion failed")
        Path(f"{NF4}-bf16", "READY").touch()
        vol.commit()
    h = hashlib.sha256()
    with open(f"{NF4}/model.safetensors", "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    print("sha256", h.hexdigest(), "model.safetensors", flush=True)


@app.function(**_shape(SMOKE))
def smoke_test(sha: str, launch: str, first_s: int) -> None:
    """The sweep stopped after ``first_s`` seconds, then run again to the end: exercises the stop signal,
    checkpoints on the Volume and the resume, besides the backends themselves."""
    env = _env(sha, launch, SMOKE[1])
    _node_facts(launch)
    sweep = ["-m", "dlt.sweep", "configs/sweeps/p9_smoke.yaml"]
    _limited(sweep, env, f"{launch}-a", first_s, first_s + 90)
    rc = _limited(sweep, env, f"{launch}-b", 600, 660)
    logs = sorted(Path(HOME, "logs", f"sweep-{launch}").glob("*.log"))
    for log in logs:
        print(f"== {log.name}\n" + "\n".join(log.read_text(errors="replace").splitlines()[-12:]), flush=True)
    if rc:
        raise RuntimeError(f"smoke sweep exit code {rc}")


@app.function(**_shape(RUN))
def run_sweep(sha: str, launch: str, stop: int, kill: int, sweep: str) -> None:
    for d in (NF4, f"{NF4}-bf16"):
        if not Path(d, "READY").exists():
            raise RuntimeError(f"{d} is not ready: run the model step first")
    env = _env(sha, launch, RUN[1])
    t0 = time.time()
    _node_facts(launch)
    rc = _limited(["-m", "dlt.sweep", f"configs/sweeps/{sweep}.yaml"], env, launch, stop, kill)
    # only if the sweep left time: the interconnect, measured as in Phase 1 (it shares the same clock)
    bw = ["-m", "torch.distributed.run", "--standalone", "--nproc-per-node=4", "-m", "dlt.bench.nccl_bw"]
    if rc == 0 and sweep == "p9_72b_4gpu":
        _limited(bw, env, launch, stop, kill)
    print(f"finished after {time.time() - t0:.0f}s, sweep exit code {rc}", flush=True)


def _launch(kind: str) -> str:
    return f"modal-{kind}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}"


def _metered_usd() -> float:
    out = subprocess.run(
        ["modal", "billing", "summary", "--json"], capture_output=True, text=True, check=True
    )
    return float(json.loads(out.stdout)["metered_cost"])


def _launch_within_budget(fn, spec: tuple, launch: str, *args, limit_s: int | None = None) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from dlt import spend

    ledger = ROOT / ".modal_ledger.json"
    gpu, count, cores, gib, limit = spec
    worst_s = START_S + (limit_s or limit)
    rate = spend.hourly(gpu, count, cores, gib)
    spend.reserve(ledger, launch, rate, worst_s, _metered_usd(), spend.CAP_USD)
    try:
        fn.remote(*args)
    except (RuntimeError, modal.exception.FunctionTimeoutError):  # it ran and ended
        spend.settle(ledger, launch)
        raise
    # any other exception (a lost connection) leaves the launch booked at its worst case
    spend.settle(ledger, launch)


@app.local_entrypoint()
def data() -> None:
    with vol.batch_upload(force=True) as up:
        for name in BIRD:
            up.put_file(ROOT / "data" / "bird" / name, f"/data/bird/{name}")
    print("uploaded", ", ".join(BIRD))


@app.local_entrypoint()
def model() -> None:
    launch = _launch("model")
    _launch_within_budget(prepare_model, MODEL, launch, launch)


@app.local_entrypoint()
def smoke(sha: str, first_s: int = 75) -> None:
    launch = _launch("smoke")
    _launch_within_budget(smoke_test, SMOKE, launch, sha, launch, first_s)


@app.local_entrypoint()
def run(sha: str, minutes: int = 60, sweep: str = "p9_72b_4gpu") -> None:
    """--minutes shortens the limit (never past the 60 of the function timeout)."""
    if not 10 <= minutes <= 60:
        raise SystemExit("--minutes must be 10 to 60")
    if not (ROOT / "configs" / "sweeps" / f"{sweep}.yaml").exists():
        raise SystemExit(f"no sweep {sweep}")
    launch = _launch("run")
    limits = ((minutes - 5) * 60, (minutes - 2) * 60)
    _launch_within_budget(run_sweep, RUN, launch, sha, launch, *limits, sweep, limit_s=minutes * 60)
