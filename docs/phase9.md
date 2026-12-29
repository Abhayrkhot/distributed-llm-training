# Phase 9: the 72B QLoRA step on 4 rented H200s (prepared, not run yet)

One Modal container with 4 H200s, one hour, at most $30 for everything on Modal. The question is Phase 7's
([phase7.md](phase7.md)) at 4 GPUs: how far does replicating the NF4 base scale, and what does sharding cost?

## What runs

[configs/sweeps/p9_72b_4gpu.yaml](../configs/sweeps/p9_72b_4gpu.yaml): the Phase 7 step, unchanged (a test
compares the two files), in priority order. The 1-GPU and 2-GPU runs are repeated on the rented node, so
scaling never mixes two machines.

| Order | Run | GPUs | Estimate, from the Phase 7 step times |
|---|---|---|---|
| 1 | 72b-ddp4, replicated | 4 | 5 min |
| 2 | 72b-single, the baseline | 1 | 13 min |
| 3 | 72b-fsdp1x4, sharded | 4 | 10 min |
| 4 | 72b-ddp2, replicated | 2 | 8 min |
| 5 | collective bandwidth, if time is left | 4 | 2 min |

Not in this hour: the 7B and 14B FSDP2 runs, 8 GPUs, and the full-parameter 72B memory experiment.

## Limits

- **Time:** at 55 min nothing new starts and the running training checkpoints and stops; at 58 min every
  process is killed; at 60 min Modal's own timeout ends the function. The start time is on the Volume, so a
  container that Modal preempts and restarts continues the same hour (`dlt.deadline`).
- **Money:** a launch is refused if its worst case could take the project past $30 (`dlt.spend`). Worst
  cases: model preparation $2.69, rehearsal $1.53, the run $24.11, together $28.32, start-up time included.
- **The guard covers launches from this repo.** Modal's workspace spend limit is the one that holds
  regardless of this code; set it by hand before the first launch.

## Losing nothing

- Each run saves its adapter and optimizer every 5 steps, outside the timed part of a step, and every
  step's loss and timings go to `steps.jsonl` next to them. A finished run writes its record at once.
- All of it is on a Modal Volume, which outlives the container. A relaunch skips finished runs and resumes
  the interrupted one from its last checkpoint.

## Steps

1. `dxm data`: upload the BIRD questions and schemas (no GPU).
2. `dxm model`: quantize the pinned BF16 checkpoint as in Phase 5 (one A100). The file made on Explorer has
   sha256 `2fb8f31014f955d6fa0e8023c27b2a89f0911d358c1e0347844419b23ce6c9aa`; a different hash does not stop
   the run but has to be explained in the write-up.
3. `dxm smoke`: the same backends on Qwen2.5-0.5B on 4 A10s, stopped on purpose and resumed. This is the
   first test of NCCL, the profiler and checkpoints on Modal: do not start step 4 unless it passes.
4. `dxm run`: the hour. Then `dxm pull`.
