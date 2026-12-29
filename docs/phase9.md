# Phase 9: the 72B QLoRA step on 4 rented H200s

The question is Phase 7's ([phase7.md](phase7.md)) at 4 GPUs: how far does replicating the NF4 base scale, and
what does sharding it cost? Run on Modal on 2026-12-28 (US Eastern), one container with 4 H200s at a time.

**Result:** replicated on 4 GPUs, the step runs 3.69x as fast as on one (92.2% scaling) once each rank gets
an equal share of the tokens, against 3.45x without that change on the same node. Sharded, it runs 2.03x as
fast and halves the memory per GPU, 26.6 GiB against 52.6.

## 1. Setup

[configs/sweeps/p9_72b_4gpu.yaml](../configs/sweeps/p9_72b_4gpu.yaml) is the Phase 7 step with checkpoints
added (a test compares the two files): NF4 base, LoRA r=16, 16 BIRD questions per optimizer step, 20 steps,
the same questions in the same steps. The 1-GPU and 2-GPU runs were repeated on Modal, so scaling never mixes
two providers. Each configuration ran once. Machines: [manifests/modal_h200.json](../manifests/modal_h200.json).

The checkpoint was quantized again on Modal from the same pinned revision. It is not byte-identical to
Explorer's: all 560 packed 4-bit weights are, but 110 of 3,763 tensors, the double-quantization scales of
some MLP layers, differ, the offsets by at most 3e-7 relative
([manifests/nf4_modal_vs_explorer.json](../manifests/nf4_modal_vs_explorer.json)).

## 2. Results

| Run | Tokens/s | Against 1 GPU | Scaling | Peak GPU memory |
|---|---|---|---|---|
| 1 GPU | 926 | 1.00x | - | 51.8 GiB |
| DDP, 2 GPUs | 1,762 | 1.90x | 95.2% | 52.6 GiB |
| DDP, 4 GPUs | 3,208 | 3.47x | 86.7% | 52.6 GiB |
| FSDP1, 4 GPUs | 1,883 | 2.03x | 50.8% | 26.6 GiB |
| DDP, 4 GPUs, round robin again (second node) | 3,192 | 3.45x | 86.2% | 52.6 GiB |
| DDP, 4 GPUs, balanced (second node) | 3,415 | 3.69x | 92.2% | 52.6 GiB |

The README has the full table, generated from the records. The last two rows are measured against the 1-GPU
run of the first node; the round robin run, repeated there, came within 0.5% of the first node's.

- **The losses agree.** All six runs start at the same loss (to 9e-8) and stay within 2.11% of the 1-GPU run,
  the run-to-run noise seen in Phase 7.
- **Close to Explorer.** One GPU is 3.9% faster than there and two are 1.6% faster, so 1 to 2 GPU scaling
  reads 95.2% here and 97.4% there. With one run each, a difference of that size is not a finding.

## 3. Why 4 GPUs scaled only 86.7%, and the fix

A step's 16 questions were sorted by length and dealt out in turn, so in every round of four the last rank got
the longest. That does not average out: over 200 steps of the real data order the last rank had the most
tokens in all 200 ([scripts/deal_balance.py](../scripts/deal_balance.py),
[record](../results/bench/bench-local-20261229T032146-p78.json)). The step ends when the slowest rank does.

| Compute kernel time per profiled step, by rank | |
|---|---|
| Round robin (second node) | 5.22, 5.60, 6.18, 6.79 s |
| Balanced (second node) | 5.94, 6.06, 5.96, 5.89 s |

`sft_deal: balanced` gives each rank the same number of questions with token totals as even as a greedy
assignment plus swaps makes them. The step trains on the same questions; only the rank that computes each one
changes. Median throughput rose 7.0%, and the 15 timed steps together took 5.4% less time.

| Mean over max tokens per rank, first 20 steps | Round robin | Balanced |
|---|---|---|
| 2 GPUs | 94.8% | 99.9% |
| 4 GPUs | 85.0% | 99.3% |
| 8 GPUs | 70.7% | 85.6% |

- **The token counts account for the loss with round robin**: they allow 94.8% and 85.0%, and 95.2% and 86.7%
  were measured.
- **They do not account for what is left.** Balanced ranks could reach about 99% and reached 92.2%. In the
  profiled steps each rank still spends 0.5 to 0.8 s with no kernel running and 0.1 to 0.4 s waiting in the
  all-reduce, but how much of that a single GPU also has was not measured.
- **At 8 GPUs balancing is not enough**: two questions per rank leave too little to even out. That calls for a
  larger global batch, not a better assignment.

## 4. Replicated or sharded

Phase 7's advice holds, more strongly: replicate if the base fits. On 4 GPUs replication is 70% faster than
sharding under the same round robin deal, against 42% on 2.

- **Sharding saves half the memory.** Phase 7's arithmetic gives 26.4 GiB for 4 GPUs (52.4, less 28.8 of base
  and 1.8 of adapter state, plus 4.6 for the root unit that stays whole); 25.3 to 26.6 GiB were measured.
- **It is slow for Phase 7's reason.** The interconnect is not the limit (321 to 354 GB/s peak bus bandwidth).
  In each profiled step the ranks spend 3.9 to 8.0 s in communication with nothing to compute, mostly waiting
  for one another: one rank was idle for 4.6 s because its host had not launched the next kernel yet.

## 5. Not done and not explained

- 8 GPUs, the 7B and 14B FSDP2 runs, and the full-parameter 72B memory experiment.
- Repeats: every number is one run of 20 steps.
- FSDP1 with balanced ranks, and a 1-GPU run on the second node.
- The step-0 loss is 0.09% from Explorer's. Quantization rounding, the driver and the GPU firmware all differ;
  which one matters was not traced. It does not touch comparisons between the runs here.

## 6. Running it again

`dxm` is a local wrapper that runs [scripts/modal_p9.py](../scripts/modal_p9.py) from a clean commit; the
script's header lists the `modal run` commands behind it.

- **Time:** at 55 min nothing new starts and the running training checkpoints and stops; at 58 min every
  process is killed; Modal's own timeout is 60 min. The start time is on the Volume, so a preempted container
  continues the same hour (`dlt.deadline`). The first launch finished in 30 min and the second in 10.
- **Money:** a launch is refused if its worst case could take the project past $30 (`dlt.spend`). Modal metered
  $18.08 for everything: preparing the model, the rehearsal and both launches.
- **Restarts:** each run saves its adapter and optimizer every 5 steps, outside the timed part of a step. A
  relaunch skips finished runs and resumes an interrupted one. This was exercised on 4 A10s
  ([configs/sweeps/p9_smoke.yaml](../configs/sweeps/p9_smoke.yaml)): stopped at step 12, resumed, and finished
  within 0.3% of the 1-GPU loss. The rehearsal before it found that FSDP1 runs could not resume at all
  ([RESULTS_LOG.md](RESULTS_LOG.md)).
