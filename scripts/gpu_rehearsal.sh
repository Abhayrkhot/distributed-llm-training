#!/usr/bin/env bash
# Phase 9 rehearsal on one small GPU (the dev box): Qwen2.5-0.5B in NF4 with short sequences, stopped by the
# time limit and resumed, for the single and the FSDP1 backend (one rank). Checks that both backends' LoRA
# checkpoints restore under CUDA and bitsandbytes, which the CPU tests cannot. Run inside the dev image:
#   scripts/gpu_rehearsal.sh OUT_DIR
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:?output directory}
export DLT_HOME=$OUT DLT_RESULTS=$OUT/results
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # 4 GB: fragmentation alone runs it out
C=(--set model=Qwen/Qwen2.5-0.5B --set quant=nf4 --set peft=lora --set task=sft --set data=data/bird/train.jsonl
   --set schemas=data/bird/schemas.json --set seq_len=768 --set global_batch=2 --set micro_batch=1
   --set activation_checkpointing=true --set steps=6 --set warmup_steps=2 --set lr=1e-4 --set weight_decay=0
   --set ckpt_every=2 --set keep_ckpts=1 --set profile_steps=1 --set profile_start=2)
# FSDP1 needs a process group, which the engine only creates for 2+ ranks
RUN='import sys
from dlt import dist
dist.ensure_group(dist.setup())
from dlt.train.engine import main
raise SystemExit(main(sys.argv[1:]))'
for b in single fsdp1; do
  python -c "$RUN" "${C[@]}" --set backend=$b --set run_name=$b-whole --set "ckpt_dir=$OUT/ckpt/$b-whole"
  python -c "$RUN" "${C[@]}" --set backend=$b --set run_name=$b-cut --set "ckpt_dir=$OUT/ckpt/$b-cut" \
    --set crash_at_step=5 || echo "killed at step 5, as asked"
  python -c "$RUN" "${C[@]}" --set backend=$b --set run_name=$b-cut --set "ckpt_dir=$OUT/ckpt/$b-cut"
done
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
bad = 0
for b in ("single", "fsdp1"):
    a, c = ({r["step"]: r["loss"] for r in map(json.loads, Path(sys.argv[1], "ckpt", f"{b}-{k}", "steps.jsonl")
             .read_text().splitlines())} for k in ("whole", "cut"))
    gap = max(abs(a[s] - c[s]) / a[s] for s in a)
    print(f"{b}: {len(a)} and {len(c)} steps, largest loss gap {gap:.2e}, last loss {a[5]:.4f} / {c[5]:.4f}")
    bad |= len(a) != 6 or len(c) != 6 or gap > 0.02
raise SystemExit(bad)
PY
