"""How evenly a step's tokens fall on the ranks under each ``sft_deal``, on the real data order (CPU only).

The slowest rank sets the step time, so mean over max tokens per rank is the scaling efficiency that the deal
allows if compute time follows the token count. Writes a ``bench`` record.

    python scripts/deal_balance.py --bird data/bird
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from transformers import AutoTokenizer

from dlt.data.packed import GlobalOrder
from dlt.data.sft import SFTExamples
from dlt.results import new_record, write_record
from dlt.train.config import PINNED

TOKENIZER = "Qwen/Qwen2.5-0.5B"  # the same vocabulary as the 72B (checked in Phase 5)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bird", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--global-batch", type=int, default=16)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(TOKENIZER, revision=PINNED[TOKENIZER])
    data = SFTExamples(args.bird / "train.jsonl", args.bird / "schemas.json", tok, 4096)
    order = GlobalOrder(len(data), args.global_batch, 0)
    rows = []
    for world in (2, 4, 8):
        for deal in ("round_robin", "balanced"):
            eff, heaviest = [], [0] * world
            for step in range(args.steps):
                tokens = [
                    sum(
                        data.length(i)
                        for m in data.micro_batches(order, step, rank, world, 1, deal)
                        for i in m.tolist()
                    )
                    for rank in range(world)
                ]
                eff.append(sum(tokens) / world / max(tokens))
                heaviest[tokens.index(max(tokens))] += 1
            row = {
                "world": world,
                "deal": deal,
                "efficiency_first_20_steps": round(statistics.mean(eff[:20]), 4),
                "efficiency_mean": round(statistics.mean(eff), 4),
                "efficiency_min": round(min(eff), 4),
                "steps_each_rank_was_heaviest": heaviest,
            }
            rows.append(row)
            print(row, flush=True)
    config = {"steps": args.steps, "global_batch": args.global_batch, "seq_len": 4096, "seed": 0}
    print(write_record(new_record("bench", config, {"rows": rows}, {"name": "sft-deal-balance"})))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
