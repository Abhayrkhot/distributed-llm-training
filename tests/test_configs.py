"""Every shipped training config must run on 1 and 2 GPUs (the Explorer limit) without edits."""

from pathlib import Path

import pytest

from dlt.sweep import command, load_spec, plan
from dlt.train.config import PINNED, TrainConfig, coerce, parse

CONFIGS = sorted((Path(__file__).resolve().parent.parent / "configs" / "training").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.name)
def test_config_runs_on_one_and_two_gpus(path):
    cfg = parse(["--config", str(path), "--set", "data=/dev/null", "--set", "val_data=/dev/null"])
    local = cfg.model.startswith(("${DLT_HOME}", "/"))  # a checkpoint this project wrote (the saved NF4)
    assert cfg.init != "pretrained" or cfg.model in PINNED or local, "hub models must have a pinned revision"
    for world in (1, 2):
        assert cfg.global_batch % (world * cfg.micro_batch) == 0, (
            f"global_batch does not split over {world} GPUs"
        )


SWEEPS = sorted((Path(__file__).resolve().parent.parent / "configs" / "sweeps").glob("p9*.yaml"))


@pytest.mark.parametrize("path", SWEEPS, ids=lambda p: p.name)
def test_phase9_sweeps_split_over_their_gpus_and_checkpoint_separately(path):
    runs = plan(load_spec(path))
    for r in runs:
        cfg = TrainConfig(**{k: coerce(k, v) for k, v in r.sets.items()})
        cfg.validate()
        assert cfg.global_batch % (r.gpus * cfg.micro_batch) == 0
        assert cfg.ckpt_every and cfg.steps > cfg.profile_start + cfg.profile_steps
    dirs = [a for r in runs for a in command(r) if a.startswith("ckpt_dir=")]
    assert len(set(dirs)) == len(runs) and not any("{" in d.replace("${DLT_HOME}", "") for d in dirs)


def test_phase9_repeats_the_phase7_step():
    root = SWEEPS[0].parent
    p7, p9, p9b = (
        load_spec(root / f)["base"] for f in ("p7_72b.yaml", "p9_72b_4gpu.yaml", "p9_balance.yaml")
    )
    assert {k: v for k, v in p9.items() if k not in ("ckpt_dir", "ckpt_every", "keep_ckpts")} == p7
    assert p9b == p9
