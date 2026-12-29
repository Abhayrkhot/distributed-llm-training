"""Sharing a step's examples out to ranks: same examples either way, balanced ranks with sft_deal=balanced."""

import random
from types import SimpleNamespace

import pytest

from dlt.data.packed import GlobalOrder
from dlt.data.sft import SFTExamples, balanced_groups


def _dataset(n: int = 256) -> SFTExamples:
    rng = random.Random(0)
    ds = SFTExamples.__new__(SFTExamples)
    ds.items = [SimpleNamespace(ids=(0,) * rng.randint(200, 4000), n_prompt=10) for _ in range(n)]
    return ds


@pytest.mark.parametrize("world,micro", [(1, 1), (2, 1), (4, 1), (2, 2), (4, 2)])
def test_both_deals_cover_the_step_once_in_equal_micro_batches(world, micro):
    ds, order = _dataset(), GlobalOrder(256, 16, 0)
    for step in range(20):
        for deal in ("round_robin", "balanced"):
            ranks = [ds.micro_batches(order, step, r, world, micro, deal) for r in range(world)]
            assert {len(m) for m in ranks} == {16 // world // micro}
            assert all(len(b) == micro for m in ranks for b in m)
            seen = sorted(i for m in ranks for b in m for i in b.tolist())
            assert seen == sorted(order.global_indices(step).tolist())


def test_balanced_removes_the_last_ranks_extra_work():
    ds, order = _dataset(), GlobalOrder(256, 16, 0)

    def efficiency(deal: str) -> float:
        total = 0.0
        for step in range(16):
            per_rank = [
                sum(ds.length(i) for b in ds.micro_batches(order, step, r, 4, 1, deal) for i in b.tolist())
                for r in range(4)
            ]
            total += sum(per_rank) / 4 / max(per_rank)
        return total / 16

    assert efficiency("round_robin") < 0.9
    assert efficiency("balanced") > 0.97


def test_groups_are_equal_in_size_and_need_a_divisible_count():
    groups = balanced_groups([9, 1, 1, 1, 1, 1, 1, 1], 4)
    assert sorted(map(len, groups)) == [2, 2, 2, 2] and sorted(sum(groups, [])) == list(range(8))
    with pytest.raises(ValueError, match="do not split"):
        balanced_groups([1, 2, 3], 2)
