"""The $30 guard: refusals, lost launches staying at their worst case, and the larger figure winning."""

import json

import pytest

from dlt.spend import CAP_USD, booked, hourly, read, reserve, settle

RATE = hourly("H200", 4, 16, 192)


def test_rate_covers_gpus_cpu_and_memory():
    assert abs(RATE - (4 * 4.99 + 16 * 0.0473 + 192 * 0.008)) < 1e-9


def test_refuses_a_second_hour_and_books_nothing_for_it(tmp_path):
    ledger = tmp_path / "l.json"
    reserve(ledger, "a", RATE, 3900, metered=0.0, cap=CAP_USD)
    with pytest.raises(SystemExit, match="refused"):  # "a" never settled: its full worst case counts
        reserve(ledger, "b", RATE, 3900, metered=0.0, cap=CAP_USD)
    assert [r["launch"] for r in read(ledger)] == ["a"]


def test_a_finished_launch_counts_at_its_elapsed_time(tmp_path):
    ledger = tmp_path / "l.json"
    reserve(ledger, "a", RATE, 3900, metered=0.0, cap=CAP_USD)
    rows = read(ledger)
    rows[0]["start"] -= 600
    ledger.write_text(json.dumps(rows))
    settle(ledger, "a")
    assert booked(ledger) == pytest.approx(RATE / 6, rel=0.01)


def test_the_metered_figure_wins_when_it_is_larger(tmp_path):
    with pytest.raises(SystemExit, match="refused"):
        reserve(tmp_path / "l.json", "a", RATE, 3900, metered=8.0, cap=CAP_USD)
