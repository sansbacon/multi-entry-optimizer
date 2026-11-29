"""Tests for the Moments JSON file format and the moments/diagnostics CLI (#8).

The moments here are synthetic (variance proportional to projection, plus a
same-team covariance), not estimates from real NFL data.
"""

import json
from pathlib import Path

import pytest

from multi_entry_optimizer import Config, Moments, generate_lineups, load_players, main
from multi_entry_optimizer.lineups import lineup_variance
from multi_entry_optimizer.moments_io import load_moments, save_moments

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "players.csv"


@pytest.fixture
def pool():
    return load_players(EXAMPLE)


def synthetic_moments(pool):
    variance = tuple((0.4 * p.projection) ** 2 for p in pool)
    covariance = {}
    for i, a in enumerate(pool):
        for b in pool[i + 1:]:
            if a.team == b.team and "DST" not in (a.position, b.position):
                pair = (a.id, b.id) if a.id < b.id else (b.id, a.id)
                covariance[pair] = 0.2 * (0.4 * a.projection) * (0.4 * b.projection)
    return Moments("synthetic", "2026-09-10", tuple(p.id for p in pool), variance, covariance,
                   "assume_independent")


def test_round_trip(tmp_path, pool):
    moments = synthetic_moments(pool)
    path = tmp_path / "moments.json"
    save_moments(path, moments)
    loaded = load_moments(path)
    assert loaded.player_ids == moments.player_ids
    assert loaded.variance == pytest.approx(moments.variance)
    assert dict(loaded.covariance) == pytest.approx(dict(moments.covariance))
    assert loaded.missing_covariance_policy == "assume_independent"


def write_json(tmp_path, data):
    path = tmp_path / "m.json"
    path.write_text(json.dumps(data) if not isinstance(data, str) else data, encoding="utf-8")
    return path


BASE = {"scoring_version": "s", "as_of": "d", "missing_covariance_policy": "assume_independent",
        "variance": {"a": 1.0, "b": 2.0}}


def test_loader_sorts_pairs(tmp_path):
    moments = load_moments(write_json(tmp_path, {**BASE, "covariance": [["b", "a", 0.5]]}))
    assert dict(moments.covariance) == {("a", "b"): 0.5}


@pytest.mark.parametrize("data, message", [
    ("{not json", "not valid JSON"),
    ([1, 2], "JSON object"),
    ({k: v for k, v in BASE.items() if k != "as_of"}, "missing keys: as_of"),
    ({**BASE, "variance": {}}, "variance"),
    ({**BASE, "variance": {"a": "big"}}, "finite number"),
    ({**BASE, "covariance": [["a", "b", 1], ["b", "a", 1]]}, "more than once"),
    ({**BASE, "covariance": [["a", 1]]}, r"\[id, id, value\]"),
])
def test_loader_errors(tmp_path, data, message):
    with pytest.raises(ValueError, match=message):
        load_moments(write_json(tmp_path, data))


def test_cli_moments_constraints_and_diagnostics(tmp_path, pool, capsys):
    moments = synthetic_moments(pool)
    moments_path = tmp_path / "moments.json"
    save_moments(moments_path, moments)
    baseline, = generate_lineups(pool, Config())
    floor = lineup_variance(baseline, moments) * 1.05
    output = tmp_path / "out.csv"
    assert main([str(EXAMPLE), str(output), "--lineups", "2", "--moments", str(moments_path),
                 "--variance-floor", f"{floor}", "--diagnostics", "150", "--simulations", "2000",
                 "--seed", "4", "--format", "ids"]) == 0
    out = capsys.readouterr().out
    assert "Success diagnostics (threshold 150 points, 2000 simulations, seed 4)" in out
    assert "Monte Carlo" in out and "Per lineup" in out
    by_id = {p.id: p for p in pool}
    from multi_entry_optimizer import Lineup
    for row in output.read_text(encoding="utf-8").splitlines()[1:]:
        lineup = Lineup(tuple(by_id[pid] for pid in row.split(",")[:9]))
        assert lineup_variance(lineup, moments) >= floor - 1e-6


@pytest.mark.parametrize("flags", [["--diagnostics", "150"], ["--variance-floor", "10"]])
def test_cli_moment_flags_require_moments(tmp_path, flags):
    with pytest.raises(SystemExit):
        main([str(EXAMPLE), str(tmp_path / "out.csv"), *flags])


def test_cli_bad_moments_file(tmp_path, capsys):
    bad = write_json(tmp_path, "{oops")
    assert main([str(EXAMPLE), str(tmp_path / "out.csv"), "--moments", str(bad)]) == 1
    assert "not valid JSON" in capsys.readouterr().err
