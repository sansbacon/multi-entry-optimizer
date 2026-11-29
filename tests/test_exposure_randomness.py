"""Tests for exposure limits (#2) and projection randomness (#5)."""

from collections import Counter
from pathlib import Path

import pytest
from test_lineups import legal

from multi_entry_optimizer import Config, OptimizationError, generate_lineups, load_players, main


@pytest.fixture
def pool():
    return load_players(Path(__file__).resolve().parents[1] / "examples" / "players.csv")


def exposure(lineups):
    return Counter(pid for lineup in lineups for pid in lineup.ids)


def top(pool, position):
    return max((p for p in pool if p.position == position), key=lambda p: p.projection)


def bottom(pool, position):
    return min((p for p in pool if p.position == position), key=lambda p: p.projection)


def test_max_exposure_caps_a_player(pool):
    qb = top(pool, "QB")
    baseline = generate_lineups(pool, Config(num_lineups=10, max_overlap=6))
    assert exposure(baseline)[qb.id] > 3  # the cap below actually binds
    config = Config(num_lineups=10, max_overlap=6, max_exposure={qb.id: 0.3})
    lineups = generate_lineups(pool, config)
    assert len(lineups) == 10
    assert exposure(lineups)[qb.id] <= 3
    assert all(legal(lineup, config) for lineup in lineups)


def test_global_max_exposure_caps_everyone(pool):
    config = Config(num_lineups=10, max_overlap=7, global_max_exposure=0.5)
    lineups = generate_lineups(pool, config)
    assert max(exposure(lineups).values()) <= 5
    assert all(legal(lineup, config) for lineup in lineups)


def test_player_max_exposure_overrides_global(pool):
    qb = top(pool, "QB")
    # A minimum of 8/10 is only valid because the player's own maximum (1.0)
    # replaces the global 0.5 cap.
    with pytest.raises(ValueError, match="exceeds"):
        generate_lineups(pool, Config(num_lineups=10, global_max_exposure=0.5, min_exposure={qb.id: 0.8}))
    config = Config(num_lineups=10, max_overlap=7, global_max_exposure=0.5,
                    max_exposure={qb.id: 1.0}, min_exposure={qb.id: 0.8})
    counts = exposure(generate_lineups(pool, config))
    assert counts[qb.id] >= 8
    assert max(c for pid, c in counts.items() if pid != qb.id) <= 5


def test_min_exposure_forces_a_player_in(pool):
    wr = bottom(pool, "WR")
    baseline = generate_lineups(pool, Config(num_lineups=10, max_overlap=7))
    assert exposure(baseline)[wr.id] < 4
    config = Config(num_lineups=10, max_overlap=7, min_exposure={wr.id: 0.4})
    lineups = generate_lineups(pool, config)
    assert exposure(lineups)[wr.id] >= 4
    assert all(legal(lineup, config) for lineup in lineups)


def test_min_and_max_exposure_together(pool):
    wr = bottom(pool, "WR")
    config = Config(num_lineups=10, max_overlap=7, min_exposure={wr.id: 0.3}, max_exposure={wr.id: 0.3})
    assert exposure(generate_lineups(pool, config))[wr.id] == 3


def test_infeasible_exposure_raises(pool):
    qbs = [p.id for p in pool if p.position == "QB"]
    # Four QBs at two lineups each cannot fill ten lineups.
    config = Config(num_lineups=10, max_overlap=8, max_exposure={q: 0.2 for q in qbs})
    with pytest.raises(OptimizationError, match="exposure"):
        generate_lineups(pool, config)


@pytest.mark.parametrize("config, message", [
    (Config(max_exposure={"nope": 0.5}), "Unknown max_exposure"),
    (Config(min_exposure={"A_QB": 1.5}), "between 0 and 1"),
    (Config(num_lineups=10, min_exposure={"A_QB": 0.6}, max_exposure={"A_QB": 0.5}), "exceeds"),
    (Config(locks=("A_QB",), max_exposure={"A_QB": 0.5}, num_lineups=4), "locked"),
    (Config(excludes=("A_QB",), min_exposure={"A_QB": 0.5}), "excluded"),
    (Config(global_max_exposure=0.0), "global_max_exposure"),
    (Config(randomness=-0.1), "randomness"),
    (Config(randomness=2.0), "randomness"),
])
def test_invalid_settings(pool, config, message):
    with pytest.raises(ValueError, match=message):
        generate_lineups(pool, config)


def test_lock_with_full_exposure_is_allowed(pool):
    config = Config(num_lineups=3, locks=("A_QB",), max_exposure={"A_QB": 1.0})
    assert all("A_QB" in lineup.ids for lineup in generate_lineups(pool, config))


def test_randomness_zero_matches_deterministic_output(pool):
    plain = generate_lineups(pool, Config(num_lineups=5, max_overlap=6))
    zero = generate_lineups(pool, Config(num_lineups=5, max_overlap=6, randomness=0.0, seed=3))
    assert [lu.ids for lu in plain] == [lu.ids for lu in zero]


def test_randomness_is_reproducible_with_seed_and_varies_without(pool):
    config = Config(num_lineups=5, max_overlap=6, randomness=0.3, seed=11)
    first = generate_lineups(pool, config)
    second = generate_lineups(pool, config)
    assert [lu.ids for lu in first] == [lu.ids for lu in second]
    assert all(legal(lineup, config) for lineup in first)
    # Lineups keep their original projections, not the perturbed ones.
    by_id = {p.id: p for p in pool}
    for lineup in first:
        assert lineup.projection == pytest.approx(sum(by_id[pid].projection for pid in lineup.ids))
    plain = generate_lineups(pool, Config(num_lineups=5, max_overlap=6))
    other_seeds = [generate_lineups(pool, Config(num_lineups=5, max_overlap=6, randomness=0.3, seed=s))
                   for s in range(5)]
    assert any([lu.ids for lu in run] != [lu.ids for lu in plain] for run in other_seeds)


def test_cli_exposure_and_randomness_flags(tmp_path, capsys):
    source = Path(__file__).resolve().parents[1] / "examples" / "players.csv"
    output = tmp_path / "out.csv"
    assert main([str(source), str(output), "--lineups", "4", "--max-exposure", "A_QB=25%",
                 "--global-max-exposure", "0.75", "--randomness", "0.1", "--seed", "1"]) == 0
    assert "Wrote 4 lineups" in capsys.readouterr().out
    rows = output.read_text(encoding="utf-8").splitlines()[1:]
    assert sum("A_QB" in row.split(",") for row in rows) <= 1


def test_cli_rejects_malformed_exposure(tmp_path):
    source = Path(__file__).resolve().parents[1] / "examples" / "players.csv"
    with pytest.raises(SystemExit):
        main([str(source), str(tmp_path / "out.csv"), "--max-exposure", "A_QB"])
