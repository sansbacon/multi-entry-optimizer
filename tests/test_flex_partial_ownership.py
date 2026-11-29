"""Tests for FLEX by kickoff (#6), partial output (#7), and ownership (#9)."""

import csv
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from test_lineups import legal

from multi_entry_optimizer import (
    Config,
    Lineup,
    OptimizationError,
    generate_lineups,
    load_players,
    main,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "players.csv"
KICKOFF = datetime(2026, 9, 13, 13, 0)


@pytest.fixture
def pool():
    return load_players(EXAMPLE)


def by_id(pool):
    return {p.id: p for p in pool}


def four_wr_lineup(pool, times=None):
    ids = ["A_QB", "A_RB1", "B_RB1", "A_WR1", "B_WR1", "C_WR1", "D_WR1", "A_TE", "C_DST"]
    players = [by_id(pool)[pid] for pid in ids]
    if times:
        players = [replace(p, game_time=times.get(p.id, KICKOFF)) for p in players]
    return Lineup(tuple(players))


def test_flex_without_game_times_keeps_input_order(pool):
    slots = four_wr_lineup(pool).slot_players()
    assert slots[7].id == "D_WR1"


def test_flex_goes_to_latest_kickoff(pool):
    late = {"B_WR1": KICKOFF + timedelta(hours=7)}
    slots = four_wr_lineup(pool, late).slot_players()
    assert slots[7].id == "B_WR1"
    assert {p.id for p in slots[3:6]} == {"A_WR1", "C_WR1", "D_WR1"}


def test_flex_ties_keep_input_order(pool):
    slots = four_wr_lineup(pool, {}).slot_players()  # everyone at the same kickoff
    assert slots[7].id == "D_WR1"


def test_flex_needs_every_candidate_timed(pool):
    lineup = four_wr_lineup(pool, {"B_WR1": KICKOFF + timedelta(hours=7)})
    players = tuple(replace(p, game_time=None) if p.id == "A_WR1" else p for p in lineup.players)
    assert Lineup(players).slot_players()[7].id == "D_WR1"


def test_csv_game_time_and_ownership_columns(tmp_path, pool):
    source = tmp_path / "players.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "name", "position", "team", "opponent", "salary", "projection",
                         "game_time", "ownership"])
        for i, p in enumerate(pool):
            late = p.team in ("C", "D")
            writer.writerow([p.id, p.name, p.position, p.team, p.opponent, p.salary, p.projection,
                             "2026-09-13T16:25" if late else "2026-09-13T13:00", f"{i}%" if i % 2 else i])
    loaded = load_players(source)
    assert by_id(loaded)["C_QB"].game_time == datetime(2026, 9, 13, 16, 25)
    assert [p.ownership for p in loaded] == [float(i) for i in range(len(pool))]


def test_mixed_timezone_awareness_rejected(pool):
    mixed = [replace(pool[0], game_time=KICKOFF.replace(tzinfo=UTC)),
             replace(pool[1], game_time=KICKOFF), *pool[2:]]
    with pytest.raises(ValueError, match="UTC offset"):
        generate_lineups(mixed)


@pytest.mark.parametrize("value", [-1.0, 101.0, float("nan")])
def test_invalid_ownership_rejected(pool, value):
    with pytest.raises(ValueError, match="Ownership"):
        generate_lineups([replace(pool[0], ownership=value), *pool[1:]])


def test_partial_lineups_on_error(pool):
    config = Config(num_lineups=2, max_overlap=0, locks=("A_QB",))
    with pytest.raises(OptimizationError, match="Lineup 2/2") as info:
        generate_lineups(pool, config)
    assert len(info.value.partial_lineups) == 1
    assert legal(info.value.partial_lineups[0], replace(config, num_lineups=1))


def test_cli_allow_partial_writes_solved_lineups(tmp_path, capsys):
    output = tmp_path / "out.csv"
    code = main([str(EXAMPLE), str(output), "--lineups", "2", "--max-overlap", "0",
                 "--lock", "A_QB", "--allow-partial", "--format", "ids"])
    assert code == 2
    captured = capsys.readouterr()
    assert "Writing the 1 lineups solved so far" in captured.err
    assert len(output.read_text(encoding="utf-8").splitlines()) == 2


def test_cli_without_allow_partial_mentions_the_flag(tmp_path, capsys):
    output = tmp_path / "out.csv"
    assert main([str(EXAMPLE), str(output), "--lineups", "2", "--max-overlap", "0", "--lock", "A_QB"]) == 1
    assert "--allow-partial" in capsys.readouterr().err
    assert not output.exists()


def test_cli_allow_partial_with_nothing_solved(tmp_path):
    output = tmp_path / "out.csv"
    assert main([str(EXAMPLE), str(output), "--lock", "A_QB", "--lock", "B_QB", "--allow-partial"]) == 1
    assert not output.exists()


def owned(pool):
    # Ownership roughly tracks projection, as it tends to in practice.
    return tuple(replace(p, ownership=round(p.projection, 1)) for p in pool)


def total_ownership(lineup):
    return sum(p.ownership for p in lineup.players)


def test_max_total_ownership_binds(pool):
    players = owned(pool)
    baseline = generate_lineups(players, Config(num_lineups=3, max_overlap=6))
    cap = min(total_ownership(lu) for lu in baseline) - 5
    config = Config(num_lineups=3, max_overlap=6, max_total_ownership=cap)
    lineups = generate_lineups(players, config)
    assert all(total_ownership(lu) <= cap + 1e-6 for lu in lineups)
    assert all(legal(lu, config) for lu in lineups)


def test_ownership_penalty(pool):
    players = owned(pool)
    plain = generate_lineups(players, Config(num_lineups=3, max_overlap=6))
    zero = generate_lineups(players, Config(num_lineups=3, max_overlap=6, ownership_penalty=0.0))
    assert [lu.ids for lu in plain] == [lu.ids for lu in zero]
    # Make the best lineup's most-used team very highly owned, so a penalty
    # should steer away from it.
    best, = generate_lineups(players, Config())
    heavy = max("ABCD", key=lambda t: sum(p.team == t for p in best.players))
    skewed = tuple(replace(p, ownership=50.0 if p.team == heavy else 1.0) for p in players)
    penalized, = generate_lineups(skewed, Config(ownership_penalty=1.0))
    assert sum(p.team == heavy for p in penalized.players) < sum(p.team == heavy for p in best.players)
    assert penalized.projection <= best.projection + 1e-9


def test_ownership_controls_need_ownership_for_everyone(pool):
    with pytest.raises(ValueError, match="need ownership for every player"):
        generate_lineups(pool, Config(max_total_ownership=100))
    with pytest.raises(ValueError, match="ownership_penalty"):
        generate_lineups(owned(pool), Config(ownership_penalty=-1))


def test_cli_ownership_flags(tmp_path):
    source = tmp_path / "players.csv"
    with source.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "name", "position", "team", "opponent", "salary", "projection", "ownership"])
        for p in owned(load_players(EXAMPLE)):
            writer.writerow([p.id, p.name, p.position, p.team, p.opponent, p.salary, p.projection, p.ownership])
    output = tmp_path / "out.csv"
    assert main([str(source), str(output), "--lineups", "2", "--max-total-ownership", "150",
                 "--ownership-penalty", "0.1"]) == 0
