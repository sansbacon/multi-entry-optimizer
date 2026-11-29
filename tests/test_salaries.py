"""Tests for DraftKings/FanDuel salary import and projection merging (#4).

The salary files are built from the fictional example pool in each site's
column layout; they are not real site exports.
"""

import csv
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest

from multi_entry_optimizer import (
    UPLOAD_HEADERS,
    Config,
    generate_lineups,
    load_players,
    load_site_salaries,
    main,
    merge_projections,
)
from multi_entry_optimizer.salaries import normalize_name

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "players.csv"
DK_HEADER = ["Position", "Name + ID", "Name", "ID", "Roster Position", "Salary", "Game Info",
             "TeamAbbrev", "AvgPointsPerGame"]
FD_HEADER = ["Id", "Position", "First Name", "Nickname", "Last Name", "FPPG", "Played", "Salary",
             "Game", "Team", "Opponent", "Injury Indicator", "Injury Details", "Tier", "Roster Position"]


@pytest.fixture
def pool():
    return load_players(EXAMPLE)


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def game(p):
    away, home = sorted((p.team, p.opponent))
    return f"{away}@{home}"


@pytest.fixture
def dk_file(tmp_path, pool):
    rows = [[p.position, f"{p.name} ({p.id})", p.name, p.id,
             f"{p.position}/FLEX" if p.position in ("RB", "WR", "TE") else p.position,
             p.salary, f"{game(p)} 09/13/2026 01:00PM ET", p.team, "0.0"] for p in pool]
    rows.append(["K", "Some Kicker (K1)", "Some Kicker", "K1", "K", 4000, "A@B 09/13/2026 01:00PM ET", "A", "0"])
    return write_csv(tmp_path / "DKSalaries.csv", DK_HEADER, rows)


@pytest.fixture
def fd_file(tmp_path, pool):
    rows = [[f"9999-{p.id}", "D" if p.position == "DST" else p.position, "", p.name, "", "0", "1",
             p.salary, game(p), p.team, p.opponent, "", "", "", p.position] for p in pool]
    return write_csv(tmp_path / "fd_players.csv", FD_HEADER, rows)


@pytest.fixture
def projections_by_id(tmp_path, pool):
    return write_csv(tmp_path / "proj.csv", ["id", "projection"], [[p.id, p.projection] for p in pool])


def test_load_draftkings_salaries(dk_file, pool):
    players = load_site_salaries(dk_file, "draftkings")
    assert len(players) == len(pool)  # kicker skipped
    by_id = {p.id: p for p in players}
    for original in pool:
        loaded = by_id[original.id]
        assert (loaded.position, loaded.team, loaded.opponent, loaded.salary) == (
            original.position, original.team, original.opponent, original.salary)
        assert loaded.projection == 0.0


def test_load_fanduel_salaries_maps_defense(fd_file, pool):
    players = load_site_salaries(fd_file, "fanduel")
    assert len(players) == len(pool)
    dst = [p for p in players if p.position == "DST"]
    assert len(dst) == 4
    assert all(p.id.startswith("9999-") for p in players)


def test_wrong_site_is_reported(dk_file):
    with pytest.raises(ValueError, match="looks like a draftkings file"):
        load_site_salaries(dk_file, "fanduel")


def test_bad_game_info(tmp_path):
    path = write_csv(tmp_path / "dk.csv", DK_HEADER,
                     [["QB", "X (1)", "X", "1", "QB", 5000, "Postponed", "A", "0"]])
    with pytest.raises(ValueError, match=r"row 2.*Game Info"):
        load_site_salaries(path, "draftkings")


def test_merge_by_id_round_trips_the_pool(dk_file, projections_by_id, pool):
    result = merge_projections(load_site_salaries(dk_file, "draftkings"), projections_by_id)
    assert without_kickoff(result.players) == set(pool)
    assert result.dropped == () and result.unused == ()


def test_missing_projection_is_an_error_unless_dropped(tmp_path, dk_file, pool):
    keep = [p for p in pool if p.id != "A_WR3"]
    proj = write_csv(tmp_path / "p.csv", ["id", "projection"],
                     [[p.id, p.projection] for p in keep] + [["not_on_slate", 5]])
    salaries = load_site_salaries(dk_file, "draftkings")
    with pytest.raises(ValueError, match=r"1 players have no projection.*A_WR3"):
        merge_projections(salaries, proj)
    result = merge_projections(salaries, proj, drop_unprojected=True)
    assert result.dropped == ("A_WR3",)
    assert result.unused == (len(keep) + 2,)
    assert "A_WR3" not in {p.id for p in result.players}


def test_duplicate_projection_rows(tmp_path, dk_file):
    proj = write_csv(tmp_path / "p.csv", ["id", "projection"], [["A_QB", 1], ["A_QB", 2]])
    with pytest.raises(ValueError, match="Duplicate projection"):
        merge_projections(load_site_salaries(dk_file, "draftkings"), proj, drop_unprojected=True)


def test_non_numeric_projection(tmp_path, dk_file):
    proj = write_csv(tmp_path / "p.csv", ["id", "projection"], [["A_QB", "n/a"]])
    with pytest.raises(ValueError, match="row 2"):
        merge_projections(load_site_salaries(dk_file, "draftkings"), proj, drop_unprojected=True)


@pytest.mark.parametrize("raw, expected", [
    ("D.J. Moore Jr.", "djmoore"), ("DJ Moore", "djmoore"), ("Amon-Ra St. Brown", "amonrastbrown"),
    ("Odell Beckham III", "odellbeckham"), ("V", "v"),
])
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


def test_merge_by_name_with_team_and_dst_by_team(tmp_path, dk_file, pool):
    rows = []
    for p in pool:
        if p.position == "DST":
            rows.append([f"Team {p.team} Defense", p.team, "DST", p.projection])
        else:
            rows.append([p.name.upper() + " Jr.", p.team, p.position, p.projection])
    proj = write_csv(tmp_path / "p.csv", ["name", "team", "position", "projection"], rows)
    result = merge_projections(load_site_salaries(dk_file, "draftkings"), proj, key="name")
    assert without_kickoff(result.players) == set(pool)


def test_ambiguous_name_without_team(tmp_path):
    rows = [["QB", "Same Name (1)", "Same Name", "1", "QB", 5000, "A@B 1", "A", "0"],
            ["WR", "Same Name (2)", "Same Name", "2", "WR", 5000, "A@B 1", "B", "0"]]
    salaries = load_site_salaries(write_csv(tmp_path / "dk.csv", DK_HEADER, rows), "draftkings")
    proj = write_csv(tmp_path / "p.csv", ["name", "projection"], [["Same Name", 10]])
    with pytest.raises(ValueError, match="matches several players"):
        merge_projections(salaries, proj, key="name", drop_unprojected=True)


def test_cli_with_salary_file(tmp_path, dk_file, projections_by_id, pool):
    output = tmp_path / "upload.csv"
    assert main(["--salaries", str(dk_file), "--projections", str(projections_by_id),
                 "--lineups", "3", str(output)]) == 0
    rows = output.read_text(encoding="utf-8").splitlines()
    assert tuple(rows[0].split(",")) == UPLOAD_HEADERS["draftkings"]
    expected = generate_lineups(pool, Config(num_lineups=3))
    assert [set(r.split(",")) for r in rows[1:]] == [set(lu.ids) for lu in expected]


def test_cli_argument_combinations(tmp_path, dk_file, projections_by_id):
    output = str(tmp_path / "o.csv")
    for argv in (["--salaries", str(dk_file), output],
                 ["--projections", str(projections_by_id), str(EXAMPLE), output],
                 ["--salaries", str(dk_file), "--projections", str(projections_by_id), str(EXAMPLE), output],
                 [output]):
        with pytest.raises(SystemExit):
            main(argv)


def without_kickoff(players):
    return {replace(p, game_time=None) for p in players}


def test_draftkings_kickoff_times_are_read(dk_file):
    players = load_site_salaries(dk_file, "draftkings")
    assert {p.game_time for p in players} == {datetime(2026, 9, 13, 13, 0)}


def test_ownership_and_game_time_columns_are_merged(tmp_path, fd_file, pool):
    rows = [[f"9999-{p.id}", p.projection, f"{i % 30}%", "2026-09-13T16:25" if p.team in "CD" else ""]
            for i, p in enumerate(pool)]
    proj = write_csv(tmp_path / "p.csv", ["id", "projection", "ownership", "game_time"], rows)
    result = merge_projections(load_site_salaries(fd_file, "fanduel"), proj)
    by_id = {p.id: p for p in result.players}
    assert by_id["9999-A_QB"].ownership == 0.0
    assert by_id["9999-A_QB"].game_time is None
    assert by_id["9999-C_QB"].game_time == datetime(2026, 9, 13, 16, 25)
    assert sorted({p.ownership for p in result.players}) == sorted({float(i % 30) for i in range(len(pool))})
