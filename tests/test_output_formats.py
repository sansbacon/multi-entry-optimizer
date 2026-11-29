"""Tests for site upload and readable output formats (#3)."""

import csv
from pathlib import Path

import pytest

from multi_entry_optimizer import (
    SLOTS,
    UPLOAD_HEADERS,
    Config,
    generate_lineups,
    load_players,
    main,
    write_lineups,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "players.csv"


@pytest.fixture
def pool():
    return load_players(EXAMPLE)


@pytest.fixture
def lineups(pool):
    return generate_lineups(pool, Config(num_lineups=3, max_overlap=6))


def read(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.reader(stream))


@pytest.mark.parametrize("site", ["draftkings", "fanduel"])
def test_upload_formats_are_ids_only_in_slot_order(tmp_path, lineups, site):
    output = tmp_path / "upload.csv"
    write_lineups(output, lineups, site)
    rows = read(output)
    assert tuple(rows[0]) == UPLOAD_HEADERS[site]
    assert len(rows) == 4
    for row, lineup in zip(rows[1:], lineups, strict=True):
        assert row == [p.id for p in lineup.slot_players()]


def test_upload_headers():
    assert UPLOAD_HEADERS["draftkings"] == ("QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "DST")
    assert UPLOAD_HEADERS["fanduel"][-1] == "DEF"


def test_readable_format(tmp_path, lineups):
    output = tmp_path / "readable.csv"
    write_lineups(output, lineups, "readable")
    rows = read(output)
    assert rows[0] == ["lineup", *SLOTS, "salary", "projection"]
    first = lineups[0]
    assert rows[1][0] == "1"
    assert rows[1][1:10] == [f"{p.name} ({p.team})" for p in first.slot_players()]
    assert int(rows[1][10]) == first.salary
    assert float(rows[1][11]) == pytest.approx(first.projection, abs=0.005)


def test_ids_format_is_the_python_default(tmp_path, lineups):
    output = tmp_path / "ids.csv"
    write_lineups(output, lineups)
    assert read(output)[0] == [*SLOTS, "salary", "projection"]


def test_unknown_format_leaves_existing_file(tmp_path, lineups):
    output = tmp_path / "out.csv"
    output.write_text("unchanged", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown output format"):
        write_lineups(output, lineups, "xml")
    assert output.read_text(encoding="utf-8") == "unchanged"


@pytest.mark.parametrize("site", ["draftkings", "fanduel"])
def test_cli_defaults_to_the_site_upload_format(tmp_path, site):
    output = tmp_path / "out.csv"
    assert main([str(EXAMPLE), str(output), "--site", site, "--lineups", "2"]) == 0
    assert tuple(read(output)[0]) == UPLOAD_HEADERS[site]


def test_cli_format_flag(tmp_path):
    output = tmp_path / "out.csv"
    assert main([str(EXAMPLE), str(output), "--format", "readable"]) == 0
    assert read(output)[0][0] == "lineup"
