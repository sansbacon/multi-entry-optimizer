"""Import DraftKings/FanDuel salary exports and join them with projections.

The sites' own player-list downloads already contain player IDs, positions,
teams, opponents, and salaries, but no projections. `load_site_salaries`
parses one of those files into `Player` records with a placeholder
projection, and `merge_projections` fills in projections from a separate
CSV. Matching is strict: a player without a projection is never silently
given zero points; it is either an error or explicitly dropped.

Supported layouts (classic NFL contests):

* DraftKings ``DKSalaries.csv``: ``Position, Name + ID, Name, ID,
  Roster Position, Salary, Game Info, TeamAbbrev, AvgPointsPerGame``.
  The opponent is read from ``Game Info`` (e.g. ``BUF@NYJ 09/10/2023
  01:00PM ET``).
* FanDuel player list: ``Id, Position, First Name, Nickname, Last Name,
  FPPG, Played, Salary, Game, Team, Opponent, ...``. FanDuel's ``D``
  position is mapped to ``DST``.

Extra columns are ignored. Site layouts change occasionally; if a file is
rejected, compare its header with the columns listed above.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from .lineups import Player, parse_game_time, parse_ownership, validate_players

SITE_COLUMNS: dict[str, frozenset[str]] = {
    "draftkings": frozenset({"Position", "Name", "ID", "Salary", "Game Info", "TeamAbbrev"}),
    "fanduel": frozenset({"Id", "Position", "Salary", "Team", "Opponent"}),
}
POSITION_ALIASES = {"D": "DST", "DEF": "DST", "DST": "DST"}
_GAME_INFO = re.compile(r"^\s*([A-Za-z0-9]+)@([A-Za-z0-9]+)\b")
_GAME_INFO_TIME = re.compile(r"(\d{2}/\d{2}/\d{4}) (\d{1,2}:\d{2}[AP]M)")
_NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv", "v"})


@dataclass(frozen=True)
class MergeResult:
    """Outcome of `merge_projections`.

    players: the projected player pool, ready for `generate_lineups`.
    dropped: IDs of salary-file players without a projection that were
        dropped (only non-empty when drop_unprojected=True).
    unused: CSV line numbers (the header is line 1) of projection rows
        that matched no player in the salary file, often players who are
        not on this slate.
    """

    players: tuple[Player, ...]
    dropped: tuple[str, ...]
    unused: tuple[int, ...]


def _position(raw: str) -> str:
    value = raw.strip().upper()
    return POSITION_ALIASES.get(value, value)


def _salary(raw: str) -> int:
    return int(raw.strip().replace("$", "").replace(",", ""))


def _kickoff_from_game_info(game_info: str) -> datetime | None:
    """Kickoff from DraftKings Game Info ("BUF@NYJ 09/10/2023 01:00PM ET"),
    as a naive datetime in the site's listed time zone; None if absent."""
    match = _GAME_INFO_TIME.search(game_info)
    if match is None:
        return None
    return datetime.strptime(f"{match.group(1)} {match.group(2)}", "%m/%d/%Y %I:%M%p")


def _opponent_from_game_info(team: str, game_info: str) -> str:
    match = _GAME_INFO.match(game_info)
    if match is None:
        raise ValueError(f"cannot read the matchup from Game Info {game_info!r}")
    away, home = match.group(1).upper(), match.group(2).upper()
    if team == away:
        return home
    if team == home:
        return away
    raise ValueError(f"team {team!r} is not in Game Info {game_info!r}")


def _read_rows(path: Path, site: str) -> list[dict[str, str]]:
    if site not in SITE_COLUMNS:
        raise ValueError(f"Unknown site: {site!r}. Choices: {sorted(SITE_COLUMNS)}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = {name.strip() for name in reader.fieldnames or () if name}
        missing = SITE_COLUMNS[site] - header
        if missing:
            other = [s for s, cols in SITE_COLUMNS.items() if s != site and cols <= header]
            hint = f" It looks like a {other[0]} file; check --site." if other else ""
            raise ValueError(f"{path.name} is missing {site} salary columns: "
                             f"{', '.join(sorted(missing))}.{hint}")
        return [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in reader]


def load_site_salaries(path: Path, site: str) -> tuple[Player, ...]:
    """Parse a DraftKings or FanDuel salary export into players.

    Every player's projection is 0.0 until `merge_projections` fills it in.
    Positions outside QB/RB/WR/TE/DST (e.g. kickers) are skipped.
    """
    players: list[Player] = []
    for line, row in enumerate(_read_rows(path, site), 2):
        try:
            position = _position(row["Position"])
            if position not in ("QB", "RB", "WR", "TE", "DST"):
                continue
            if site == "draftkings":
                team = row["TeamAbbrev"].upper()
                players.append(Player(
                    id=row["ID"], name=row["Name"], position=position, team=team,
                    opponent=_opponent_from_game_info(team, row["Game Info"]),
                    salary=_salary(row["Salary"]), projection=0.0,
                    game_time=_kickoff_from_game_info(row["Game Info"]),
                ))
            else:
                name = row.get("Nickname") or f"{row.get('First Name', '')} {row.get('Last Name', '')}".strip()
                players.append(Player(
                    id=row["Id"], name=name, position=position, team=row["Team"].upper(),
                    opponent=row["Opponent"].upper(), salary=_salary(row["Salary"]), projection=0.0,
                ))
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Invalid {site} salary row {line}: {exc}") from exc
    validate_players(players)
    return tuple(players)


def normalize_name(name: str) -> str:
    """Case-, punctuation-, and suffix-insensitive name key
    ("D.J. Moore Jr." and "DJ Moore" both become "djmoore")."""
    words = re.sub(r"[^a-z0-9 ]", "", name.casefold().replace("-", " ")).split()
    while len(words) > 1 and words[-1] in _NAME_SUFFIXES:
        words.pop()
    return "".join(words)


def merge_projections(
    players: Sequence[Player], projections_path: Path, *, key: str = "id",
    drop_unprojected: bool = False,
) -> MergeResult:
    """Fill in projections for `players` from a CSV.

    key="id": the CSV needs ``id`` and ``projection`` columns; IDs must
    match the salary file's IDs exactly.

    key="name": the CSV needs ``name`` and ``projection`` columns. Names are
    compared with `normalize_name`. If the CSV also has a ``team`` column,
    the team must match too, which disambiguates players who share a name.
    Rows whose ``position`` column is DST/D/DEF match the defense by team
    alone, since defense names differ between sources ("Bills" vs. "Buffalo
    Bills").

    Players with no projection raise ValueError unless drop_unprojected is
    True, in which case they are removed and listed in `MergeResult.dropped`.

    Optional columns: ``ownership`` (percent) fills `Player.ownership`, and
    ``game_time`` (ISO 8601) fills or replaces `Player.game_time`, e.g. for
    FanDuel files, which carry no kickoff times. Empty cells are skipped.
    """
    if key not in ("id", "name"):
        raise ValueError("key must be 'id' or 'name'")
    with projections_path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        header = {name.strip() for name in reader.fieldnames or () if name}
        if not {key, "projection"} <= header:
            raise ValueError(f"{projections_path.name} needs columns: {key}, projection")
        rows = [{(k or "").strip(): (v or "").strip() for k, v in row.items()} for row in reader]
    use_team = key == "name" and "team" in header

    def player_keys(p: Player) -> list[tuple[str, ...]]:
        if key == "id":
            return [("id", p.id)]
        keys: list[tuple[str, ...]] = [("name", normalize_name(p.name), p.team if use_team else "")]
        if p.position == "DST":
            keys.append(("dst", p.team))
        return keys

    index: dict[tuple[str, ...], list[int]] = {}
    for i, p in enumerate(players):
        for k in player_keys(p):
            index.setdefault(k, []).append(i)

    projections: dict[int, float] = {}
    extras: dict[int, dict[str, object]] = {}
    unused: list[int] = []
    seen: dict[tuple[str, ...], int] = {}
    for line, row in enumerate(rows, 2):
        try:
            value = float(row["projection"])
            extra: dict[str, object] = {}
            if row.get("ownership"):
                extra["ownership"] = parse_ownership(row["ownership"])
            if row.get("game_time"):
                extra["game_time"] = parse_game_time(row["game_time"])
        except ValueError as exc:
            raise ValueError(f"Invalid projection row {line}: {exc}") from exc
        if key == "id":
            row_key: tuple[str, ...] = ("id", row["id"])
        elif use_team and _position(row.get("position", "")) == "DST":
            row_key = ("dst", row["team"].upper())
        else:
            row_key = ("name", normalize_name(row["name"]), row["team"].upper() if use_team else "")
        if row_key in seen:
            raise ValueError(f"Duplicate projection for {row_key[1]!r} on rows {seen[row_key]} and {line}")
        seen[row_key] = line
        matches = index.get(row_key, [])
        if not matches:
            unused.append(line)
            continue
        if len(matches) > 1:
            names = ", ".join(players[i].id for i in matches)
            raise ValueError(f"Projection row {line} matches several players ({names}); "
                             "add a team column or match by id")
        projections[matches[0]] = value
        extras[matches[0]] = extra

    missing = [p.id for i, p in enumerate(players) if i not in projections]
    if missing and not drop_unprojected:
        shown = ", ".join(missing[:10]) + (" ..." if len(missing) > 10 else "")
        raise ValueError(f"{len(missing)} players have no projection ({shown}). Add projections "
                         "or pass drop_unprojected=True (--drop-unprojected) to leave them out.")
    merged = tuple(replace(p, projection=projections[i], **extras[i])  # type: ignore[arg-type]
                   for i, p in enumerate(players) if i in projections)
    validate_players(merged)
    return MergeResult(merged, tuple(missing), tuple(unused))
