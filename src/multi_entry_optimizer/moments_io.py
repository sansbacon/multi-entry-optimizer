"""Read and write `Moments` (player variance/covariance) as JSON.

File format::

    {
      "scoring_version": "dk-classic-2026",
      "as_of": "2026-09-10",
      "missing_covariance_policy": "assume_independent",
      "psd_tolerance": 1e-6,
      "variance": {"A_QB": 64.0, "A_WR1": 49.0},
      "covariance": [["A_QB", "A_WR1", 20.5]]
    }

``variance`` maps every player ID to its score variance. ``covariance``
lists nonzero off-diagonal pairs as ``[id, id, value]`` in either order;
pairs that are not listed follow ``missing_covariance_policy`` (currently
only "assume_independent", i.e. zero). ``psd_tolerance`` is optional.
The loader only checks the file's structure; `validate_moments` checks the
numbers against a specific player pool when lineups are generated.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from .lineups import Moments

REQUIRED_KEYS = ("scoring_version", "as_of", "missing_covariance_policy", "variance")


def load_moments(path: Path) -> Moments:
    """Load a Moments JSON file (see the module docstring for the format)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise ValueError(f"{path.name} is missing keys: {', '.join(missing)}")
    variance = data["variance"]
    if not isinstance(variance, dict) or not variance:
        raise ValueError("variance must be a non-empty object mapping player IDs to numbers")
    covariance: dict[tuple[str, str], float] = {}
    for k, entry in enumerate(data.get("covariance", [])):
        if not (isinstance(entry, list) and len(entry) == 3 and all(isinstance(x, str) for x in entry[:2])):
            raise ValueError(f"covariance entry {k} must be [id, id, value]")
        a, b, value = entry
        pair = (a, b) if a < b else (b, a)
        if pair in covariance:
            raise ValueError(f"covariance pair {pair} is listed more than once")
        covariance[pair] = _number(value, f"covariance for {pair}")
    return Moments(
        scoring_version=str(data["scoring_version"]),
        as_of=str(data["as_of"]),
        player_ids=tuple(str(pid) for pid in variance),
        variance=tuple(_number(v, f"variance for {pid!r}") for pid, v in variance.items()),
        covariance=covariance,
        missing_covariance_policy=str(data["missing_covariance_policy"]),
        psd_tolerance=_number(data.get("psd_tolerance", 1e-6), "psd_tolerance"),
    )


def save_moments(path: Path, moments: Moments) -> None:
    """Write `moments` in the format `load_moments` reads."""
    data = {
        "scoring_version": moments.scoring_version,
        "as_of": moments.as_of,
        "missing_covariance_policy": moments.missing_covariance_policy,
        "psd_tolerance": moments.psd_tolerance,
        "variance": dict(zip(moments.player_ids, moments.variance, strict=True)),
        "covariance": [[a, b, value] for (a, b), value in sorted(moments.covariance.items())],
    }
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    return float(value)
