# multi-entry-optimizer

Open-source, mixed-integer NFL classic-contest daily fantasy sports (DFS)
lineup generation in Python, using only open-source solvers (SciPy's
`milp`, backed by HiGHS). No commercial solver, account, network service,
or license key is required.

Not affiliated with, endorsed by, or sponsored by the National Football
League (NFL), DraftKings, FanDuel, or any fantasy sports operator.

This project implements and extends the integer-programming approach of
Hunter, Vielma, and Zaman's *Picking Winners Using Integer Programming*
(freely available on [arXiv](https://arxiv.org/abs/1604.01455)), adapted
from the authors' own fantasy-hockey reference implementation
([dscotthunter/Fantasy-Hockey-IP-Code](https://github.com/dscotthunter/Fantasy-Hockey-IP-Code))
to NFL classic-contest rules. See [NOTICE.md](https://github.com/sansbacon/multi-entry-optimizer/blob/main/NOTICE.md) for full
attribution and licensing details, and [CHANGELOG.md](https://github.com/sansbacon/multi-entry-optimizer/blob/main/CHANGELOG.md) for
the full development history.

## Install

Requires Python 3.11 or newer.

```powershell
python -m pip install multi-entry-optimizer
```

From a source checkout instead:

```powershell
python -m pip install -e .
```

## Quickstart

```powershell
multi-entry-optimizer examples\players.csv lineups.csv --lineups 20 --max-overlap 7
```

The output is a DraftKings bulk-upload CSV (use `--site fanduel` for
FanDuel, or `--format readable` to see names). With a site's own salary
download and a projections file instead of a prepared player CSV:

```powershell
multi-entry-optimizer --salaries DKSalaries.csv --projections projections.csv --drop-unprojected lineups.csv --lineups 20
```

Or from Python:

```python
from pathlib import Path
from multi_entry_optimizer import Config, generate_lineups, load_players, write_lineups

players = load_players(Path("examples") / "players.csv")
lineups = generate_lineups(players, Config(num_lineups=20, max_overlap=7))
write_lineups(Path("lineups.csv"), lineups)
```

## Features

- **Core lineup generation** (`multi_entry_optimizer`): sequential,
  projection-maximizing MILP with DraftKings/FanDuel classic-contest
  rules, overlap control, locks/excludes, QB stacking, bring-back, and
  DST-vs-offense avoidance.
- **Portfolio controls**: per-player and global exposure limits,
  seeded projection randomness for diversity, and optional projected
  ownership caps or penalties. See
  [Exposure, randomness, and output formats](#exposure-randomness-and-output-formats)
  and [Ownership](#ownership).
- **Site files in and out**: read DraftKings/FanDuel salary downloads
  joined with your projections, and write each site's bulk-upload CSV.
- **Strategic and stacking options** (opt-in): team-concentration bounds,
  a secondary same-team stack from a different game, and FLEX-position
  restriction. See [Strategic and stacking options](#strategic-and-stacking-options).
- **Named strategy presets** (`STRATEGIES`/`apply_strategy`): common
  stack/bring-back/avoidance combinations by name.
- **Optional moment-aware constraints**: variance floors, covariance
  caps, and correlation ceilings via a linearized MILP, plus post-solve
  variance/covariance/correlation diagnostics, from Python or a moments
  JSON file on the command line. See
  [Moment-aware constraints](#moment-aware-constraints-optional).
- **`multi_entry_optimizer.probability`** (optional): Gaussian and Monte
  Carlo success-probability diagnostics (also `--diagnostics` on the
  command line), plus greedy scenario-coverage portfolio selection. See
  [Probability diagnostics](#probability-diagnostics-optional).
- **`multi_entry_optimizer.evaluation`** (optional tooling): historical
  contest replay, chronological calibration splitting, projection
  blending, and correlation estimation, fully independent of lineup
  generation. See [Historical evaluation](#historical-evaluation-optional-tooling).

All optional features default to the original, unrestricted behavior;
nothing above changes a default unless you set it explicitly.

## Input

Provide a UTF-8 CSV with these columns (additional columns are ignored):

```csv
id,name,position,team,opponent,salary,projection
12345,Example Receiver,WR,BUF,NYJ,6500,18.75
```

- `id`: unique player ID, retained as text, including leading zeroes.
- `position`: exactly one of QB, RB, WR, TE, DST. Multi-position strings,
  kickers, and showdown captain slots are not supported.
- `team`, `opponent`: consistent abbreviations for a single slate, without
  home/away prefixes. A team can have only one opponent.
- `salary`: positive integer, no currency symbol or thousands separator.
- `projection`: finite floating-point fantasy points, including zero or
  negative values. Supply projections using the selected contest's scoring.
- `game_time` (optional): ISO 8601 kickoff, e.g. `2026-09-13T13:00` or
  with an offset (`2026-09-13T13:00-04:00`); use one style for the whole
  file. When every FLEX candidate has one, the latest-starting candidate
  is placed in FLEX so the entry stays swappable late.
- `ownership` (optional): projected ownership in percent (`12.5` or
  `12.5%`), used only by the [ownership](#ownership) options.

CSV headers are lowercase and case-sensitive. Position and team values
are normalized to uppercase. Empty pools, missing values, duplicate IDs,
invalid positions, and inconsistent opponents are rejected.
Supply only available players from the selected contest; the optimizer
does not fetch projections, injuries, start times, or salary feeds.
[`examples/players.csv`](https://github.com/sansbacon/multi-entry-optimizer/blob/main/examples/players.csv) is entirely fictional and
illustrates the schema.

### Site salary files instead

`--salaries FILE --projections FILE` builds the player pool from the
site's own player-list download (DraftKings `DKSalaries.csv` or the
FanDuel player list, matching `--site`) plus a projections CSV:

- `--match-by id` (default): the projections CSV needs `id` and
  `projection` columns, with the site's player IDs.
- `--match-by name`: it needs `name` and `projection`. Names are compared
  ignoring case, punctuation, and Jr./Sr./II/III suffixes. Add a `team`
  column to tell apart players who share a name; rows with
  `position` DST (or D/DEF) are matched to the defense by team alone.
- Salary-file players without a projection are an error unless you pass
  `--drop-unprojected`, which leaves them out. Projection rows that match
  nobody (players not on this slate) are counted in a note.
- Kickers and other unsupported positions in the salary file are skipped.

From Python: `merge_projections(load_site_salaries(path, "draftkings"),
projections_path, key="id", drop_unprojected=True).players`.

## NFL classic presets

Both presets use **QB, RB, RB, WR, WR, WR, TE, FLEX, DST**.
FLEX permits RB, WR, or TE, never QB or DST.

| Preset | Salary cap | Minimum teams | Minimum games | Maximum players per team |
| --- | ---: | ---: | ---: | ---: |
| `draftkings` | $50,000 | 2 | 2 | 9 (no additional team cap) |
| `fanduel` | $60,000 | 3 | 1 | 4, including DST |

These are classic-format assumptions, not automatic discovery of current
contest rules. Three FanDuel teams necessarily span at least two games
in a consistent slate. Check the specific contest's requirements before
entry. Single-game/showdown, college, best-ball, late-swap, and unusual
contest formats are outside this implementation.

## CLI usage

```powershell
# 100-lineup portfolio, with at most seven shared players.
multi-entry-optimizer examples\players.csv lineups.csv --lineups 100 --max-overlap 7

# QB + two WR/TE teammates, plus an opposing skill player.
multi-entry-optimizer examples\players.csv lineups.csv --lineups 20 --stack 2 --bring-back

# FanDuel with per-lineup lock/exclude controls and a minimum spend.
multi-entry-optimizer examples\players.csv lineups.csv --site fanduel --lineups 5 --lock A_QB --exclude B_DST --min-salary 45000

# 20 lineups, no player in more than half, A_QB in at most 25%, with seeded randomness.
multi-entry-optimizer examples\players.csv lineups.csv --lineups 20 --global-max-exposure 0.5 --max-exposure A_QB=25% --randomness 0.1 --seed 7
```

`python -m multi_entry_optimizer` also works, without adding the scripts
directory to PATH.

Options:

- `--lineups`: positive count; default 1.
- `--max-overlap`: 0 through 8, default 7. Applied to every pair of
  generated lineups; 8 prevents duplicate player sets.
- `--stack`: 0 (default), 1, or 2 same-team WR/TE players with the QB.
- `--bring-back`: requires a nonzero stack; at least one opposing RB/WR/TE.
- DST-versus-offense avoidance is **on by default**, even without a QB
  stack. Use `--allow-dst-opponents` for a pure positional/salary baseline.
  This is a strategy constraint, not a site eligibility rule.
- `--min-salary`: optional minimum total salary.
- `--lock`, `--exclude`: repeat for multiple exact input IDs. Locks apply
  to every lineup and can make restrictive overlap settings infeasible.
- `--time-limit`: positive seconds **per lineup**, default 60.
- `--format`: `draftkings`, `fanduel`, `readable`, or `ids`; defaults to
  the `--site` bulk-upload format.
- `--max-exposure ID=FRACTION`, `--min-exposure ID=FRACTION` (repeatable),
  `--global-max-exposure FRACTION`, `--randomness`, `--seed`: see
  [Exposure, randomness, and output formats](#exposure-randomness-and-output-formats).
- `--salaries`, `--projections`, `--match-by`, `--drop-unprojected`: see
  [Site salary files instead](#site-salary-files-instead).
- `--allow-partial`: if a later lineup cannot be solved, write the lineups
  solved so far and exit with code 2 instead of writing nothing. From
  Python, the raised `OptimizationError` carries them as
  `partial_lineups`.
- `--max-total-ownership`, `--ownership-penalty`: see [Ownership](#ownership).
- `--moments`, `--variance-floor`, `--covariance-cap`,
  `--correlation-ceiling`, `--diagnostics THRESHOLD`, `--simulations`: see
  [Moment-aware constraints](#moment-aware-constraints-optional).

### Ownership

With an `ownership` column (or an `ownership` column in the projections
file used with `--salaries`):

- `--max-total-ownership PERCENT` caps the sum of the nine players'
  ownership in each lineup (e.g. `120`).
- `--ownership-penalty POINTS` maximizes `projection - POINTS * ownership`
  instead of projection alone, so `0.1` treats 10% ownership as costing one
  point.

Both need ownership for every player in the pool. They are heuristics for
being different from the field, not a model of expected payout. Python:
`Config(max_total_ownership=120, ownership_penalty=0.1)`.

### Exposure, randomness, and output formats

**Exposure** is the share of lineups a player appears in. Fractions are
of `--lineups`: with 20 lineups, `0.3` (or `30%`) allows at most 6
(rounded down) for a maximum and requires at least 6 (rounded up) for a
minimum. A player's own `--max-exposure` replaces `--global-max-exposure`.
Limits are applied greedily as lineups are built: a player is left out
once they reach their maximum, and forced into every remaining lineup when
that is the only way to reach their minimum. Settings that cannot work
(a minimum above the maximum, a locked player with a maximum below 1) are
rejected up front; combinations that only fail partway through raise an
error naming the lineup, and nothing is written. Python:
`Config(max_exposure={"id": 0.3}, min_exposure={...}, global_max_exposure=0.5)`.

**Randomness** multiplies every projection by `1 + N(0, randomness)`
before each lineup is solved, so the portfolio spreads beyond the very top
projections without loosening `--max-overlap`. `0.05`–`0.15` is a typical
range. Use `--seed` for reproducible output. The written projections are
the originals, and these lineups are optimal only for the perturbed
projections. Python: `Config(randomness=0.1, seed=7)`.

**Output formats** (`--format`, or `write_lineups(path, lineups, output_format)`):

| Format | Columns |
| --- | --- |
| `draftkings` | `QB,RB,RB,WR,WR,WR,TE,FLEX,DST`: player IDs only (bulk upload) |
| `fanduel` | `QB,RB,RB,WR,WR,WR,TE,FLEX,DEF`: player IDs only (bulk upload) |
| `readable` | lineup number, `Name (TEAM)` per slot, salary, projection |
| `ids` | player IDs per slot, salary, projection (the 0.1.0 layout; Python default) |

The upload formats follow the sites' classic NFL templates; check them
against the current template on the site before a large upload.

### Strategic and stacking options

These are all opt-in; omitting them reproduces the original behavior.

- `--strategic-min-teams`, `--strategic-max-teams`: bound the number of
  distinct teams used, independent of each site's own minimum-teams rule
  and per-team player cap. Validated against the number of teams in the
  pool. A maximum/exact count requires a genuinely two-way-linked team
  indicator; a simple minimum-only indicator (as used for the site's own
  minimum-teams rule) cannot correctly enforce a maximum.
- `--strategic-team-scope`: `all` (default) counts every roster member
  toward the team bound above, or `offense` to exclude DST, so a team
  represented only by its DST does not count as a "used" team.
- `--secondary-stack {0,1,2}`: requires at least that many same-team
  RB/WR/TE players (configurable via `--secondary-stack-positions`) from
  a team in a **different game than the selected QB's game**. This is an
  NFL adaptation of the paper's full/partial line-stacking idea; NFL
  players do not participate in fixed lines, so this stacks a second
  correlated game instead. Requires enough eligible players on some
  non-QB-game team or the request is infeasible.
- `--flex-positions`: restrict the single FLEX slot to a subset of
  `RB WR TE` (default: all three). Implemented by fixing the restricted
  position's roster count to its base count (no "+1" flex allowance),
  not by adding slot-assignment variables.

### Named strategy presets

`--strategy NAME` applies a named combination of `stack`, `bring_back`,
`secondary_stack`, and `avoid_dst_opponents`. It cannot be combined with
`--stack`, `--bring-back`, `--allow-dst-opponents`, or `--secondary-stack`
directly (the CLI rejects that combination). These are NFL-specific names;
they intentionally do not reuse the Julia hockey "Type 1-5" naming, since
NFL has no line or power-play structure to stack.

| Name | stack | bring_back | secondary_stack | avoid_dst_opponents |
| --- | ---: | --- | ---: | --- |
| `baseline` | 0 | No | 0 | No |
| `dst-avoidance` | 0 | No | 0 | Yes |
| `qb-plus-one` | 1 | No | 0 | Yes |
| `qb-plus-two` | 2 | No | 0 | Yes |
| `qb-stack-bring-back` | 2 | Yes | 0 | Yes |
| `secondary-stack` | 2 | Yes | 2 | Yes |

```powershell
# Named strategy preset.
multi-entry-optimizer examples\players.csv lineups.csv --lineups 20 --strategy secondary-stack

# Manual strategic team-concentration and secondary-stack controls.
multi-entry-optimizer examples\players.csv lineups.csv --lineups 20 --strategic-max-teams 3 --secondary-stack 2 --flex-positions WR TE
```

See [output formats](#exposure-randomness-and-output-formats) for the
CSV layouts. Within a position, slots follow input order, except that the
latest kickoff goes to FLEX when `game_time` is known for every candidate.
Optimization uses the original floating-point projections.

The command exits nonzero with an explanation if the complete requested
portfolio cannot be solved, and an existing output is preserved, unless
`--allow-partial` is given. No incumbent from a time-limited solve is
reported as optimal.

## Python API

```python
from pathlib import Path
from multi_entry_optimizer import Config, apply_strategy, generate_lineups, load_players, write_lineups

players = load_players(Path("examples") / "players.csv")
config = apply_strategy(Config(num_lineups=20, max_overlap=7), "secondary-stack")
lineups = generate_lineups(players, config)
write_lineups(Path("lineups.csv"), lineups, "draftkings")
```

### Moment-aware constraints (optional)

On the command line, put the variances and covariances in a JSON file and
pass it with `--moments`:

```json
{
  "scoring_version": "dk-classic-2026",
  "as_of": "2026-09-10",
  "missing_covariance_policy": "assume_independent",
  "variance": {"A_QB": 64.0, "A_WR1": 49.0},
  "covariance": [["A_QB", "A_WR1", 20.5]]
}
```

```powershell
multi-entry-optimizer players.csv lineups.csv --lineups 20 --moments moments.json --variance-floor 900 --diagnostics 160
```

`variance` needs every player in the pool; unlisted covariance pairs are
treated as zero. `--diagnostics THRESHOLD` prints, after writing the
lineups, the Monte Carlo probability that at least one lineup reaches the
threshold, the U2 surrogate, and each lineup's own probability, all under
the supplied moments (`--simulations` sets the number of draws and
`--seed` the random seed). `load_moments`/`save_moments` read and write
the same file from Python.

```python
from multi_entry_optimizer import Config, Moments, generate_lineups, lineup_variance, realized_correlation

# Build a (symmetric, PSD) covariance matrix however you like; a factor
# model is one option. Only nonzero off-diagonal pairs need keys, and keys
# must be a sorted (lesser, greater) player-ID tuple.
ids = tuple(p.id for p in players)
covariance = {("playerA", "playerB"): 0.4}  # positive: same-team correlation
moments = Moments(
    scoring_version="v1", as_of="2024-09-08T17:00:00Z", player_ids=ids,
    variance=tuple(0.0 for _ in ids),  # replace with real per-player variances
    covariance=covariance, missing_covariance_policy="assume_independent",
)
config = Config(num_lineups=5, max_overlap=6, moments=moments,
                variance_floor=20.0, covariance_cap=5.0)
lineups = generate_lineups(players, config)
lineup_variance(lineups[0], moments)                    # realized modeled variance
realized_correlation(lineups[0], lineups[1], moments)    # realized modeled correlation
```

`variance_floor` adds a lineup variance floor (linearized via continuous
`z[j,k]` product variables for nonzero covariance pairs); `covariance_cap`
bounds each new lineup's covariance against every previously generated
lineup; `correlation_ceiling` (requires `variance_floor`) converts a
correlation ceiling into a conservative covariance bound (documented as
conservative, not an exact correlation constraint). **Disabled by
default**: with `moments=None`, behavior is unchanged. See the
docstrings of `Moments`, `Config`, and `build_model` for the full
constraint definitions.

### Probability diagnostics (optional)

`multi_entry_optimizer.probability` builds on the `Lineup`/`Moments`
artifacts above. It never infers its success threshold `t` from a
held-out contest's actual winning score — pass `t` explicitly, sourced
from your own data.

```python
import multi_entry_optimizer.probability as mp

# Diagnostics for a fixed set of lineups (requires the same Moments used
# to generate them, or any compatible one):
diagnostics = mp.compute_success_diagnostics(lineups, moments, threshold=150.0,
                                              simulation_count=20_000, seed=0)
diagnostics.u2                     # second-order surrogate; CAN be negative, never clipped
diagnostics.simulated_u            # seeded Monte Carlo estimate of the true union probability
diagnostics.approximation_error    # u2 - simulated_u

# Optional candidate-pool portfolio selection: generate more candidates
# than you need, then pick k by incremental scenario coverage.
candidates = mp.generate_candidate_pool(players, config, pool_size=50)
selection = mp.select_portfolio_by_coverage(candidates, moments, threshold=150.0,
                                             k=5, scenario_count=20_000, seed=0)

# Compare against the plain sequential top-k on a genuinely HELD-OUT
# scenario set (a different seed than was used for selection).
comparison = mp.compare_to_sequential_baseline(
    players, config, moments, threshold=150.0, k=5, pool_size=50,
    selection_seed=0, evaluation_seed=1,
)
comparison.sequential_success_rate
comparison.coverage_success_rate
```

`greedy_scenario_coverage`'s `1 - 1/e` approximation guarantee applies to
the specific finite candidate/scenario set used, not the true unknown NFL
score distribution or the full feasible lineup universe. See the
`multi_entry_optimizer.probability` module docstrings for the full
function reference and every stated limitation.

### Historical evaluation (optional tooling)

`multi_entry_optimizer.evaluation` replays generated lineups against a
historical contest's actual field and payouts. It is fully independent of
`multi_entry_optimizer`'s lineup generation: convert a `Lineup`'s player
IDs to a tuple yourself when calling it.

```python
import multi_entry_optimizer.evaluation as me

contest = me.Contest(
    contest_id="...", slate_id="...", site="draftkings", scoring_version="v1",
    lock_time="2024-09-08T17:00:00Z", games=(("BUF", "NYJ"),), entry_fee=5.0,
    payouts=(me.PayoutTier(1, 1, 500.0), me.PayoutTier(2, 5, 50.0)),
    field_capacity=200, max_entries_per_user=150,
)
generated_entries = [tuple(p.id for p in lineup.players) for lineup in lineups]
results = me.run_contest_replay(
    contest=contest, generated_entries=generated_entries,
    realized_points=realized_points,  # {player_id: actual fantasy points}, strict ID matching
    realized_scoring_version="v1", field_scores=historical_field_scores,
    mode="fixed_capacity", trials=200, seed=42,  # seeded, so reproducible
)
summary = me.summarize_replay_trials(results, top_k=(1, 10), success_thresholds=(150.0,))
```

Every realized-score and projection lookup is strict: a missing player ID
raises `ValueError` rather than silently scoring zero. `mode="additive"`
instead adds generated entries to the recorded field as-is, ignoring the
contest's capacity limit. See the
`multi_entry_optimizer.evaluation` module docstrings for the full
function reference, chronological train/validation/test
splitting, overlap-policy selection, projection blending, and pairwise
correlation estimation.

**This module is tooling only.** No real historical NFL contest or
projection data has been run against it in this project; no strategy or
parameter tuned with it should be assumed to perform well in a real
contest without your own validation against real data.

## Formulation and scope

For each player, binary `x[i]` indicates selection. Minimize
`-sum(projection[i] * x[i])` with:

- Exactly 9 total players, exactly 1 QB and 1 DST.
- 2-3 RB, 3-4 WR, and 1-2 TE. Together with roster size these allow
  exactly one additional RB/WR/TE in FLEX. If `flex_positions` excludes a
  position, its upper bound is fixed to its base count (2, 3, or 1), so it
  cannot absorb the FLEX slot.
- Salary bounds, minimum represented teams/games, and site team caps.
- If QB `q` is selected, at least `stack` teammates in WR/TE.
- If bring-back is enabled, at least one opposing RB/WR/TE for selected `q`.
- For DST `d`, `8*x[d] + sum(opposing offensive x) <= 8` when enabled.
- If `strategic_min_teams`/`strategic_max_teams` is set, a two-way-linked
  indicator `y[t]` per team `t` (scoped by `strategic_team_scope`) enforces
  `sum(y) >= strategic_min_teams` and/or `sum(y) <= strategic_max_teams`.
- If `secondary_stack` is set, a per-team indicator `z[t]` satisfies
  `secondary_stack*z[t] <= sum(eligible members of t)`, with
  `sum(z) >= 1` and `z[t] + x[q] <= 1` for every QB `q` and every team `t`
  in `q`'s own game.
- For every previous selected set `L`, `sum(x[i] for i in L) <= max_overlap`.
- Locked/excluded players have fixed binary bounds.

A relative MIP gap of zero is requested; "optimal" means the solver's
optimal status within its numerical tolerances, not exact rational
arithmetic.

This is **sequential greedy optimization**: each lineup is optimal
subject to prior cuts, but the entire portfolio is not jointly optimized
for tournament payout. QB stacks, the secondary stack, and strategic team
concentration are correlation/diversification heuristics, not a full
covariance model, unless `Moments` is explicitly supplied (see above).
Maximizing projections does not by itself maximize tournament win
probability or expected payout. Opponents' lineups, contest simulation, and payout
structures beyond `multi_entry_optimizer.evaluation` are not modeled.
Exposure limits are enforced greedily, lineup by lineup, rather than
optimized across the whole portfolio at once.

## Solver choice and performance

Use **SciPy's `scipy.optimize.milp`**, backed by the open-source **HiGHS**
mixed-integer solver. This retains floating-point projections, uses sparse
constraint matrices, and avoids a separate modeling-language dependency.
NumPy and SciPy are the only runtime dependencies. HiGHS is MIT-licensed;
SciPy uses a BSD license.

Measured on Windows 11, Python 3.12.13, NumPy 2.4.4, SciPy 1.18.0, and
highspy 1.15.1: SciPy's bundled HiGHS was faster than native `highspy`
bindings on the benchmarked workloads (roughly 12% faster in the final
timed run of a 20-lineup/192-player synthetic benchmark; see
[CHANGELOG.md](https://github.com/sansbacon/multi-entry-optimizer/blob/main/CHANGELOG.md) for full numbers from this and the later
expanded-model benchmark). This is the fastest **measured candidate for
this project's workloads**, not proof of the fastest library for every
slate; CBC, GLPK, SCIP, and OR-Tools CP-SAT were not benchmarked.
Benchmark on representative real slates before changing backends.

## Development

```powershell
python -m pip install -e ".[dev]"
python -m pytest tests\ -q
ruff check src tests
mypy
```

See [CONTRIBUTING.md](https://github.com/sansbacon/multi-entry-optimizer/blob/main/CONTRIBUTING.md) for the full development workflow
and [CHANGELOG.md](https://github.com/sansbacon/multi-entry-optimizer/blob/main/CHANGELOG.md) for release history.

## License

MIT (see [LICENSE](https://github.com/sansbacon/multi-entry-optimizer/blob/main/LICENSE)) for this project's own Python source. Portions
began as a conversion of the paper authors' Mozilla Public License 2.0
Julia reference code — see [NOTICE.md](https://github.com/sansbacon/multi-entry-optimizer/blob/main/NOTICE.md).
