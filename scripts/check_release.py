"""Check that the package version, __version__, CHANGELOG, and (optionally)
a release tag all agree.

Usage:
    python scripts/check_release.py            # development check
    python scripts/check_release.py --tag v0.2.0

The development check (run in CI on every push) requires pyproject.toml and
multi_entry_optimizer.__version__ to match and CHANGELOG.md to have a
section for that version, dated or "Unreleased". With --tag (run by the
publish workflow), the tag must equal "v" + version and the CHANGELOG
section must carry a real YYYY-MM-DD date.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(tag: str | None) -> list[str]:
    problems: list[str] = []
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    init = (ROOT / "src" / "multi_entry_optimizer" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__ = "([^"]+)"', init, re.MULTILINE)
    if match is None or match.group(1) != version:
        found = match.group(1) if match else "missing"
        problems.append(f"__version__ ({found}) does not match pyproject.toml ({version})")
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(rf"^## \[{re.escape(version)}\] - (.+)$", changelog, re.MULTILINE)
    if heading is None:
        problems.append(f"CHANGELOG.md has no '## [{version}] - ...' section")
    elif tag is not None and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", heading.group(1).strip()):
        problems.append(f"CHANGELOG.md section for {version} is not dated (found {heading.group(1)!r})")
    if tag is not None and tag != f"v{version}":
        problems.append(f"tag {tag!r} does not match version v{version}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default=None, help="release tag being published, e.g. v0.2.0")
    args = parser.parse_args()
    problems = check(args.tag)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    if not problems:
        print("release metadata is consistent")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
