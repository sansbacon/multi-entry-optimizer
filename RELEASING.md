# Releasing

Releases are published to PyPI by `.github/workflows/publish.yml` when a
`vX.Y.Z` tag is pushed. The workflow uses PyPI Trusted Publishing, so no
API token is stored in GitHub.

## Checklist

1. **Version.** Set the same version in `pyproject.toml`
   (`[project] version`) and `src/multi_entry_optimizer/__init__.py`
   (`__version__`).
2. **Changelog.** Replace `Unreleased` in the version's `CHANGELOG.md`
   heading with today's date: `## [X.Y.Z] - YYYY-MM-DD`.
3. **Check locally.**

   ```powershell
   python scripts/check_release.py --tag vX.Y.Z
   python -m pytest -q
   ruff check src tests
   mypy
   ```

4. **Merge to `main`** through a pull request and wait for CI to pass.
5. **Tag and push** from an up-to-date `main`:

   ```powershell
   git checkout main
   git pull
   git tag -a vX.Y.Z -m "Release X.Y.Z"
   git push origin vX.Y.Z
   ```

   The publish workflow re-runs `scripts/check_release.py --tag` and
   stops before building if the tag, version, or changelog date disagree.
6. **Confirm** the workflow run in the Actions tab, then check
   <https://pypi.org/project/multi-entry-optimizer/> shows the new version.
7. **GitHub Release** (optional):

   ```powershell
   gh release create vX.Y.Z --title "vX.Y.Z" --notes "See CHANGELOG.md."
   ```

8. **Start the next cycle:** bump the version on `main` and add a
   `## [next] - Unreleased` section to `CHANGELOG.md`.

## Redoing a tag

If the publish workflow fails before uploading (for example, the check
step), fix the problem, then delete and re-push the tag:

```powershell
git tag -d vX.Y.Z
git push origin --delete vX.Y.Z
```

PyPI never accepts the same version twice, so if the upload itself
succeeded, release a new patch version instead.

## One-time setup (before the first release)

- PyPI Trusted Publisher: owner `sansbacon`, repository
  `multi-entry-optimizer`, workflow `publish.yml`, environment `pypi`.
- A `pypi` environment in the GitHub repository settings.
