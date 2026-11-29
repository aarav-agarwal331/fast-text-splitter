# Releasing

One-time setup (5 minutes):

1. Make an account on https://pypi.org and turn on 2FA.
2. Go to https://pypi.org/manage/account/publishing/ and add a "pending publisher":
   - PyPI project name: `fast-text-splitter`
   - Owner: your GitHub username, Repository: `fast-text-splitter`
   - Workflow: `release.yml`, Environment: `pypi`
3. On GitHub: repo Settings > Environments > New environment > `pypi`.

Every release after that:

1. Bump `version` in `pyproject.toml` and `src/fast_text_splitter/__init__.py`, add a line to CHANGELOG.md.
2. Commit, then on GitHub: Releases > Draft a new release > tag `v0.1.0` > Publish.
3. The `release` workflow builds ~40 wheels, tests each one, and uploads them to PyPI.
