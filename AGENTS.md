# fast-body

An embodied fast-agent for the Reachy Mini. The README covers what it does, how to run it and how it is configured.

## Checks

CI (`.github/workflows/ci.yml`) runs these on Python 3.12 and 3.13. Run them before pushing:

```
uv sync --all-extras
uv run ruff check .
uv run mypy src
uv run pytest -q
```

## This repo is public

Every push is public at once. Keep robot addresses, hostnames, private repo, Space and bucket names, and personal details out of code, comments, tests and commit messages. Work that should not be public stays on a local branch.

## Space deploys

`.github/workflows/space-deploy.yml` uploads `main` to the Space named by the `SPACE_ID` repository variable after `ci` passes, and any ref on demand. The `space` environment holds the `HF_TOKEN` secret and only allows runs from `main`. Without `SPACE_ID`, as in a fork, it does nothing.

`.github/space/deploy.py` builds the Space tree: the commit without tests, docs, scripts and `.github`, with `README-frontmatter.md` on top of the README. It bundles the app as a wheel under `src/fast_body/_env/` and sets the Space's dependencies to `uv` only, so the robot's shared `apps_venv` gets the launcher and `src/fast_body/launch.py` installs the app into `~/.fast-body/venv`. The Space's own history records each deploy, with the source commit in the commit description. A rollback is a manual run with an older ref. Updating the app on a robot stays manual.

## fast-agent updates

fast-body installs fast-agent from a commit on `olaservo/fast-agent`: an upstream release plus a commit that allows Hugging Face Hub 1.x, which `reachy-mini` needs. `.github/workflows/prepare-fast-agent.yml` runs daily. Compatibility branches keep the fork's main branch workflows so UPDATE_TOKEN needs no workflow write access. It selects the newest stable numeric fast-agent-mcp version on PyPI with a non-yanked file and a matching upstream v-tag. When upstream has a newer matching release, `.github/fast-agent-update/prepare.py` builds that candidate, the job tests it, saves the bundle and patch as a run artifact, and comments on the issue named by the `REVIEW_ISSUE` repository variable. The `propose` job then runs `propose.sh`: it pushes the candidate's fast-agent commit to the fork as `compat/fast-body-hub1-<tag>` and opens a pull request here with the new pin, using the `UPDATE_TOKEN` secret of the `update` environment. Merging that pull request deploys the Space. `.github/workflows/merge-fast-agent-update.yml` runs hourly and merges it once it has been open for a day with ci passing, so closing it within the day stops the update. `due.sh` picks the pull request, and only the newest open update is considered. When it merges, older open update pull requests are closed as superseded and the branches are deleted. The pull request body carries available published GitHub notes since the pinned version and links to PyPI and source when the candidate has no notes. Updating a robot stays manual.
