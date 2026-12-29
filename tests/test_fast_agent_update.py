"""Offline checks for the scheduled fast-agent release selector."""

import runpy
from pathlib import Path

import pytest


@pytest.fixture
def select_release(tmp_path, monkeypatch):
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))
    script = Path(__file__).resolve().parents[1] / ".github/fast-agent-update/prepare.py"
    return runpy.run_path(str(script))["select_release"]


def test_latest_tagged_stable_release(select_release):
    live = {"yanked": False}
    yanked = {"yanked": True}
    releases = {
        "0.11.9": [live],
        "0.11.10": [yanked, live],
        "0.11.11": [live],
        "0.11.12": [yanked],
        "0.11.13": [],
        "0.12.0rc1": [live],
        "0.12.0.dev1": [live],
    }
    refs = {f"refs/tags/v{v}": "other" for v in releases if v != "0.11.11"}
    refs["refs/tags/v0.11.110"] = "unpublished"
    refs["refs/tags/v0.11.10^{}"] = "peeled"
    assert select_release(releases, refs) == ("v0.11.10", "peeled")


def test_lightweight_tag_and_missing_tag(select_release):
    releases = {"1.0.0": [{"yanked": False}]}
    assert select_release(releases, {"refs/tags/v1.0.0": "sha"}) == ("v1.0.0", "sha")
    with pytest.raises(ValueError, match="matching upstream tag"):
        select_release(releases, {})
