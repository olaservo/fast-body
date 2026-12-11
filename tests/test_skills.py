"""Skills: where local ones are looked for, the instruction, and what they must not switch on.

Skills served by MCP servers are fast-agent's (see skills.py), so they are not tested here.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from fast_body import skills
from fast_body.prompts import SKILLS_PLACEHOLDER, compose_instruction


def _skill_md(name: str, description: str, body: str) -> str:
    return f"---\nname: {name}\ndescription: {description}\n---\n{body}\n"


def _write_skill(directory: Path, name: str, description: str, body: str = "Do it.") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(_skill_md(name, description, body), encoding="utf-8")


# ── where skills are looked for ───────────────────────────────────────────
@pytest.fixture
def dirs(tmp_path, monkeypatch):
    """The old copies location under tmp, and no FAST_BODY_SKILLS."""
    old = tmp_path / "home" / "skills"
    monkeypatch.setattr(skills, "OLD_COPIES_DIR", old)
    monkeypatch.delenv("FAST_BODY_SKILLS", raising=False)
    return SimpleNamespace(old=old, root=tmp_path)


def test_no_directories_when_none_exist(dirs):
    """So agent.py passes None and fast-agent doesn't scan the working directory."""
    assert skills.skill_directories() == []


def test_only_the_env_directories_that_exist(dirs, monkeypatch):
    extra = dirs.root / "extra"
    extra.mkdir()
    missing = dirs.root / "missing"
    monkeypatch.setenv("FAST_BODY_SKILLS", os.pathsep.join([str(extra), str(missing)]))
    assert skills.skill_directories() == [extra.resolve()]


def test_old_copies_of_served_skills_are_not_listed(dirs):
    """Listing them as well would show each served skill twice."""
    _write_skill(dirs.old / "guide-server" / "greet", "greet", "Say hello")
    assert skills.skill_directories() == []
    assert skills.load_manifests() == []


def test_a_directory_named_twice_is_listed_once(dirs, monkeypatch):
    extra = dirs.root / "extra"
    extra.mkdir()
    monkeypatch.setenv("FAST_BODY_SKILLS", os.pathsep.join([str(extra), str(extra)]))
    assert skills.skill_directories() == [extra.resolve()]


def test_manifests_come_from_the_directories(dirs, monkeypatch):
    _write_skill(dirs.root / "extra" / "greet", "greet", "Say hello", body="Wave first.")
    monkeypatch.setenv("FAST_BODY_SKILLS", str(dirs.root / "extra"))
    (manifest,) = skills.load_manifests()
    assert manifest.name == "greet"
    assert manifest.path == (dirs.root / "extra" / "greet" / "SKILL.md").resolve()


def test_old_copies_get_one_note_and_nothing_else(dirs):
    assert skills.old_copies_note() is None
    _write_skill(dirs.old / "guide-server" / "greet", "greet", "Say hello")
    note = skills.old_copies_note()
    assert note is not None and str(dirs.old) in note


# ── the instruction ───────────────────────────────────────────────────────
async def test_placeholder_renders_to_nothing_without_skills():
    """fast-agent substitutes the placeholder, so no `{{agentSkills}}` reaches the model."""
    from fast_agent.core.instruction_refresh import build_instruction

    text = await build_instruction(compose_instruction("Persona."), skill_manifests=[])
    assert SKILLS_PLACEHOLDER not in text
    assert "<available_skills>" not in text


async def test_placeholder_lists_the_skills_and_the_reader_tool(dirs, monkeypatch):
    from fast_agent.core.instruction_refresh import build_instruction

    _write_skill(dirs.root / "extra" / "greet", "greet", "Say hello")
    monkeypatch.setenv("FAST_BODY_SKILLS", str(dirs.root / "extra"))
    text = await build_instruction(compose_instruction("Persona."), skill_manifests=skills.load_manifests())
    assert "<name>greet</name>" in text
    assert "read_skill" in text


# ── the shell stays off ───────────────────────────────────────────────────
async def test_keep_shell_off_sets_no_shell_once_the_context_exists():
    class FakeApp:
        def __init__(self):
            self.context = None

        async def initialize(self):
            self.context = SimpleNamespace(no_shell=False)

    app = FakeApp()
    skills.keep_shell_off(app)
    await app.initialize()
    assert app.context.no_shell is True
