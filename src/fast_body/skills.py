"""Agent skills: local directories, and keeping the shell off.

Skills come from two places.

- MCP servers that serve skills (the SEP-2640 skills extension). fast-agent
  lists them for the brain each turn, reads their files on demand through its
  `read_mcp_skill` tool and checks each file against the digest the server
  declared. Nothing is copied to disk, and a server attached later counts
  from its next turn. fast-body does nothing for these.
- `FAST_BODY_SKILLS`: extra directories separated by the platform's path
  separator, for skills written on the robot or a dev machine. fast-agent
  lists them under `{{agentSkills}}` and reads them with `read_skill`.

Until December 2026 fast-body copied every served skill into
`<MEMORY_DIR>/skills/<server>/`, because fast-agent could only read skills
from disk. Those copies are no longer read, so each skill is listed once.

Skills configured on an agent make fast-agent switch on its shell runtime, so
the model could run commands on the robot. `keep_shell_off` stops that; it is
applied in agent.py before the brain starts.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from fast_body.config import MEMORY_DIR

logger = logging.getLogger(__name__)

# Where served skills were copied before fast-agent read them from the server.
OLD_COPIES_DIR = MEMORY_DIR / "skills"


def _env_dirs() -> list[Path]:
    raw = os.getenv("FAST_BODY_SKILLS", "").strip()
    if not raw:
        return []
    return [Path(p.strip()).expanduser() for p in raw.split(os.pathsep) if p.strip()]


def skill_directories() -> list[Path]:
    """The `FAST_BODY_SKILLS` directories that exist, in order.

    Only existing directories: fast-agent warns about a configured directory
    it cannot find.
    """
    seen: set[Path] = set()
    found: list[Path] = []
    for directory in _env_dirs():
        try:
            resolved = directory.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_dir():
            continue
        seen.add(resolved)
        found.append(resolved)
    return found


def load_manifests() -> list[Any]:
    """Every skill in `skill_directories()`, as fast-agent manifests."""
    directories = skill_directories()
    if not directories:
        return []
    from fast_agent.skills.registry import SkillRegistry

    registry = SkillRegistry(directories=directories)
    manifests = registry.load_manifests()
    for warning in registry.warnings:
        logger.warning("skills: %s", warning)
    return manifests


def keep_shell_off(app: Any) -> None:
    """Stop skills from switching on fast-agent's shell runtime.

    With skills configured, fast-agent activates a shell tool for the agent
    "because agent skills are configured", unless the context says `no_shell`.
    Only fast-agent's own CLI sets that flag, and the context does not exist
    until `run()` initializes the app, so wrap that step. Without the shell the
    brain reads skill files through `read_skill`, which is what a robot wants.
    """
    original = app.initialize

    async def initialize_without_shell() -> None:
        await original()
        app.context.no_shell = True

    app.initialize = initialize_without_shell


def old_copies_note() -> str | None:
    """A log line when copies from the old sync are still on disk, else None."""
    try:
        if any(OLD_COPIES_DIR.iterdir()):
            return f"copies of served skills in {OLD_COPIES_DIR} are no longer read and can be deleted"
    except OSError:
        pass
    return None
