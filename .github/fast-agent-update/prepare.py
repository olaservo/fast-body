"""Prepare an unpublished fast-agent pin on a disposable GitHub runner.

The candidate is upstream's latest release plus the Hub range Reachy needs.
"""

import json
import os
import re
import subprocess
import tomllib
import urllib.request
from pathlib import Path

UPSTREAM = "https://github.com/evalstate/fast-agent"
UPSTREAM_API = "https://api.github.com/repos/evalstate/fast-agent"
FORK = "https://github.com/olaservo/fast-agent"
BODY = Path.cwd()
TEMP = Path(os.environ["RUNNER_TEMP"])
AGENT = TEMP / "fast-agent-source"
REVIEW = TEMP / "review"


def run(*args, cwd=BODY, **kwargs):
    return subprocess.run(args, cwd=cwd, check=True, **kwargs)


def git(*args, cwd=AGENT):
    return run("git", *args, cwd=cwd, stdout=subprocess.PIPE, text=True).stdout.strip()


def record(variable, line):
    with Path(os.environ[variable]).open("a", encoding="utf-8") as stream:
        print(line, file=stream)


def github(path):
    request = urllib.request.Request(UPSTREAM_API + path, headers={"Accept": "application/vnd.github+json"})
    if token := os.environ.get("GH_TOKEN"):
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def select_release(releases, refs):
    """Match the numeric stable versions supported by propose.sh and due.sh."""
    versions = sorted(
        (
            version
            for version, files in releases.items()
            if re.fullmatch(r"[0-9]+(?:\.[0-9]+)+", version) and any(not file["yanked"] for file in files)
        ),
        key=lambda version: tuple(map(int, version.split("."))),
        reverse=True,
    )
    for version in versions:
        tag = f"v{version}"
        ref = f"refs/tags/{tag}"
        if ref in refs:
            # Annotated tags list the underlying commit under the peeled name.
            return tag, refs.get(ref + "^{}", refs[ref])
        print(f"::warning::Skipping fast-agent-mcp {version} because upstream has no {tag} tag.")
    raise ValueError("No stable, non-yanked fast-agent-mcp release has a matching upstream tag")


def latest_release():
    with urllib.request.urlopen("https://pypi.org/pypi/fast-agent-mcp/json", timeout=30) as response:
        releases = json.load(response)["releases"]
    tags = git("ls-remote", "--tags", UPSTREAM, "refs/tags/v*")
    refs = {ref: sha for sha, ref in (line.split("\t") for line in tags.splitlines())}
    return select_release(releases, refs)


def exact_pin(dependencies, package):
    for dependency in dependencies:
        match = re.fullmatch(re.escape(package) + r"(?:\[[^]]+\])?==([0-9]+(?:\.[0-9]+)+)", dependency)
        if match:
            return match.group(1)
    raise ValueError(f"Review the changed upstream requirement for {package}")


def main():
    manifest = BODY / "pyproject.toml"
    body = manifest.read_text(encoding="utf-8")
    pin_pattern = re.escape("fast-agent-mcp @ git+" + FORK + "@") + r"([0-9a-f]{40})"
    (pin,) = re.findall(pin_pattern, body)
    AGENT.mkdir()
    git("init", "-q")
    git("fetch", "--quiet", "--depth=2", FORK, pin)
    tag, upstream = latest_release()
    current_base = git("rev-parse", pin + "^")
    # The pin may sit on an upstream commit past the release, so ask upstream.
    current = github(f"/compare/{upstream}...{current_base}")["status"] in {"identical", "ahead"}
    record("GITHUB_STEP_SUMMARY", f"Fast-body pin: {pin}. Latest tagged stable PyPI release: {tag} ({upstream}).")
    if current and os.environ["GITHUB_EVENT_NAME"] == "schedule":
        record("GITHUB_STEP_SUMMARY", f"The pin already includes {tag}.")
        record("GITHUB_OUTPUT", "test=false")
        return

    git("fetch", "--quiet", "--depth=1", UPSTREAM, upstream)
    git("checkout", "-q", "-b", "fast-body-candidate", upstream)
    # The update token can publish package code, but cannot write Actions
    # workflows. Keep the fork's existing workflows on compatibility branches.
    git("fetch", "--quiet", "--depth=1", FORK, "refs/heads/main")
    git("restore", "--source=FETCH_HEAD", "--staged", "--worktree", "--", ".github/workflows")
    agent_manifest = AGENT / "pyproject.toml"
    agent = agent_manifest.read_text(encoding="utf-8")
    project = tomllib.loads(agent)["project"]
    if project["version"] != tag[1:]:
        raise ValueError(f"Upstream {tag} declares version {project['version']}")
    hub = exact_pin(project["dependencies"], "huggingface_hub")
    if not hub.startswith("2."):
        raise ValueError(f"Review whether Reachy still needs a Hub compatibility patch for {hub}")
    openai = exact_pin(project["dependencies"], "openai")
    agent_manifest.write_text(
        agent.replace(f'"huggingface_hub=={hub}"', '"huggingface_hub>=1.33.0,<3"'), encoding="utf-8"
    )
    run("uv", "lock", cwd=AGENT)
    git("add", "--", "pyproject.toml", "uv.lock")
    date = git("show", "-s", "--format=%cI", upstream)
    run(
        "git",
        "-c",
        "user.name=fast-body update check",
        "-c",
        "user.email=fast-body-update@users.noreply.github.com",
        "commit",
        "-qm",
        "Allow Hugging Face Hub 1.x for Reachy Mini",
        cwd=AGENT,
        env={**os.environ, "GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date},
    )
    candidate = git("rev-parse", "HEAD")

    # The manifest and lock use their final GitHub URL. Git reads the candidate
    # from this runner until a human chooses to publish the exact commit.
    git_config = str(TEMP / "fast-agent-candidate.gitconfig")
    os.environ["GIT_CONFIG_GLOBAL"] = git_config
    record("GITHUB_ENV", "GIT_CONFIG_GLOBAL=" + git_config)
    git("config", "--global", f"url.{AGENT.as_uri()}.insteadOf", FORK)
    body = body.replace(pin, candidate)
    body, count = re.subn(r'"openai==[^"]+"', f'"openai=={openai}"', body)
    if count != 1:
        raise ValueError("Review the changed fast-body OpenAI requirement")
    body = re.sub(r"(# Upstream fast-agent )[\d.]+", lambda m: m[1] + project["version"], body)
    body = re.sub(r"(# fast-agent pins Hub )[\d.]+", lambda m: m[1] + hub, body)
    manifest.write_text(body, encoding="utf-8")
    run("uv", "lock", "--python", "3.12")

    REVIEW.mkdir()
    git("bundle", "create", str(REVIEW / "fast-agent.bundle"), "refs/heads/fast-body-candidate", "^" + upstream)
    with (REVIEW / "fast-body.patch").open("wb") as patch:
        run("git", "diff", "--binary", "--", "pyproject.toml", "uv.lock", stdout=patch)
    git("bundle", "verify", str(REVIEW / "fast-agent.bundle"))
    revision = git("rev-parse", "HEAD", cwd=BODY)
    note = f"Fast-body base: {revision}\nUpstream base: {tag} {upstream}\nHub compatibility commit: {candidate}\n"
    (REVIEW / "revisions.txt").write_text(note, encoding="utf-8")
    if current:
        record("GITHUB_STEP_SUMMARY", f"Manual rehearsal against {tag}, which the pin already includes.")
    record("GITHUB_STEP_SUMMARY", f"Candidate fast-agent {project['version']}: {candidate}. OpenAI {openai}.")
    if not current:
        record("GITHUB_OUTPUT", f"review_sha={upstream}")
        record("GITHUB_OUTPUT", f"review_tag={tag}")
    record("GITHUB_OUTPUT", "test=true")


if __name__ == "__main__":
    main()
