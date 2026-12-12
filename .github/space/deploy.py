"""Build the Space tree from a commit and upload it to the Space named by SPACE_ID.

The Space gets the commit's tree without tests, docs, scripts and .github, and
with the frontmatter the daemon needs on top of the README. HF secret scanning
flags pytest names as API keys, which is why tests stay out.

From the commit that added src/fast_body/launch.py, the app goes in as a wheel
under src/fast_body/_env and the Space's pyproject.toml asks only for uv, so the
daemon's shared apps_venv gets the launcher and none of the app's pins.
"""

import argparse
import io
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import tomllib
from pathlib import Path

LEFT_OUT = ("tests", "docs", "scripts", ".github")
FRONTMATTER = Path(__file__).with_name("README-frontmatter.md")
LAUNCHER_DEPENDENCIES = ["uv>=0.9"]


def resolve(ref: str) -> str:
    # A CI checkout has only the checked-out branch locally; others are under origin/.
    for candidate in (ref, f"origin/{ref}"):
        found = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", f"{candidate}^{{commit}}"], capture_output=True, text=True
        )
        if found.returncode == 0:
            return found.stdout.strip()
    raise SystemExit(f"No commit named {ref}")


def build(sha: str, out: Path) -> None:
    archive = subprocess.run(
        ["git", "-c", "core.autocrlf=false", "archive", sha], check=True, capture_output=True
    ).stdout
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(out, filter="data")
    for name in LEFT_OUT:
        shutil.rmtree(out / name, ignore_errors=True)
    if (out / "src/fast_body/launch.py").exists():
        bundle(sha, out)
    readme = out / "README.md"
    readme.write_bytes(FRONTMATTER.read_bytes() + readme.read_bytes())


def bundle(sha: str, out: Path) -> None:
    # The same commit always gives the same wheel, so a deploy with no app change uploads nothing.
    stamp = subprocess.run(["git", "show", "-s", "--format=%ct", sha], check=True, capture_output=True, text=True)
    env = {**os.environ, "SOURCE_DATE_EPOCH": stamp.stdout.strip()}
    with tempfile.TemporaryDirectory() as scratch:
        # setuptools writes build/ and egg-info into the tree it builds, so build a copy.
        tree = Path(scratch) / "tree"
        shutil.copytree(out, tree)
        dist = Path(scratch) / "dist"
        subprocess.run(["uv", "build", "--wheel", "--out-dir", str(dist), str(tree)], check=True, env=env)
        (wheel,) = dist.glob("*.whl")
        target = out / "src/fast_body/_env"
        target.mkdir()
        shutil.copy2(wheel, target / wheel.name)
    pyproject = out / "pyproject.toml"
    text, found = re.subn(
        r"^dependencies = \[\n.*?^\]\n",
        f"dependencies = {json.dumps(LAUNCHER_DEPENDENCIES)}\n",
        pyproject.read_bytes().decode(),
        count=1,
        flags=re.M | re.S,
    )
    if not found or tomllib.loads(text)["project"]["dependencies"] != LAUNCHER_DEPENDENCIES:
        raise SystemExit("Could not replace the dependencies in pyproject.toml")
    pyproject.write_bytes(text.encode())


def upload(sha: str, out: Path) -> None:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Add it as a secret on the space environment.")
    space = os.environ["SPACE_ID"]
    api = HfApi(token=token)
    parent = api.space_info(space).sha
    commit = api.upload_folder(
        repo_id=space,
        repo_type="space",
        folder_path=out,
        delete_patterns="*",
        parent_commit=parent,
        commit_message=f"Deploy {sha[:7]}",
        commit_description=f"Built from {os.environ.get('GITHUB_REPOSITORY', '')}@{sha} by {os.environ.get('GITHUB_SERVER_URL', '')}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}",
    )
    print(f"Space {space}: {parent[:7]} -> {commit.oid[:7]}")
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        info = api.space_info(space)
        stage = info.runtime.stage if info.runtime else None
        if info.sha == commit.oid and stage == "RUNNING":
            print(f"Space is RUNNING at {commit.oid[:7]}")
            return
        time.sleep(10)
    raise SystemExit(f"Space did not report RUNNING at {commit.oid[:7]} within 5 minutes (last stage {stage})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sha", default="HEAD")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build-only", action="store_true")
    args = parser.parse_args()
    sha = resolve(args.sha)
    args.out.mkdir(parents=True, exist_ok=False)
    build(sha, args.out)
    if not args.build_only:
        upload(sha, args.out)


main()
