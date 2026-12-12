"""The module the Reachy Mini daemon starts: runs fast-body in its own environment.

The daemon installs every app into one shared environment (`apps_venv`) and
starts it with `python -m <entry point module>`. Other apps pin OpenAI versions
fast-agent can't share, so a Space build ships fast-body's own wheel in
`_env/` and a package that needs nothing else. This module installs that wheel
into `<memory dir>/venv`, next to the Reachy SDK version the daemon put in
`apps_venv`, then replaces itself with that environment's Python. The PID
stays the same, so the daemon still stops the app with SIGINT.

Without a bundled wheel (a checkout, `pip install -e`) it runs the app in place.
Only the standard library is imported here: in `apps_venv` nothing else of
fast-body's is installed.
"""

from __future__ import annotations

import hashlib
import os
import runpy
import shutil
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

APP_MODULE = "fast_body.app"
WHEEL_DIR = Path(__file__).with_name("_env")
MARKER = "fast-body-env.txt"

# The variables the daemon drops before starting an app (manager.py in
# reachy_mini). apps_venv's gstreamer_bundle.pth sets them again when the
# launcher starts, pointing into apps_venv, and the private environment's own
# .pth needs them unset.
SCRUBBED = (
    "GST_PLUGIN_PATH_1_0",
    "GST_PLUGIN_SYSTEM_PATH_1_0",
    "GST_REGISTRY_1_0",
    "GST_PLUGIN_SCANNER_1_0",
    "GI_TYPELIB_PATH",
    "PYGI_DLL_DIRS",
    "XDG_DATA_DIRS",
    "XDG_CONFIG_DIRS",
    "PYTHONPATH",
    "GST_PYTHONPATH_1_0",
)


def say(message: str) -> None:
    print(f"fast-body launcher: {message}", file=sys.stderr, flush=True)


def bundled_wheel() -> Path | None:
    wheels = sorted(WHEEL_DIR.glob("*.whl"))
    return wheels[0] if wheels else None


def venv_dir() -> Path:
    configured = os.getenv("FAST_BODY_MEMORY_DIR", "").strip()
    home = Path(configured).expanduser() if configured else Path.home() / ".fast-body"
    return home / "venv"


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def reachy_pin() -> str | None:
    """The Reachy SDK requirement to match: the daemon keeps apps_venv on its own version."""
    try:
        return f"reachy-mini=={version('reachy-mini')}"
    except PackageNotFoundError:
        return None


def env_key(wheel: Path, pin: str | None) -> str:
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    return f"{digest} {pin or 'reachy-mini unpinned'} python {sys.version.split()[0]}"


def find_uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    from uv import find_uv_bin  # type: ignore[import-not-found]  # the launcher's one dependency

    return str(find_uv_bin())


def prepare(wheel: Path, venv: Path, run: Any = subprocess.run) -> Path:
    """Make `venv` hold `wheel` and the matching Reachy SDK, and return its Python."""
    python = venv_python(venv)
    marker = venv / MARKER
    pin = reachy_pin()
    key = env_key(wheel, pin)
    if python.exists() and marker.exists() and marker.read_text(encoding="utf-8") == key:
        return python
    uv = find_uv()
    if not python.exists():
        say(f"creating {venv}")
        run([uv, "venv", "--python", sys.executable, str(venv)], check=True)
    say(f"installing {wheel.name} into {venv}. The first start after an update can take a few minutes.")
    install = [uv, "pip", "install", "--python", str(python), "--reinstall-package", "fast-body", str(wheel)]
    if pin:
        install.append(pin)
    run(install, check=True)
    marker.write_text(key, encoding="utf-8")
    return python


def main() -> None:
    wheel = bundled_wheel()
    if wheel is None or os.name == "nt":
        # No wheel: a checkout or an editable install, already set up to run here.
        # Windows: execv starts a new process there, and the daemon would lose it.
        runpy.run_module(APP_MODULE, run_name="__main__", alter_sys=True)
        return
    try:
        python = prepare(wheel, venv_dir())
    except (OSError, subprocess.CalledProcessError) as error:
        say(f"could not set up the environment: {error}")
        raise SystemExit(1) from error
    for key in SCRUBBED:
        os.environ.pop(key, None)
    # The settings page has always saved keys to a .env beside this package.
    os.environ["FAST_BODY_INSTANCE_DIR"] = str(Path(__file__).resolve().parent)
    say(f"starting {APP_MODULE} with {python}")
    os.execv(python, [str(python), "-u", "-m", APP_MODULE])


def __getattr__(name: str) -> Any:
    # The daemon's SDK-mode listing loads the entry point object to read
    # custom_app_url. Importing it here would need fast-agent in apps_venv.
    if name == "FastBodyApp":
        from fast_body.app import FastBodyApp

        return FastBodyApp
    raise AttributeError(name)


if __name__ == "__main__":
    main()
