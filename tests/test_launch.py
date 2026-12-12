import os
import sys
from pathlib import Path

import pytest

from fast_body import launch


class FakeUv:
    """Stands in for subprocess.run: records commands and makes the venv's Python on `uv venv`."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str], check: bool) -> None:
        self.calls.append(cmd)
        if cmd[1] == "venv":
            python = launch.venv_python(Path(cmd[-1]))
            python.parent.mkdir(parents=True)
            python.write_text("")


@pytest.fixture
def wheel(tmp_path: Path) -> Path:
    path = tmp_path / "fast_body-0.2.0-py3-none-any.whl"
    path.write_bytes(b"one")
    return path


@pytest.fixture(autouse=True)
def fixed_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(launch, "find_uv", lambda: "uv")
    monkeypatch.setattr(launch, "reachy_pin", lambda: "reachy-mini==1.16.0")


def test_first_start_creates_the_venv_and_installs_the_wheel_with_the_reachy_pin(tmp_path: Path, wheel: Path) -> None:
    uv = FakeUv()
    python = launch.prepare(wheel, tmp_path / "venv", run=uv)

    assert python == launch.venv_python(tmp_path / "venv")
    assert uv.calls[0][:4] == ["uv", "venv", "--python", sys.executable]
    install = uv.calls[1]
    assert install[:3] == ["uv", "pip", "install"]
    assert install[-2:] == [str(wheel), "reachy-mini==1.16.0"]
    assert "--reinstall-package" in install


def test_a_second_start_installs_nothing(tmp_path: Path, wheel: Path) -> None:
    launch.prepare(wheel, tmp_path / "venv", run=FakeUv())
    uv = FakeUv()
    launch.prepare(wheel, tmp_path / "venv", run=uv)
    assert uv.calls == []


def test_a_new_wheel_reinstalls_into_the_existing_venv(tmp_path: Path, wheel: Path) -> None:
    launch.prepare(wheel, tmp_path / "venv", run=FakeUv())
    wheel.write_bytes(b"two")
    uv = FakeUv()
    launch.prepare(wheel, tmp_path / "venv", run=uv)
    assert [cmd[1] for cmd in uv.calls] == ["pip"]


def test_a_new_reachy_sdk_reinstalls(tmp_path: Path, wheel: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    launch.prepare(wheel, tmp_path / "venv", run=FakeUv())
    monkeypatch.setattr(launch, "reachy_pin", lambda: "reachy-mini==1.17.0")
    uv = FakeUv()
    launch.prepare(wheel, tmp_path / "venv", run=uv)
    assert uv.calls[0][-1] == "reachy-mini==1.17.0"


def test_a_failed_install_is_retried_on_the_next_start(tmp_path: Path, wheel: Path) -> None:
    def failing(cmd: list[str], check: bool) -> None:
        FakeUv()(cmd, check)
        if cmd[1] == "pip":
            raise OSError("no space left")

    with pytest.raises(OSError):
        launch.prepare(wheel, tmp_path / "venv", run=failing)
    uv = FakeUv()
    launch.prepare(wheel, tmp_path / "venv", run=uv)
    assert [cmd[1] for cmd in uv.calls] == ["pip"]


def test_without_a_bundled_wheel_the_app_runs_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[str] = []
    monkeypatch.setattr(launch, "bundled_wheel", lambda: None)
    monkeypatch.setattr(launch.runpy, "run_module", lambda name, **kw: ran.append(name))
    launch.main()
    assert ran == ["fast_body.app"]


@pytest.mark.skipif(os.name == "nt", reason="the launcher runs the app in place on Windows")
def test_the_app_starts_in_the_venv_without_apps_venv_gstreamer_paths(
    tmp_path: Path, wheel: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launch, "bundled_wheel", lambda: wheel)
    monkeypatch.setattr(launch, "prepare", lambda w, v: tmp_path / "python")
    monkeypatch.setenv("GST_PLUGIN_PATH_1_0", "/venvs/apps_venv/gst")
    monkeypatch.setenv("PYTHONPATH", "/venvs/apps_venv/site")
    execs: list[tuple[str, list[str], dict[str, str]]] = []
    monkeypatch.setattr(launch.os, "execv", lambda path, args: execs.append((path, args, dict(os.environ))))
    launch.main()
    path, args, env = execs[0]
    assert args == [str(tmp_path / "python"), "-u", "-m", "fast_body.app"]
    assert "GST_PLUGIN_PATH_1_0" not in env and "PYTHONPATH" not in env
    assert env["FAST_BODY_INSTANCE_DIR"] == str(Path(launch.__file__).resolve().parent)


def test_the_entry_point_object_is_the_app_class() -> None:
    from fast_body.app import FastBodyApp

    assert launch.FastBodyApp is FastBodyApp
