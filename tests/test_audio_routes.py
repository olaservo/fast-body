"""The audio device methods on `/rpc`, against a fake daemon."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from starlette.testclient import TestClient

from fast_body.web import audio_routes
from fast_body.web.hub import WebChatHub
from fast_body.web.server import WebChatServer
from tests.test_web_chat import call, result


class FakeDaemon:
    """The fork's /api/audio-devices routes, or none of them (a stock daemon)."""

    def __init__(self, devices=None, selected=None, fork=True):
        self.devices = devices if devices is not None else []
        self.selected = selected
        self.fork = fork
        self.requests: list[tuple[str, str, object]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body))
        if not self.fork:
            return httpx.Response(404, json={"detail": "Not Found"})
        path = request.url.path.removeprefix("/api/audio-devices/")
        if path == "output" and request.method == "GET":
            return httpx.Response(200, json={"devices": self.devices})
        if path == "output/selected":
            if request.method == "POST":
                names = [d["name"] for d in self.devices]
                if body["device_name"] not in names:
                    return httpx.Response(404, json={"detail": f"Device '{body['device_name']}' not found."})
                self.selected = body["device_name"]
            elif request.method == "DELETE":
                self.selected = None
            return httpx.Response(200, json={"device_name": self.selected})
        return httpx.Response(404, json={"detail": "Not Found"})


JBL = {"name": "JBL Clip 5", "aec": False}
BUILT_IN = {"name": "Reachy Mini Audio Analog Stereo", "aec": True}


@pytest.fixture
def daemon(monkeypatch):
    fake = FakeDaemon(devices=[JBL, BUILT_IN])
    monkeypatch.setattr(audio_routes, "transport", httpx.MockTransport(fake))
    return fake


@pytest.fixture
def ws():
    server = WebChatServer(WebChatHub(), host="127.0.0.1", port=8099, daemon_url="http://daemon:8000")
    with TestClient(server._build_app()).websocket_connect("/rpc") as socket:
        yield socket


def test_lists_outputs_with_the_selection(daemon, ws):
    daemon.selected = "JBL Clip 5"
    assert result(ws, "audio.outputs") == {
        "available": True,
        "devices": [JBL, BUILT_IN],
        "selected": "JBL Clip 5",
        "connected": True,
    }
    assert daemon.requests[0][1] == "/api/audio-devices/output"


def test_a_selected_device_that_is_not_listed_is_not_connected(daemon, ws):
    daemon.selected = "JBL Clip 5"
    daemon.devices = [BUILT_IN]
    got = result(ws, "audio.outputs")
    assert got["selected"] == "JBL Clip 5"
    assert got["connected"] is False


def test_a_stock_daemon_has_no_picker(daemon, ws):
    daemon.fork = False
    assert result(ws, "audio.outputs") == {"available": False}


def test_select_posts_once_and_says_to_restart(daemon, ws):
    assert result(ws, "audio.select_output", device_name="JBL Clip 5") == {
        "selected": "JBL Clip 5",
        "restart_required": True,
    }
    assert daemon.requests == [("POST", "/api/audio-devices/output/selected", {"device_name": "JBL Clip 5"})]


@pytest.mark.parametrize("handled", [True, False])
def test_remote_switch_asks_daemon_to_restart_fast_body(monkeypatch, ws, handled):
    def handle(request):
        assert request.url.params["restart_app"] == "fast_body"
        assert request.method == "POST"
        reply = {"device_name": "JBL Clip 5"}
        if handled:
            reply["app_restart_handled"] = True
        return httpx.Response(200, json=reply)

    monkeypatch.setattr(audio_routes, "transport", httpx.MockTransport(handle))
    assert result(ws, "audio.select_output", device_name="JBL Clip 5", restart_app=True) == {
        "selected": "JBL Clip 5",
        "restart_required": not handled,
    }


def test_select_an_unknown_device_is_refused_without_a_retry(daemon, ws):
    reply, _ = call(ws, "audio.select_output", device_name="Nope")
    assert reply["error"]["data"]["reason"] == "not_found"
    assert "not found" in reply["error"]["message"]
    assert len(daemon.requests) == 1


def test_select_needs_a_name(daemon, ws):
    reply, _ = call(ws, "audio.select_output")
    assert reply["error"]["code"] == -32602
    assert daemon.requests == []


def test_clear_goes_back_to_the_built_in_card(daemon, ws):
    daemon.selected = "JBL Clip 5"
    assert result(ws, "audio.clear_output") == {"selected": None, "restart_required": True}
    assert daemon.requests == [("DELETE", "/api/audio-devices/output/selected", None)]


def test_an_unreachable_daemon_is_an_error(monkeypatch, ws):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    monkeypatch.setattr(audio_routes, "transport", httpx.MockTransport(refuse))
    reply, _ = call(ws, "audio.outputs")
    assert reply["error"]["data"]["reason"] == "upstream_failed"


def test_a_second_change_while_one_is_in_flight_is_refused(daemon, ws):
    audio_routes._selecting.add("output")
    try:
        reply, _ = call(ws, "audio.select_output", device_name="JBL Clip 5")
    finally:
        audio_routes._selecting.discard("output")
    assert reply["error"]["data"]["reason"] == "conflict"
    assert daemon.requests == []


def test_the_relay_may_pick_the_speaker(daemon):
    from fast_body.web import rpc

    assert not {name for name in rpc.LAN_ONLY if name.startswith("audio.")}


@pytest.mark.parametrize(
    ("client", "url"),
    [
        (SimpleNamespace(host="localhost", port=8000), "http://127.0.0.1:8000"),
        (SimpleNamespace(host="10.0.0.5", port=8001), "http://10.0.0.5:8001"),
        (None, "http://127.0.0.1:8000"),
    ],
)
def test_the_daemon_is_the_one_the_robot_connection_uses(client, url):
    from fast_body.app import FastBodyCore

    assert FastBodyCore._daemon_url(SimpleNamespace(robot=SimpleNamespace(client=client))) == url
