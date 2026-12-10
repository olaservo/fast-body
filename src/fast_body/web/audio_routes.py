"""The robot's speaker and microphone choice, asked of the daemon.

The daemon on the audio fork lists and selects devices under
`/api/audio-devices`. A stock daemon has no such routes and answers 404, which
the list methods report as `available: false`. A page served from a Space
cannot reach the daemon's HTTP API, so it asks here over `/rpc`.

fast-body hears a new selection only after it restarts: the SDK reads the
selection once, when it opens the audio.
"""

from __future__ import annotations

import logging
from functools import partial
from typing import TYPE_CHECKING, Any

import httpx

from fast_body.web.access import RequestError

if TYPE_CHECKING:
    from reachy_mini.apps.jsonrpc_server import JsonRpcServer

    from fast_body.web.server import WebChatServer

logger = logging.getLogger(__name__)

# Listing enumerates devices in the daemon, which takes a moment.
LIST_TIMEOUT_S = 10.0
# Selecting enumerates once more, then rebuilds the daemon's media pipeline
# (about 10 s observed on the robot).
SELECT_TIMEOUT_S = 40.0

# Tests replace this with an httpx.MockTransport.
transport: httpx.AsyncBaseTransport | None = None

# Kinds with a selection in flight. A second request waits for none: retries
# tear down a Bluetooth link, so it is refused instead.
_selecting: set[str] = set()


async def _daemon(server: WebChatServer, method: str, path: str, timeout: float, body: Any = None) -> httpx.Response:
    url = f"{server.daemon_url}/api/audio-devices/{path}"
    try:
        async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
            return await client.request(method, url, json=body)
    except httpx.TimeoutException as e:
        raise RequestError(504, f"the daemon did not answer within {timeout:.0f} s") from e
    except httpx.HTTPError as e:
        raise RequestError(502, f"could not reach the daemon: {e}") from e


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except Exception:
        detail = None
    return str(detail or response.text or response.status_code)


def _selected(response: httpx.Response) -> str | None:
    if response.status_code in (404, 409):
        raise RequestError(response.status_code, _detail(response))
    if response.status_code != 200:
        raise RequestError(502, f"the daemon answered {response.status_code}: {_detail(response)}")
    name = response.json().get("device_name")
    return name if isinstance(name, str) and name else None


async def devices(server: WebChatServer, kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """{available, devices: [{name, aec}], selected, connected}.

    `connected` is false when the selection names a device the daemon does not
    list: the daemon keeps that selection and plays through the built-in card.
    """
    listed = await _daemon(server, "GET", kind, LIST_TIMEOUT_S)
    if listed.status_code == 404:
        return {"available": False}
    if listed.status_code != 200:
        raise RequestError(502, f"the daemon answered {listed.status_code}: {_detail(listed)}")
    found = [
        {"name": d["name"], "aec": bool(d.get("aec"))}
        for d in listed.json().get("devices", [])
        if isinstance(d, dict) and isinstance(d.get("name"), str)
    ]
    selected = _selected(await _daemon(server, "GET", f"{kind}/selected", LIST_TIMEOUT_S))
    return {
        "available": True,
        "devices": found,
        "selected": selected,
        "connected": selected is None or selected in {d["name"] for d in found},
    }


async def _change(server: WebChatServer, kind: str, method: str, *, restart: bool, body: Any = None) -> dict[str, Any]:
    if kind in _selecting:
        raise RequestError(409, f"an {kind} change is already in progress")
    _selecting.add(kind)
    try:
        path = f"{kind}/selected"
        if restart:
            path += "?restart_app=fast_body"
        response = await _daemon(server, method, path, SELECT_TIMEOUT_S, body)
        selected = _selected(response)
    finally:
        _selecting.discard(kind)
    logger.info("audio %s set to %s", kind, selected or "the built-in card")
    return {"selected": selected, "restart_required": not response.json().get("app_restart_handled", False)}


async def select(server: WebChatServer, kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """Select a device by the name the list gave: {device_name}."""
    name = params.get("device_name")
    if not isinstance(name, str) or not name:
        raise RequestError(400, "device_name is required")
    return await _change(server, kind, "POST", restart=params.get("restart_app") is True, body={"device_name": name})


async def clear(server: WebChatServer, kind: str, params: dict[str, Any]) -> dict[str, Any]:
    """Go back to the built-in card."""
    return await _change(server, kind, "DELETE", restart=params.get("restart_app") is True)


def register(rpc: JsonRpcServer, server: WebChatServer) -> None:
    from fast_body.web.rpc import expose

    for kind, plural in (("output", "outputs"), ("input", "inputs")):
        expose(rpc, f"audio.{plural}", partial(devices, server, kind))
        expose(rpc, f"audio.select_{kind}", partial(select, server, kind))
        expose(rpc, f"audio.clear_{kind}", partial(clear, server, kind))
