"""HTTP server for the companion page, and the `/rpc` socket everything talks over.

We run our own uvicorn rather than the one `ReachyMiniApp` starts for
`custom_app_url`, so the page works the same from the CLI as under the daemon.
`FastBodyApp` sets `dont_start_webserver` to keep the two from fighting over the
port.

Access control and the reasoning behind it are in the README's Companion page
section: an optional password, asked for once per browser and then kept in a
cookie, so the dashboard's open button (a plain URL) keeps working. There is no
TLS. Who may open `/rpc` is in web/rpc.py.
"""

from __future__ import annotations

import asyncio
import html
import inspect
import logging
import os
import secrets
import threading
from collections.abc import Callable
from functools import partial
from typing import Any
from urllib.parse import parse_qs

from fastapi import FastAPI
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse
from starlette.routing import Route

from fast_body import mcp_servers, memory
from fast_body.config import (
    AVAILABLE_TTS_VOICES,
    MEMORY_DIR,
    PACKAGE_DIR,
    Config,
    env_status,
    forget_env,
    persist_env,
)
from fast_body.listen_gate import LISTEN_MODES
from fast_body.personality import list_personalities
from fast_body.web import app_routes, rpc, settings_routes
from fast_body.web.access import (
    MAX_MESSAGE_CHARS,
    MIN_TOKEN_CHARS,
    RequestError,
    end_session,
    local_path,
    not_found,
    origin_ok,
    query_token_ok,
    start_session,
    token_ok,
)
from fast_body.web.hub import WebChatHub

__all__ = ["MAX_MESSAGE_CHARS", "WebChatServer"]

logger = logging.getLogger(__name__)

_STATIC = PACKAGE_DIR / "static"
_PAGE = _STATIC / "index.html"
_SETTINGS_PAGE = _STATIC / "settings.html"
_LOGIN_PAGE = _STATIC / "login.html"


def _lan_address() -> str:
    """The address other machines can reach this one on.

    Bound to 0.0.0.0 we don't know which interface a person will use, and logging
    `localhost` is useless on a robot — that is the robot talking about itself.
    Opening a UDP socket to a routable address makes the OS pick the outbound
    interface; nothing is sent.
    """
    import socket

    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # TEST-NET-1, guaranteed unrouted
            return str(s.getsockname()[0])
    except OSError:
        return "localhost"


class WebChatServer:
    """Serves the pages and the `/rpc` socket."""

    def __init__(
        self,
        hub: WebChatHub,
        *,
        host: str,
        port: int,
        token: str | None = None,
        daemon_url: str = "http://127.0.0.1:8000",
    ) -> None:
        self.hub = hub
        # The daemon's HTTP API, for the audio device methods.
        self.daemon_url = daemon_url.rstrip("/")
        self.host = host
        self.port = port
        # None means open — see the README for why that's the default. Set, the
        # pages ask for it once and keep the browser signed in with a cookie.
        self.token = (token or "").strip() or None
        # Pause after a wrong password, so guessing over the LAN is slow. Tests
        # set it to zero.
        self.login_delay = 1.0
        # False until the conversation loop is actually running. The pages use it
        # to tell "still being configured" apart from "broken".
        self.ready = False

        self._server: Any = None
        self._thread: threading.Thread | None = None

        # The running brain and the loop it lives on, so routes can attach and
        # detach MCP servers live. Bound by the app once `fast.run()` is open;
        # None outside that window, when changes only persist to the file.
        self._brain: Any = None
        self._brain_loop: Any = None
        # Called on the brain's loop after a route attaches a server.
        self._after_attach: Any = None

        self.rpc = rpc.build(self)
        hub.bind_notifier(self.rpc.broadcast_threadsafe)

    def bind_brain(self, brain: Any, loop: Any, after_attach: Any = None) -> None:
        self._brain, self._brain_loop, self._after_attach = brain, loop, after_attach

    def brain_bound(self) -> bool:
        return self._brain is not None

    def unbind_brain(self) -> None:
        self._brain = self._brain_loop = self._after_attach = None

    async def _on_brain(self, coro: Any, timeout: float) -> Any:
        """Run a coroutine on the brain's loop from a route on the server loop."""
        future = asyncio.run_coroutine_threadsafe(coro, self._brain_loop)
        try:
            return await asyncio.wait_for(asyncio.wrap_future(future), timeout)
        except TimeoutError:
            future.cancel()
            raise

    def url(self, host: str | None = None) -> str:
        """The address to open, token included when one is configured."""
        shown = host or (_lan_address() if self.host in ("0.0.0.0", "::") else self.host)
        base = f"http://{shown}:{self.port}/"
        return f"{base}?token={self.token}" if self.token else base

    async def _json_body(self, request: Any) -> tuple[dict | None, Any]:
        """The guarded JSON object of a POST, or (None, error response).

        Requiring JSON keeps a plain cross-site form POST from reaching a route,
        on top of the token and the origin check.
        """
        if not token_ok(request, self.token):
            return None, not_found()
        if not request.headers.get("content-type", "").startswith("application/json"):
            return None, JSONResponse({"error": "expected application/json"}, status_code=415)
        if not origin_ok(request.headers):
            return None, JSONResponse({"error": "bad origin"}, status_code=403)
        try:
            body = await request.json()
        except Exception:
            return None, JSONResponse({"error": "malformed body"}, status_code=400)
        if not isinstance(body, dict):
            return None, JSONResponse({"error": "expected an object"}, status_code=400)
        return body, None

    async def _answer(self, op: Callable[[dict[str, Any]], Any], params: dict[str, Any]) -> Any:
        try:
            result = op(params)
            if inspect.isawaitable(result):
                result = await result
        except RequestError as p:
            return p.response()
        return JSONResponse(result)

    async def http_get(self, op: Callable[[dict[str, Any]], Any], request: Any) -> Any:
        """A read: the token, then the operation on the query string."""
        if not token_ok(request, self.token):
            return not_found()
        return await self._answer(op, dict(request.query_params))

    async def http_post(self, op: Callable[[dict[str, Any]], Any], request: Any) -> Any:
        """A change: the guarded JSON body, then the operation on it."""
        body, error = await self._json_body(request)
        if body is None:
            return error
        return await self._answer(op, body)

    # ── routes ───────────────────────────────────────────────────────────
    def _serve(self, path: Any) -> Any:
        try:
            return HTMLResponse(path.read_text(encoding="utf-8"))
        except OSError as e:
            logger.error("page missing at %s: %s", path, e)
            return PlainTextResponse("Page unavailable", status_code=500)

    def _login_form(self, target: str, *, error: str = "") -> Any:
        """The sign-in page, which returns to `target` once the password is right."""
        try:
            page = _LOGIN_PAGE.read_text(encoding="utf-8")
        except OSError as e:
            logger.error("page missing at %s: %s", _LOGIN_PAGE, e)
            return PlainTextResponse("Page unavailable", status_code=500)
        page = page.replace("{{next}}", html.escape(local_path(target))).replace("{{error}}", html.escape(error))
        return HTMLResponse(page, status_code=401)

    async def _html_page(self, request: Any, path: Any) -> Any:
        """A page behind the lock: the sign-in form without a session, else the page.

        A token in the URL (the link the CLI logs) also signs the browser in, so
        the next plain visit, from the dashboard's button say, needs nothing.
        """
        if not token_ok(request, self.token):
            return self._login_form(request.url.path)
        response = self._serve(path)
        if self.token is not None and query_token_ok(request, self.token):
            start_session(response, self.token)
        return response

    async def _page(self, request: Any) -> Any:
        return await self._html_page(request, _PAGE)

    async def _settings_page(self, request: Any) -> Any:
        return await self._html_page(request, _SETTINGS_PAGE)

    async def _login(self, request: Any) -> Any:
        """A plain form POST from the sign-in page: `token` and `next`."""
        if not origin_ok(request.headers):
            return JSONResponse({"error": "bad origin"}, status_code=403)
        if not request.headers.get("content-type", "").startswith("application/x-www-form-urlencoded"):
            return JSONResponse({"error": "expected a form"}, status_code=415)
        raw = (await request.body())[:4096].decode("utf-8", "replace")
        fields = parse_qs(raw, keep_blank_values=True)
        submitted = (fields.get("token") or [""])[0]
        target = local_path((fields.get("next") or ["/"])[0])
        if self.token is None:
            return RedirectResponse(target, status_code=303)
        if not secrets.compare_digest(submitted, self.token):
            await asyncio.sleep(self.login_delay)
            return self._login_form(target, error="That password is not right.")
        response = RedirectResponse(target, status_code=303)
        start_session(response, self.token)
        return response

    async def _logout(self, request: Any) -> Any:
        """Forget this browser. Other browsers stay signed in."""
        body, error = await self._json_body(request)
        if body is None:
            return error
        response = JSONResponse({"signed_out": True})
        end_session(response)
        return response

    async def _lock(self, request: Any) -> Any:
        """Set, change or remove the password. Setting it signs this browser in."""
        body, error = await self._json_body(request)
        if body is None:
            return error
        if body.get("remove") is True:
            forget_env("WEB_CHAT_TOKEN")
            self.token = None
            response = JSONResponse({"locked": False})
            end_session(response)
            return response
        token = str(body.get("token", "")).strip()
        if len(token) < MIN_TOKEN_CHARS:
            return JSONResponse({"error": f"use at least {MIN_TOKEN_CHARS} characters"}, status_code=400)
        # dotenv reads the .env back at the next start: `#` begins a comment and
        # a quoted value is unquoted, so either would change the password then.
        if "#" in token or token[0] in "\"'":
            return JSONResponse({"error": "no # and no quotes at the start"}, status_code=400)
        persist_env({"WEB_CHAT_TOKEN": token})
        self.token = os.environ.get("WEB_CHAT_TOKEN") or token
        response = JSONResponse({"locked": True})
        start_session(response, self.token)
        return response

    async def _status(self, request: Any) -> Any:
        """What is configured, and what is stopping the conversation starting."""
        if not token_ok(request, self.token):
            return not_found()
        cfg = Config()
        return JSONResponse(
            {
                "keys": env_status(),  # names to booleans; never the values
                "errors": cfg.validate(),
                "ready": self.ready,
                "locked": self.token is not None,
                "missing_servers": mcp_servers.card_problems(),
                # Not secret, unlike the keys — the page shows and sets these.
                "personality": {"current": cfg.personality, "available": list_personalities()},
                "voice": {
                    "current": cfg.resolve_tts_voice(),
                    "override": cfg.tts_voice_overridden(),
                    "available": list(AVAILABLE_TTS_VOICES),
                },
                "face_tracking": {
                    "current": "on" if cfg.face_tracking else "off",
                    "available": ["off", "on"],
                },
                "memory": {
                    "current": "on" if cfg.enable_memory else "off",
                    "available": ["on", "off"],
                },
                "listen_mode": {
                    "current": cfg.listen_mode if cfg.listen_mode in LISTEN_MODES else LISTEN_MODES[0],
                    "available": list(LISTEN_MODES),
                },
            }
        )

    async def _save_settings(self, request: Any) -> Any:
        body, error = await self._json_body(request)
        if body is None:
            return error
        body.pop("WEB_CHAT_TOKEN", None)  # only through /lock, which checks it and signs in
        written = persist_env({k: str(v) for k, v in body.items()})
        errors = Config().validate()
        return JSONResponse({"written": written, "keys": env_status(), "errors": errors})

    def memory_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """What the robot has written down. Metadata only, never the transcript."""
        cfg = Config()
        return {
            "enabled": cfg.enable_memory,
            "directory": str(MEMORY_DIR),
            "resume_hours": cfg.memory_resume_h,
            "sessions": memory.list_sessions(),
        }

    async def memory_forget(self, params: dict[str, Any]) -> dict[str, Any]:
        """Delete one saved conversation, or all of them."""
        live = memory.live_session_name()
        if params.get("all") is True:
            removed = memory.forget_all()
            forgetting_live = True
        else:
            name = str(params.get("name", "")).strip()
            if not name:
                raise RequestError(400, "name or all is required")
            removed = 1 if memory.delete_session(name) else 0
            forgetting_live = name == live
        # The file is gone; the brain still holds the conversation until told.
        cleared = False
        if forgetting_live and self._brain is not None:
            try:
                cleared = await self._on_brain(memory.forget_live(self._brain), timeout=5.0)
            except Exception as e:
                logger.warning("could not clear the live conversation: %s", e)
        if forgetting_live:
            # The page would otherwise keep showing a conversation the robot
            # no longer has.
            self.hub.clear()
        return {"removed": removed, "cleared": cleared, "sessions": memory.list_sessions()}

    def _build_app(self) -> FastAPI:
        app = FastAPI(
            openapi_url=None,
            docs_url=None,
            redoc_url=None,
            routes=[
                Route("/", self._page),
                Route("/settings", self._settings_page),
                Route("/settings", self._save_settings, methods=["POST"]),
                Route("/login", self._login, methods=["POST"]),
                Route("/logout", self._logout, methods=["POST"]),
                Route("/lock", self._lock, methods=["POST"]),
                Route("/status", self._status),
                Route("/memory", partial(self.http_get, self.memory_list)),
                Route("/memory/forget", partial(self.http_post, self.memory_forget), methods=["POST"]),
                *settings_routes.routes(self),
                *app_routes.routes(self),
            ],
        )
        self.rpc.mount(app, rpc.RPC_PATH)
        app.add_middleware(rpc.RpcGate, server=self)
        return app

    # ── lifecycle ────────────────────────────────────────────────────────
    def start(self) -> None:
        """Run uvicorn on its own thread."""
        import uvicorn

        config = uvicorn.Config(
            self._build_app(),
            host=self.host,
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, name="web-chat", daemon=True)
        self._thread.start()
        logger.info("chat page: %s", self.url())

    def stop(self) -> None:
        if self._server is not None:
            self._server.should_exit = True
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
