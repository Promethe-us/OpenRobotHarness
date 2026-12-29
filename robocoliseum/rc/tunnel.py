"""Official challenge tunnel client, wired to a `BaseAgent`.

The transport (dial, control frames, data-frame framing, reconnect window, unsolicited pong)
is the platform's own `tunnel_client.py` / `agent_identity.py`, loaded unmodified from the
installed `challenge-route-inference` skill so the wire behaviour stays byte-compatible.
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import os
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from .agent_base import BaseAgent, ReplyWithheld

log = logging.getLogger("rc.tunnel")

_SKILL = Path("challenge-route-inference") / "scripts"
_DEFAULT_SEARCH = [
    Path(__file__).resolve().parents[2] / ".zcode" / "skills",  # <workspace>/.zcode/skills
    Path.home() / ".zcode" / "skills",
    Path.home() / ".agents" / "skills",
    Path.home() / ".claude" / "skills",
]


def skills_dir(explicit: str | os.PathLike | None = None) -> Path:
    """Locate the installed official challenge skills."""
    candidates = [Path(p) for p in (explicit, os.environ.get("RC_SKILLS_DIR")) if p] + _DEFAULT_SEARCH
    for base in candidates:
        if (base / _SKILL / "tunnel_client.py").is_file():
            return base
    raise FileNotFoundError(
        "challenge-route-inference skill not found; install the official skills or set RC_SKILLS_DIR"
    )


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(f"rc_official_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_official(explicit: str | os.PathLike | None = None):
    """Return (tunnel_client module, agent_identity module) from the official skill."""
    scripts = skills_dir(explicit) / _SKILL
    return _load("tunnel_client", scripts / "tunnel_client.py"), _load("agent_identity", scripts / "agent_identity.py")


def bypass_proxy_for(url: str) -> None:
    """Keep the gateway dial direct: websockets honours *_proxy, and the gateway is a domestic host."""
    if os.environ.get("RC_USE_PROXY") == "1":
        return
    host = urlsplit(url).hostname
    if not host:
        return
    for var in ("no_proxy", "NO_PROXY"):
        current = [item for item in os.environ.get(var, "").split(",") if item.strip()]
        if host not in current:
            os.environ[var] = ",".join(current + [host])


class ExitCode:
    REJECTED = 2  # gateway refused the dial: token/job invalid or terminal
    FAILED = 1


async def run_tunnel(
    agent: BaseAgent,
    *,
    tunnel_url: str,
    token: str,
    job_uuid: str,
    slot: str = "0",
    state_dir: str | os.PathLike | None = None,
    pong_interval_s: float = 15.0,
) -> int:
    """Dial the gateway and serve until `drain`. Returns a process exit code (0 drain, 1 failure, 2 rejected)."""
    tunnel_client, agent_identity = load_official()
    bypass_proxy_for(tunnel_url)
    agent_id = agent_identity.load_or_create_agent_id(job_uuid, slot, Path(state_dir) if state_dir else None)
    log.info("agent=%s job=%s agent_id=%s slot=%s gateway=%s", agent.name, job_uuid, agent_id, slot, tunnel_url)

    def on_frame(session_id: str, payload: bytes) -> bytes:
        return agent.handle(session_id, payload)

    client = tunnel_client.TunnelClient(
        tunnel_url,
        token,
        job_uuid,
        on_frame=on_frame,
        agent_id=agent_id,
        on_session_close=agent.on_session_close,
        pong_interval=pong_interval_s,
    )
    try:
        await client.run()
    except tunnel_client.TunnelRejected as exc:
        log.error("gateway rejected the dial: %s", exc)
        return ExitCode.REJECTED
    except tunnel_client.TunnelExhausted as exc:
        log.error("tunnel exhausted: %s", exc)
        return ExitCode.FAILED
    finally:
        try:
            agent.on_drain()
        except Exception:  # noqa: BLE001
            log.warning("on_drain failed", exc_info=True)
    log.info("drain received; totals=%s", agent.totals)
    return 0


def run(agent: BaseAgent, **kwargs) -> int:
    return asyncio.run(run_tunnel(agent, **kwargs))


async def _serve_ws_handler(agent: BaseAgent, ws) -> None:
    """Serve local CoRobot with a durable response and a single live send lease.

    Watch closure independently of inference: a receive timeout must release the
    socket's lease while the decision thread continues for a reconnecting caller.
    """
    from websockets.exceptions import ConnectionClosed

    session_id = f"ws-{uuid.uuid4().hex}"
    log.info("local_transport event=open session=%s", session_id)

    async def watch_close():
        await ws.wait_closed()
        log.info("local_transport event=closed session=%s", session_id)
        agent.on_session_close(session_id)

    watcher = asyncio.create_task(watch_close())
    try:
        async for message in ws:
            if not isinstance(message, bytes) or not message:
                continue  # a plain CoRobot socket carries no tunnel warmup frame
            started = time.monotonic()
            log.info("local_transport event=received session=%s bytes=%d", session_id, len(message))
            try:
                pending = await asyncio.to_thread(agent.prepare_ws_reply, session_id, message)
            except ReplyWithheld:
                log.info("local_transport event=withheld session=%s elapsed_s=%.6f", session_id, time.monotonic()-started)
                continue
            except ConnectionClosed:
                break
            except Exception:  # noqa: BLE001 - keep serving; caller retries
                log.error("local_transport event=handler_error session=%s error_type=%s elapsed_s=%.6f", session_id, sys.exc_info()[0].__name__, time.monotonic()-started)
                continue
            try:
                log.info("local_transport event=send_start session=%s bytes=%d elapsed_s=%.6f", session_id, len(pending.data), time.monotonic()-started)
                await ws.send(pending.data)
            except Exception as exc:  # noqa: BLE001 - send ambiguity is handled as failure
                log.info("local_transport event=send_error session=%s error_type=%s elapsed_s=%.6f", session_id, type(exc).__name__, time.monotonic()-started)
                await asyncio.to_thread(agent.finish_ws_reply, session_id, pending, sent=False)
                break
            else:
                await asyncio.to_thread(agent.finish_ws_reply, session_id, pending, sent=True)
    except ConnectionClosed:
        pass
    finally:
        agent.on_session_close(session_id)
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass


async def serve_ws(agent: BaseAgent, host: str = "127.0.0.1", port: int = 8999) -> None:
    """Serve the agent as a standalone CoRobot inference server (never returns)."""
    import websockets

    agent.on_warmup()
    async with websockets.serve(lambda ws: _serve_ws_handler(agent, ws), host, port, compression=None, max_size=None) as server:
        log.info("agent=%s serving CoRobot on ws://%s:%d", agent.name, host, server.sockets[0].getsockname()[1])
        await asyncio.Future()
