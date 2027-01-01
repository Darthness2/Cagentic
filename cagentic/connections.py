"""Connecting a service by its name, the same from the page, the terminal and a chat.

What belongs together and was three places with a file to edit before: put the server into the
settings, open the page to sign in on, switch its tools on, and take it all back when nothing came
of it. A service that somebody didn't sign in to after all leaves nothing behind in the settings.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from . import config as _config
from . import github, mcp_auth, mcp_catalog, mcp_config
from .mcp_client import MCPError, MCPManager
from .tools import DEFAULT_GROUPS

_log = logging.getLogger(__name__)


def manager_of(state: Any, config: dict) -> MCPManager:
    if state.mcp is None:
        state.update(mcp=MCPManager(config))
    return state.mcp


def _switch_on(state: Any, config: dict, group: str) -> None:
    groups = set(DEFAULT_GROUPS if state.tool_groups is None else state.tool_groups)
    if group not in groups:
        state.update(tool_groups=groups | {group})
        _config.set_value(config, "tool_groups", sorted(groups | {group}))


def _save(config: dict) -> None:
    try:
        _config.save(config)
    except (OSError, TypeError, ValueError):
        _log.warning("could not save the settings", exc_info=True)


def connect(
    state: Any,
    config: dict,
    service: mcp_catalog.Service,
    show: Callable[[str], Any] | None = None,
) -> mcp_auth.Attempt:
    """Begin to connect a service that one signs in to (not GitHub, see `connect_github`)."""
    manager = manager_of(state, config)
    manager.refresh()
    new = not manager.called(service)
    name = manager.add_service(service)
    manager.refresh()

    def over(attempt: mcp_auth.Attempt) -> None:
        if attempt.error and new:
            mcp_config.remove(config, name)
            manager.refresh()
        elif not attempt.error:
            _switch_on(state, config, "mcp")
        _save(config)

    return manager.sign_in(name, show, over)


def disconnect(state: Any, config: dict, name: str) -> None:
    """Take a server out of the settings, and sign out of it."""
    manager = manager_of(state, config)
    manager.forget(name)
    mcp_config.remove(config, name)
    manager.refresh()
    _save(config)


def connect_github(state: Any, config: dict) -> str:
    """Use the GitHub account that Git on this computer is signed in to. Returns whose it is."""
    token = github.account_here()
    if not token:
        raise MCPError(
            "Git on this computer isn't signed in to GitHub. Sign in with GitHub Desktop or "
            '"gh auth login" and connect again, or paste an access token in Settings > '
            "Connections (/login github in the terminal)."
        )
    whose = github.whose_token(token, bool(state.insecure_ssl))
    if whose.get("problem"):
        raise MCPError(
            "GitHub no longer accepts the sign-in that Git has on this computer. Sign in there "
            "again, or paste an access token in Settings > Connections."
        )
    if not whose:
        raise MCPError("GitHub can't be reached right now. Try again in a moment.")
    _config.set_value(config, "github.token", token)
    state.update(github_token=token)
    _switch_on(state, config, "github")
    _save(config)
    return whose["login"]


def connected(state: Any, config: dict, service: mcp_catalog.Service) -> bool:
    """Whether a service is there and waits for nobody."""
    if service.id == "github":
        return github.has_token(state) and "github" in (state.tool_groups or ())
    manager = manager_of(state, config)
    name = manager.called(service)
    server = manager.servers.get(name) if name else None
    return bool(
        server and not server.wants_sign_in and not server.problem and manager.tools_known(name)
    )
