"""A browser in a test reaches this computer and nothing else.

Clicking "Get Ollama" opens ollama.com, and "Show image" asks the picture's own address. So a run
asked both, and what was tested depended on whether they answered.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

_RULES = "--host-resolver-rules="
_HERE = "MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE 127.0.0.2, EXCLUDE localhost"


@pytest.fixture(autouse=True, scope="session")  # some files start one browser for all their tests
def _no_network() -> Iterator[None]:
    sync_api = pytest.importorskip("playwright.sync_api")
    with pytest.MonkeyPatch.context() as patch:
        for name in ("launch", "launch_persistent_context"):
            start = getattr(sync_api.BrowserType, name)

            def offline(self, *args, _start=start, **options):
                given = options.get("args") or []
                own = [arg.removeprefix(_RULES) for arg in given if arg.startswith(_RULES)]
                rest = [arg for arg in given if not arg.startswith(_RULES)]
                options["args"] = [*rest, "--no-proxy-server", _RULES + ", ".join([*own, _HERE])]
                return _start(self, *args, **options)

            patch.setattr(sync_api.BrowserType, name, offline)
        yield
