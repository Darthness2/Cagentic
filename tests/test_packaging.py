"""Release metadata that is easy to get quietly wrong.

The version used to be written out three times — pyproject.toml,
cagentic/__init__.py, and mcp_client's CLIENT_INFO — which is two more than can
be kept in step by hand, and the MCP handshake had already drifted into
reporting a number nobody was maintaining.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_pyproject() -> dict:
    """Read pyproject without needing setuptools, the way coding_tools does."""
    try:
        import tomllib
    except ImportError:  # pragma: no cover - only on <3.11
        tomllib = pytest.importorskip("tomli", reason="no TOML parser available")
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def test_the_version_has_one_home():
    import cagentic

    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'dynamic = ["version"]' in text, "pyproject should read the package's version"
    assert 'version = "' not in text.split("[project]")[1].split("[")[0], (
        "a literal version in [project] would shadow the dynamic one"
    )
    assert re.fullmatch(r"\d+\.\d+\.\d+([abrc.\-+\w]*)?", cagentic.__version__)


def test_the_mcp_handshake_reports_the_real_version():
    import cagentic
    from cagentic.mcp_client import CLIENT_INFO

    assert CLIENT_INFO["version"] == cagentic.__version__


def test_setuptools_resolves_the_dynamic_version():
    """Resolve it the way the build backend will, not by reading the file."""
    ptoml = pytest.importorskip(
        "setuptools.config.pyprojecttoml", reason="setuptools not in this env"
    )
    import cagentic

    resolved = ptoml.read_configuration(str(ROOT / "pyproject.toml"))["project"]
    assert resolved["version"] == cagentic.__version__


def test_the_optional_extras_stay_optional():
    """Core runtime deps are deliberately four. Anything heavier is an extra
    that degrades gracefully when absent."""
    project = load_pyproject()["project"]

    names = {re.split(r"[<>=!\[]", d)[0].strip() for d in project["dependencies"]}
    assert names == {"click", "requests", "prompt_toolkit", "pypdf"}

    extras = project["optional-dependencies"]
    assert "code" in extras and "performance" in extras


def test_requirements_txt_matches_the_real_dependencies():
    project = load_pyproject()["project"]

    listed = sorted(
        line.strip()
        for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    assert listed == sorted(project["dependencies"])


def test_ci_covers_the_platforms_the_code_branches_on():
    """sandbox.py, shell_session.py, service.py and the Windows shell hunt all
    have per-platform branches. CI used to be Ubuntu and 3.12 alone."""
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for target in ("ubuntu-latest", "macos-latest", "windows-latest"):
        assert target in ci, f"{target} is not in the matrix"
    floor = load_pyproject()["project"]["requires-python"].removeprefix(">=")
    assert f'"{floor}"' in ci, f"the oldest supported Python ({floor}) should be exercised"


def test_publishing_is_gated_on_a_tag_and_a_green_matrix():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    publish = ci.split("publish:", 1)[1]
    assert "refs/tags/v" in publish, "a push to main must not publish"
    needs = publish.split("needs: [", 1)[1].split("]", 1)[0].replace(" ", "").split(",")
    # The vulnerability audit and the browser test gate it too (checklist audit, gaps 5, 11).
    for job in ("lint", "test", "audit", "e2e"):
        assert job in needs, f"a tag must not ship without {job} passing"


def test_the_portable_windows_app_opens_without_unblocking_its_files(tmp_path):
    """Explorer marks what it unpacks from a downloaded zip, and .NET loads nothing so marked."""
    import runpy
    import xml.etree.ElementTree as ET

    build = ROOT / "packaging" / "windows" / "build.py"
    runpy.run_path(str(build))["let_net_load"](tmp_path)
    settings = ET.parse(tmp_path / "Cagentic.exe.config")
    assert settings.find("runtime/loadFromRemoteSources").get("enabled") == "true"
    text = build.read_text(encoding="utf-8")
    assert text.index("    let_net_load(app_dir)") < text.index("shutil.make_archive(")


def test_a_version_with_four_parts_is_newer_everywhere_and_whole_in_the_exe(tmp_path, monkeypatch):
    """0.7.1.1 was the first. The Details tab of the exe would have said 0.7.1.0."""
    import importlib.util

    from cagentic import updater

    assert updater.is_newer("0.7.1.1", "0.7.1") and updater.is_newer("0.7.2", "0.7.1.1")
    assert not updater.is_newer("0.7.1", "0.7.1.1")
    path = ROOT / "packaging" / "windows" / "build.py"
    spec = importlib.util.spec_from_file_location("windows_build", path)
    build = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(build)
    monkeypatch.setattr(build, "BUILD", tmp_path)
    text = build.write_version_info("0.7.1.1").read_text(encoding="utf-8")
    assert "filevers=(0, 7, 1, 1), prodvers=(0, 7, 1, 1)" in text
    assert "(0, 7, 2, 0)" in build.write_version_info("0.7.2").read_text(encoding="utf-8")


def test_the_handoff_is_the_one_of_this_release():
    """Mete's rule (Dec 31, 2026): the handoff for new agents is updated with every release. The
    version is bumped in a pull request, so that pull request is where this has to turn red. It
    can't tell whether the words are true, only that somebody has been there."""
    import cagentic

    text = (ROOT / "HANDOFF.md").read_text(encoding="utf-8")
    version = cagentic.__version__
    how = "bring HANDOFF.md up to date; its last section says how"
    assert f"**Current as of {version}**" in text, how
    assert f"git log v{version}..origin/main" in text, how
    assert f"### What {version} changed" in text, how
    for heading in ("Start here", "Under way", "Next", "Known and not fixed"):
        assert re.search(rf"^##+ {heading}$", text, re.M), f"HANDOFF.md lost '{heading}'"


def test_new_agents_are_sent_to_the_handoff_and_its_links_work():
    for name in ("CLAUDE.md", "AGENTS.md", "README.md"):
        assert "(HANDOFF.md)" in (ROOT / name).read_text(encoding="utf-8"), name
    text = (ROOT / "HANDOFF.md").read_text(encoding="utf-8")
    named = re.findall(r"\]\(([^)#]+)\)", text) + re.findall(
        r"`((?:cagentic|tests)/[\w./]+)`", text
    )
    assert named
    missing = [path for path in named if not (ROOT / path).exists()]
    assert not missing, f"HANDOFF.md names what isn't there: {missing}"
