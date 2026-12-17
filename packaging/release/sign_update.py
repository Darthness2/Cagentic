#!/usr/bin/env python3
"""Write the signed latest.json that installed desktop apps check for updates.

    CAGENTIC_UPDATE_KEY=<base64 secret> python packaging/release/sign_update.py \
        dist/Cagentic-Setup-0.6.0.exe [dist/Cagentic-0.6.0-mac-apple-silicon.zip ...]

The Windows installer comes first and is required: its block and the top-level signature are
the format every installed Windows app reads. Each Mac zip after it becomes a `macos-<arch>`
entry with its own signature (see cagentic/updater.py). A Mac build that failed is simply not
passed, and Mac apps see no update for that release rather than a broken one.

Run by the Desktop workflow on a v* tag, after the installer is built; the manifest is uploaded
to the same release, so `releases/latest/download/latest.json` always names the newest
installer. Refuses to sign with a key whose public half doesn't match cagentic/update_key.pub —
a manifest the shipped apps can't verify would be a release nobody can update to. Also refuses
when packaging/release/notes/<version>.md is missing (it becomes the update card's "What's new"
and the release body, as AnyGear's deploy/release-notes/ does) or the tag isn't v<version>.
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NOTES_DIR = ROOT / "packaging" / "release" / "notes"
sys.path.insert(0, str(ROOT))

from cagentic import __version__, ed25519, updater  # noqa: E402


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    installer = Path(argv[0])
    if installer.suffix.lower() != ".exe":
        print(f"{installer.name}: the Windows installer must come first.")
        return 2
    mac_entries: dict[str, Path] = {}
    for extra in argv[1:]:
        match = re.fullmatch(r"Cagentic-.+-mac-(apple-silicon|intel)\.zip", Path(extra).name)
        if not match:
            print(f"{Path(extra).name}: not a Mac update zip (Cagentic-<ver>-mac-<arch>.zip).")
            return 2
        mac_entries[f"macos-{match.group(1)}"] = Path(extra)
    raw = os.environ.get("CAGENTIC_UPDATE_KEY", "").strip()
    if not raw:
        print("CAGENTIC_UPDATE_KEY is not set; run packaging/release/make_update_key.py first.")
        return 1
    secret = base64.b64decode(raw, validate=True)
    shipped = updater.public_key()
    if shipped is None or ed25519.public_key(secret) != shipped:
        print("CAGENTIC_UPDATE_KEY doesn't match cagentic/update_key.pub; refusing to sign.")
        return 1
    notes_file = NOTES_DIR / f"{__version__}.md"
    if not notes_file.is_file():
        print(f"{notes_file.relative_to(ROOT)} is missing; every release needs its notes.")
        return 1
    tag = os.environ.get("GITHUB_REF_NAME", "")
    if tag.startswith("v") and tag != f"v{__version__}":
        print(f"tag {tag} doesn't match cagentic/__init__.py ({__version__}); refusing to sign.")
        return 1
    url = f"{updater.RELEASE_DOWNLOAD_PREFIX}v{__version__}/{installer.name}"
    notes = notes_file.read_text(encoding="utf-8").strip()
    manifest = updater.manifest_for(installer, __version__, url, secret, notes)
    for key, archive in mac_entries.items():
        if __version__ not in archive.name:
            print(f"{archive.name} isn't version {__version__}; refusing to sign.")
            return 1
        mac_url = f"{updater.RELEASE_DOWNLOAD_PREFIX}v{__version__}/{archive.name}"
        manifest[key] = updater.platform_entry(archive, __version__, mac_url, secret)
    out = installer.parent / "latest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"signed {', '.join([installer.name, *(a.name for a in mac_entries.values())])} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
