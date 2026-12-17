#!/usr/bin/env python3
"""Create the key that signs desktop updates. Run once, on your own machine:

    python packaging/release/make_update_key.py

It writes:
    cagentic/update_key.pub                   the public half — commit this; the app ships it
    ~/.cagentic-release/update-signing.key    the secret half — never commit it, back it up

and, if the GitHub CLI (`gh`) is installed and signed in, stores the secret half as the
CAGENTIC_UPDATE_KEY Actions secret the release workflow signs with. Otherwise it prints the
command to do that yourself.

Lose the secret and installed apps can't take another update until they are reinstalled by hand
with a build that carries a new public key — so keep the backup somewhere safe. It refuses to
overwrite an existing key for exactly that reason.
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from cagentic import ed25519  # noqa: E402

PUBLIC = ROOT / "cagentic" / "update_key.pub"
SECRET = Path.home() / ".cagentic-release" / "update-signing.key"


def main() -> int:
    if PUBLIC.exists() or SECRET.exists():
        print(f"A key already exists ({PUBLIC if PUBLIC.exists() else SECRET}). Not replacing it:")
        print("apps already installed trust only that key.")
        return 1
    secret = os.urandom(32)
    encoded_secret = base64.b64encode(secret).decode()
    SECRET.parent.mkdir(parents=True, exist_ok=True)
    SECRET.write_text(encoded_secret + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(SECRET, 0o600)
    PUBLIC.write_text(
        base64.b64encode(ed25519.public_key(secret)).decode() + "\n", encoding="utf-8"
    )
    print(f"public key  -> {PUBLIC.relative_to(ROOT)}  (commit this)")
    print(f"secret key  -> {SECRET}  (back this up; never commit it)")

    gh = shutil.which("gh")
    if gh:
        result = subprocess.run(
            [gh, "secret", "set", "CAGENTIC_UPDATE_KEY", "--repo", "Darthness2/Cagentic"],
            input=encoded_secret,
            text=True,
        )
        if result.returncode == 0:
            print("stored as the CAGENTIC_UPDATE_KEY Actions secret")
            return 0
    print("\nNow add the secret to GitHub, either with the GitHub CLI:")
    print(f'    gh secret set CAGENTIC_UPDATE_KEY --repo Darthness2/Cagentic < "{SECRET}"')
    print("or in the repository's Settings > Secrets and variables > Actions, as")
    print("CAGENTIC_UPDATE_KEY, pasting the contents of the secret key file.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
