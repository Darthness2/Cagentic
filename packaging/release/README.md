# Releasing Cagentic

One checklist, in order. Installed desktop apps update from whatever this publishes, so every
step matters.

## Once: the update signing key

```
python packaging/release/make_update_key.py
```

It writes the public key to `cagentic/update_key.pub` (commit it) and the private key to
`~/.cagentic-release/update-signing.key`, and stores the private key as the repository secret
`CAGENTIC_UPDATE_KEY` (through `gh`, or it prints the steps). Back the private key up somewhere
safe. **If it is lost, installed apps can never update again**; if it leaks, anyone can sign an
update. It never goes in the repository or a chat.

## Each release

1. Set the version in `cagentic/__init__.py` (the only place it lives).
2. Write `packaging/release/notes/<version>.md`: a few lines a person will read in the update
   card's "What's new" and on the release page. The release fails without it.
3. Move the CHANGELOG's *Unreleased* section under the version.
4. Merge to `main`, then tag it: `git tag v<version> && git push origin v<version>`.
5. The *Desktop* workflow builds the installer, self-tests the exe, signs `latest.json` and
   attaches both to the release. Publish it as a full release, not a pre-release:
   `releases/latest` skips pre-releases, so installed apps would never see it.

## Trying the update card without a release

`CAGENTIC_FAKE_UPDATE=1 cagentic-desktop` offers a made-up newer version twenty seconds after
launch. Installing it is disabled; it only shows the card and its buttons.
