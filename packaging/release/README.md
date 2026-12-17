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
5. The *Desktop* workflow builds the Windows installer and the two Mac apps (Apple silicon,
   Intel), self-tests each, then its `release` job signs one `latest.json` naming all of them
   and attaches everything to the release, the manifest last. A Mac build that failed is left
   out (Mac apps see no update for that release); a failed Windows build stops the release. Publish it as a full release, not a pre-release:
   `releases/latest` skips pre-releases, so installed apps would never see it.

## When a release is bad: rolling back

Installed apps only ever move *up*: `updater.is_newer` refuses an older version, so a signed
manifest can't be replayed to push people back onto an old build with known bugs. That means
a rollback is a new, higher version carrying the old code, never a re-tag.

1. **Stop the spread first.** Edit the bad GitHub release and mark it as a pre-release.
   `releases/latest` skips pre-releases, so `latest.json` falls back to the previous release
   within an app's next check (at most six hours) and nobody else updates onto the bad one.
   Apps already on it stay there until step 2.
2. **Ship the fix as the next version.** Branch from the last good tag
   (`git checkout -b rollback v<good>`), cherry-pick anything that must stay (a security fix),
   set the next patch version in `cagentic/__init__.py`, write its notes ("Undoes 0.x.y, which
   ..."), and release it with the normal checklist above. Every installed copy, including the
   ones on the bad build, updates to it.
3. **Someone who can't wait** can reinstall the previous version by hand: every release keeps
   its `Cagentic-Setup-<version>.exe`, and running an older installer over a newer install is
   allowed. Their data folder is untouched either way, with one catch: versions before the
   DPAPI change (0.5.0 and older) can't open API keys a newer version sealed on Windows, so
   after going back that far they re-enter their keys in Settings. The app will offer the fixed version
   from step 2 once it exists.

Never delete the bad release's assets: an app mid-download would fail its size and SHA-256
check and retry later, which is fine, but a missing asset gives people nothing to compare a
report against.

## Trying the update card without a release

`CAGENTIC_FAKE_UPDATE=1 cagentic-desktop` offers a made-up newer version twenty seconds after
launch. Installing it is disabled; it only shows the card and its buttons.
