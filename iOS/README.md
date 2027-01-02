# Cagentic for iPhone

The app for talking to Cagentic on your computer. SwiftUI, iOS 26, no packages.

```bash
brew install xcodegen
cd iOS && xcodegen && open Cagentic.xcodeproj
```

The project file is made from `project.yml` and isn't committed.

| Folder | What is in it |
|---|---|
| `Cagentic/Core` | Chats, events, models and the demo. Foundation only |
| `Cagentic/Connection` | The encrypted line to a computer, finding it on the network, the Keychain |
| `Cagentic/Chat`, `Chats`, `Connect`, `Settings` | The screens |
| `Cagentic/App` | Start, colors and sizes, the ring |
| `store/listing.md` | Every text for the App Store |

## Trying it

- **Without a computer:** "Try the demo" on the first screen.
- **Against a real gateway:** `python iOS/tests/gateway.py /tmp/link` starts one with a scripted model and
  writes a pairing link to the file. Set `CAGENTIC_LINK` to it in the scheme (debug builds only).
- **Without a Mac:** `Core` and its tests build with Swift 6.2 for Linux. Make a package whose one target
  points at `Cagentic/Core` and whose test target points at `CagenticTests`, with
  `.defaultIsolation(MainActor.self)`. The screens need the workflow "iPhone app", which runs on every
  pull request that touches this folder. Its log ends with the screenshots, one line `PICTURE <name> <base64>` each.

## Getting it to people

`/testflight` as a comment on a merged pull request builds main and uploads it. What that needs from an
Apple Developer account is at the top of [testflight.yml](../.github/workflows/testflight.yml). Which build goes to
the App Store is chosen in App Store Connect, by a person.
