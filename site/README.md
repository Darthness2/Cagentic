# cagentic.vercel.app

The public page for Cagentic: plain HTML, CSS and JS with no build step, in
keeping with the rest of the repo. It follows the black and white design system
(`design-system/cagentic-gateway/MASTER.md`), with Geist copied from the
gateway's own fonts so the page and the app read as one product. The layout
borrows from anygear.app: one live panel up top, principles, a roadmap, and a
download panel.

## What it does

- **Finds Cagentic on the visitor's computer.** The browser calls
  `GET http://127.0.0.1:8700/api/presence` (then 8701–8704). The gateway answers
  only origins in `gateway.site_origins` (default `https://cagentic.vercel.app`) and
  only with its version and model names. "Open Cagentic" is a plain link to the
  local UI, which authenticates itself; the page never sees the token.
- **Finds Ollama.** `GET 127.0.0.1:11434/api/tags` works only if the visitor
  added this site to `OLLAMA_ORIGINS`; otherwise a no-cors request still proves
  Ollama is running, and the page shows the one-line command to allow it.
- **Plays a recorded demo** of real tool runs (real tool names and labels from
  `tool_labels.py`), labelled as recorded. With a readable Ollama the visitor can
  also chat with their own model, labelled as plain chat without tools.

- **Offers the desktop app** from the latest GitHub Release
  (`api.github.com/repos/Darthness2/Cagentic/releases/latest`), picking the file
  for the visitor's system by name pattern, with help for the SmartScreen warning
  an unsigned installer gets. Before the first release it says so and points at
  `python run.py --desktop`.

The only outside request is that one to GitHub. No analytics, no cookies.

## Browsers

| Browser | Reaching localhost from an https page |
|---|---|
| Chrome, Edge | Works. One "local network access" prompt per site. Fetches pass `targetAddressSpace: "loopback"`. |
| Firefox | Recent versions ask a similar question. Not tested here. |
| Safari | May block silently. The page then says "nothing found" and keeps the plain localhost link. |

The page only checks without a click when the permission is already granted, so
a first-time visitor never gets a prompt they didn't ask for.

## Run it locally

```bash
python -m http.server 4173 -d site
```

A page on `localhost` counts as local, so the gateway answers it without any
allowlist entry.

## Hosting

Static files only, served by Vercel at `https://cagentic.vercel.app` (project
`cagentic`, root directory `./`, preset Other, no build step). The repo-root
`vercel.json` points Vercel at `site/` and sets the headers; it lives at the root
because Vercel's importer wouldn't offer `site` as a root directory. A custom domain can come later: add it in Vercel and
to `DEFAULT_SITE_ORIGINS` in `cagentic/gateway.py`. If the site lives on
another origin (a preview URL), add it to `gateway.site_origins` in
`~/.config/cagentic/config.json`. Exact `https://` origins only.
