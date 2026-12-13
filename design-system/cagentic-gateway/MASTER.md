# Cagentic product design system

This is the shared visual contract for the web gateway, CLI, browser extension,
and desktop app. The shipped gateway palette is the source of truth. Page-specific
guidance in `pages/` may refine layout, but it must not replace these brand, color,
typography, state, or accessibility rules.

## Product character

Cagentic is a calm local AI workspace. It should feel capable and precise without
looking like a security console, a game HUD, or a generic purple SaaS dashboard.

- Content first, with quiet product chrome.
- Flat, layered surfaces instead of decorative gradients or glow.
- Black and white. The brand has no hue of its own; green, amber, and red are
  the only colors in the product, and they are reserved for meaning.
- Native to each medium: the web and extension use system UI controls; the CLI
  uses terminal-safe color and compact text structure.
- Light and dark themes are designed together.

## Identity

### Name and mark

- Product name: **Cagentic** (sentence case; never all caps or letter-spaced).
- Mark: the broken ring used by the gateway's `i-mark` symbol, generated for every
  surface by `design-system/brand/make-icons.py`.
- Web and extension surfaces use the same 1.6-1.8px outline SVG.
- The CLI may use the monochrome `✦` text equivalent where SVG is impossible.
- Pair the mark with the wordmark in primary product chrome. Do not put the mark
  in a gradient tile or substitute a letter avatar.

### Icon language

- Use 24px outline icons, 1.6px stroke, round caps and joins.
- Icons inherit `currentColor` and never introduce a second brand color.
- Use semantic symbols or accompanying text for status so color is not the only cue.

## Color

| Role | Dark | Light | Terminal mapping |
|---|---|---|---|
| Background | `#000000` | `#ffffff` | terminal background |
| Stage / deepest surface | `#000000` | `#ffffff` | terminal background |
| Raised surface (menus, code, dialogs) | `#0a0a0a` | `#fafafa` | default background |
| Elevated tint | `rgba(255,255,255,.045)` | `rgba(0,0,0,.035)` | default background |
| Primary text | `#ededed` | `#171717` | `255` |
| Secondary text | `#a1a1a1` | `#4d4d4d` | `248` |
| Tertiary text | `#8f8f8f` | `#666666` | `245` |
| Border | `#2e2e2e` | `#e5e5e5` | `240` when structural color is needed |
| Accent / focus | `#ededed` | `#171717` | bold default foreground |
| On accent | `#000000` | `#ffffff` | terminal background |
| Success | `#8ecf95` | `#2f7d43` | `114` |
| Warning | `#d9c069` | `#8a6d10` | `179` |
| Error | `#d98a87` | `#b03a35` | `174` |

Rules:

- The accent is the text color. Emphasis comes from contrast and weight: the
  primary action in a view is a solid white button on black (black on white in
  the light theme); everything else is an outline or plain text.
- Pure `#000000` and `#ffffff` for the page, not tinted near-blacks. Surfaces step
  up in neutral grey only.
- No hue is decorative. Do not reintroduce a brand blue, and do not tint greys.
- Links inside a reply are underlined, because color no longer sets them apart.
- Do not use gradients for brand marks, buttons, panels, or backgrounds.
- Status colors always accompany a label, icon, or symbol.

## Typography

One family in two cuts. In a black and white identity the type is most of what there is to
see, and two near-identical sans faces side by side read as a mistake rather than a system.

- UI and reading (`--ui`, `--reading`): **Geist**. Chrome and conversation alike. The two
  tokens stay separate so the conversation can be retuned without touching the chrome.
- Code (`--code`): **Geist Mono**. Code blocks, command output, payloads.

The faces are bundled and served from the gateway itself (`/fonts/*.woff2`) rather than fetched
from a CDN — the gateway is local, and a page that needs the internet to look right is not.
They are static weights copied from the `geist` npm package (SIL Open Font License; the licence
sits beside them as `OFL.txt`), identical in `cagentic/gateway_assets/fonts` and
`extension/fonts`.

Static weights rather than one variable file per family: a browser only fetches a `@font-face`
source when a glyph actually needs it, so seven small files cost less than two large ones.

- Reading copy is 16px at a 1.5 line height, with a maximum 72ch measure.
- Code is 14px.
- Product chrome uses 12/13/16/20/22/28px roles. Avoid text below 12px.
- Headings tighten as they grow: about -0.02em at 20px and up.
- Use weight and spacing for hierarchy. Avoid uppercase transforms, decorative
  letter spacing, text shadows, and overly bold body copy.
- CLI headings keep the caller's sentence case and use indentation plus color for
  hierarchy rather than all-caps labels.

## Layout tokens

- Spacing: 4, 8, 12, 16, 24, 32, 48px.
- Radii: 8px controls, 12px cards, 16px sheets, pill only for true pills.
- Icon controls: at least 44x44px on touch layouts; at least 36x36px in compact
  desktop extension chrome.
- Borders separate adjacent regions. Shadows are reserved for floating layers.
- Motion: 120ms for local feedback, 240ms for disclosure/sheet movement, using a
  calm ease-out curve. Respect reduced motion everywhere.

## Cross-surface mapping

### Web gateway

- This is the fullest expression of the system: persistent chat navigation,
  content-first conversation, one live composer, and dual themes.
- Keep the reading column at 72ch and avoid dashboard density.

### Browser extension

- The popup is a compact connection and permission surface, not a miniature
  analytics dashboard.
- The side panel shell uses the same mark, stage colors, type hierarchy, and
  control treatment as the gateway inside its frame.
- Assistant activity injected into a page uses the gateway's dark-theme accent.

### CLI

- Preserve terminal conventions and redirected-output safety.
- Use the spark wordmark, bold-foreground brand markers, neutral text, and the same semantic
  success/warning/error palette.
- No boxes around ordinary conversation. Use short rules, indentation, and a
  stable marker vocabulary (`●`, `·`, `→`, `✓`, `×`, `!`).

## Interaction and accessibility

- Every interactive element has native semantics, a visible focus state, and a
  descriptive accessible name.
- Labels are real `<label for>` relationships.
- Visual and keyboard order match.
- Disabled and loading states are explicit and prevent duplicate actions.
- Minimum contrast: 4.5:1 for normal text and 3:1 for large text/UI graphics.
- Never communicate success, warning, or failure by color alone.
- Reduced-motion mode removes looping or decorative animation.

## Do not use

- Gradients, glassmorphism, ambient blobs, neon edges, scanlines, or HUD styling.
- Emoji as structural icons.
- Any brand accent color. The palette is black, white, and grey.
- Tiny uppercase metadata or arbitrary radii/spacing.
- Hover transforms that move layout.
- Dark-only extension states or light themes produced by simple color inversion.

## Release checks

- Compare gateway, popup, side panel, and CLI output side by side.
- Verify dark and light web/extension themes independently.
- Verify 320/375px narrow layouts and a desktop gateway viewport.
- Verify keyboard focus, labels, reduced motion, offline/loading/disabled states,
  and no horizontal overflow.
- Run frontend contract tests plus terminal UI tests before shipping.
