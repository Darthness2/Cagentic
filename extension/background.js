// Cagentic Bridge — service worker.
//
// Long-polls the local Cagentic bridge (http://127.0.0.1:<port>/next) for
// commands, runs them with Chrome's APIs, and posts results back. The whole
// channel is localhost-only; Cagentic gates every mutating action behind an
// approval prompt before it ever reaches here.

const DEFAULT_PORT = 8765;
// The brand hue, kept in step with --accent in gateway_assets/app.css.
const CAG_ACCENT = "#ededed";   // the gateway's dark-theme accent, for injected dark-page chrome
let looping = false;
let authFailing = false;        // bridge is rejecting our token (403)
let cagGroupId = null;          // id of the "Cagentic" tab group
const glowTimers = new Map();   // tabId -> timeoutHandle for hide-soon

// MV3 re-entrancy guard. The `looping` flag alone is not enough: when the
// service worker is killed and respawned (which Chrome does aggressively) a
// command that was mid-flight can be re-delivered or replayed. We dedupe by
// command id so a given command is dispatched at most once per SW lifetime.
const seenCommandIds = new Set();

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}

async function getPort() {
  const { port } = await chrome.storage.local.get("port");
  return port || DEFAULT_PORT;
}

// The shared secret printed by Cagentic and pasted into the popup. The bridge
// requires it on /next, /result and /status and replies 403 otherwise, so the
// command channel is locked to whoever holds this token (not just localhost).
async function getToken() {
  const { token } = await chrome.storage.local.get("token");
  return token || "";
}

// ---- the poll loop --------------------------------------------------------

async function pollLoop() {
  if (looping) return;
  looping = true;
  try {
    while (true) {
      const port = await getPort();
      const token = await getToken();
      if (!token) {
        // Not paired yet: nothing we send would be accepted (403). Wait for the
        // user to paste the token into the popup rather than hammering /next.
        await sleep(3000);
        continue;
      }
      let command = null;
      try {
        const res = await fetch(`http://127.0.0.1:${port}/next`, {
          method: "GET",
          headers: { "X-Cagentic-Token": token },
        });
        if (res.ok) {
          command = (await res.json()).command;
          authFailing = false;
        } else {
          // An authenticated /next is held open by the bridge for ~25s, and
          // that is the ONLY thing pacing this loop. A rejected one returns
          // immediately, so without a backoff we spin as fast as fetch allows
          // and the bridge logs a rejection for every attempt — a stale token
          // turns into an endless "rejected bridge request" stream in the
          // user's terminal. 403 needs the user to re-paste the token (the
          // popup says so), so warn once rather than on every retry; the wait
          // stays short enough that re-pairing takes effect promptly.
          if (res.status === 403 && !authFailing) {
            authFailing = true;
            console.warn(
              "Cagentic: bridge rejected our token (403) — re-pair in the popup."
            );
          }
          await sleep(res.status === 403 ? 10000 : 3000);
          continue;
        }
      } catch (e) {
        console.warn("Cagentic: /next poll failed", e);
        await sleep(3000);
        continue;
      }
      if (command) {
        // Dedupe: a command id is only ever dispatched once, even if the SW
        // restarts and the bridge re-offers it (MV3 re-entrancy protection).
        if (command.id != null && seenCommandIds.has(command.id)) {
          continue;
        }
        if (command.id != null) {
          seenCommandIds.add(command.id);
          // Keep the set from growing unbounded over a long-lived SW.
          if (seenCommandIds.size > 500) {
            const first = seenCommandIds.values().next().value;
            seenCommandIds.delete(first);
          }
        }
        let ok = true;
        let result;
        try {
          result = await dispatch(command.action, command.params || {}, command.sites);
        } catch (e) {
          ok = false;
          result = String((e && e.message) || e);
        }
        await postResult(port, token, command.id, ok, result);
      }
    }
  } finally {
    looping = false;
  }
}

async function postResult(port, token, id, ok, result) {
  try {
    await fetch(`http://127.0.0.1:${port}/result`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Cagentic-Token": token,
      },
      body: JSON.stringify({ id, ok, result }),
    });
  } catch (e) {
    // The agent will time out gracefully, but surface it so failures aren't
    // silently swallowed during debugging.
    console.warn("Cagentic: failed to POST /result", e);
  }
}

// ---- command dispatch -----------------------------------------------------

const PER_TAB_ACTIONS = new Set([
  "read", "navigate", "click", "fill", "scroll", "eval", "close",
  "screenshot", "click_at", "links",
]);

// SSRF guard for the `download` action. Returns a reason string if the URL must
// NOT be fetched (private/loopback/link-local/reserved host, non-http(s)
// scheme, or unparseable), or null if it's allowed.
function isBlockedDownloadUrl(rawUrl) {
  let u;
  try {
    u = new URL(rawUrl);
  } catch (e) {
    return "invalid URL";
  }
  if (u.protocol !== "http:" && u.protocol !== "https:") {
    return `blocked scheme: ${u.protocol}`;
  }
  // hostname has surrounding brackets stripped for IPv6 by the URL parser.
  const host = (u.hostname || "").toLowerCase();
  if (!host) return "missing host";

  // Named loopback.
  if (host === "localhost" || host.endsWith(".localhost")) {
    return "blocked host: localhost";
  }

  // IPv6 (including IPv4-mapped) — block loopback, link-local and ULA.
  if (host.includes(":")) {
    if (host === "::1" || host === "::") return "blocked IPv6 loopback";
    if (host.startsWith("fe80")) return "blocked IPv6 link-local";       // fe80::/10
    if (host.startsWith("fc") || host.startsWith("fd")) return "blocked IPv6 ULA"; // fc00::/7
    // IPv4-mapped (::ffff:a.b.c.d) — extract and fall through to IPv4 checks.
    const mapped = host.match(/(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})$/);
    if (mapped) {
      const mr = blockedIPv4(mapped[1]);
      if (mr) return mr;
    }
    return null;
  }

  // IPv4 literal.
  if (/^\d{1,3}(\.\d{1,3}){3}$/.test(host)) {
    return blockedIPv4(host);
  }

  // A hostname (DNS name). We can't fully resolve it here, but block the
  // obvious "0" / numeric edge cases handled above; otherwise allow public DNS.
  return null;
}

function blockedIPv4(ip) {
  const parts = ip.split(".").map((n) => parseInt(n, 10));
  if (parts.length !== 4 || parts.some((n) => Number.isNaN(n) || n < 0 || n > 255)) {
    return "invalid IPv4";
  }
  const [a, b] = parts;
  if (a === 127) return "blocked loopback (127.0.0.0/8)";
  if (a === 10) return "blocked private (10.0.0.0/8)";
  if (a === 172 && b >= 16 && b <= 31) return "blocked private (172.16.0.0/12)";
  if (a === 192 && b === 168) return "blocked private (192.168.0.0/16)";
  if (a === 169 && b === 254) return "blocked link-local (169.254.0.0/16)";
  if (a === 0) return "blocked reserved (0.0.0.0/8)";
  if (a >= 224) return "blocked reserved (multicast/reserved)";
  return null;
}

// Per-site permissions, evaluated here because only the extension knows which
// URL the *current* tab is on. The bridge enforces the same rules for actions
// that name a URL up front (open/navigate/download); this covers the rest.
// Deny always wins; a non-empty allow list makes it an allow-list.
function hostAllowed(url, rules) {
  const allow = (rules && rules.allow) || [];
  const deny = (rules && rules.deny) || [];
  if (!allow.length && !deny.length) return null;
  let host = "";
  try {
    host = new URL(url).hostname.toLowerCase();
  } catch (e) {
    return "the page URL could not be parsed";
  }
  const hit = (pats) =>
    pats.find((pat) => {
      const pt = String(pat || "").toLowerCase();
      if (!pt) return false;
      // A bare domain also covers its subdomains, and '*' globs are honoured.
      if (host === pt || host.endsWith("." + pt)) return true;
      if (pt.includes("*")) {
        const rx = new RegExp(
          "^" + pt.split("*").map((x) => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join(".*") + "$"
        );
        return rx.test(host);
      }
      return false;
    });
  const blocked = hit(deny);
  if (blocked) return host + " is blocked by site rule '" + blocked + "'";
  if (allow.length && !hit(allow)) return host + " is not in the allowed-sites list";
  return null;
}

async function dispatch(action, p, sites) {
  // Resolve the target tab up-front so we can apply the accent glow and the
  // "Cagentic" tab group around the actual work.
  let tabId = null;
  if (PER_TAB_ACTIONS.has(action)) {
    tabId = await resolveTab(p.tab_id);
    // Check BEFORE the glow/group side effects, so a blocked action leaves no
    // trace on a page the assistant was never allowed to touch.
    if (action !== "navigate") {
      const tab = await chrome.tabs.get(tabId);
      const why = hostAllowed(tab.url || "", sites);
      if (why) return { ok: false, error: "blocked: " + why };
    }
  }

  if (tabId != null) {
    ensureGroup(tabId).catch((e) => console.debug("Cagentic: ensureGroup", e));
    glowOn(tabId).catch((e) => console.debug("Cagentic: glowOn", e));
  }

  try {
    switch (action) {
      case "tabs": {
        const tabs = await chrome.tabs.query({});
        return tabs.map((t) => ({
          id: t.id, title: t.title, url: t.url, active: t.active,
        }));
      }
      case "open": {
        const tab = await chrome.tabs.create({
          url: p.url, active: p.active !== false,
        });
        ensureGroup(tab.id).catch((e) => console.debug("Cagentic: ensureGroup", e));
        // Give the new tab a moment to load before we paint on it.
        setTimeout(() => {
          glowOn(tab.id).catch((e) => console.debug("Cagentic: glowOn", e));
          glowOffSoon(tab.id);
        }, 350);
        return { id: tab.id, url: tab.url };
      }
      case "navigate": {
        const tab = await chrome.tabs.update(tabId, { url: p.url });
        // Wait for the page to start, then re-glow (the previous DOM is gone).
        setTimeout(() => {
          glowOn(tabId).catch((e) => console.debug("Cagentic: glowOn", e));
          glowOffSoon(tabId);
        }, 600);
        return { id: tab.id, url: p.url };
      }
      case "close": {
        await chrome.tabs.remove(tabId);
        return { closed: tabId };
      }
      case "read": {
        const [{ result }] = await chrome.scripting.executeScript({
          target: { tabId },
          func: () => ({
            title: document.title,
            url: location.href,
            text: document.body ? document.body.innerText : "",
          }),
        });
        return result;
      }
      case "click": {
        const [{ result }] = await chrome.scripting.executeScript({
          target: { tabId },
          func: clickInPage,
          args: [p.selector || null, p.text || null],
        });
        return result;
      }
      case "fill": {
        const [{ result }] = await chrome.scripting.executeScript({
          target: { tabId },
          func: fillInPage,
          args: [p.selector, p.value == null ? "" : String(p.value)],
        });
        return result;
      }
      case "eval": {
        // Trust model: this runs ARBITRARY JavaScript in the page's MAIN world.
        // It is only reachable for commands handed back by /next, which the
        // bridge serves only to clients presenting the valid shared token (see
        // getToken / X-Cagentic-Token). An unauthenticated/cross-origin caller
        // cannot reach this path. The MAIN world is used so the PAGE's CSP
        // applies (most pages allow eval) rather than the extension's strict
        // no-unsafe-eval CSP.
        const [{ result }] = await chrome.scripting.executeScript({
          target: { tabId },
          world: "MAIN",
          func: (code) => {
            try {
              // eslint-disable-next-line no-eval
              return { ok: true, value: String(eval(code)) };
            } catch (e) {
              return { ok: false, error: String((e && e.message) || e) };
            }
          },
          args: [p.code],
        });
        return result;
      }
      case "scroll": {
        const [{ result }] = await chrome.scripting.executeScript({
          target: { tabId },
          func: scrollInPage,
          args: [p.to || null,
                 p.y == null ? null : Number(p.y),
                 p.selector || null],
        });
        return result;
      }
      case "screenshot": {
        // captureVisibleTab grabs the active tab in the focused window —
        // good enough since the model just told us which tab to act on.
        const dataUrl = await chrome.tabs.captureVisibleTab(null, {
          format: "png",
        });
        // Strip "data:image/png;base64," prefix → raw base64 for Ollama.
        const base64 = dataUrl.replace(/^data:image\/[a-z]+;base64,/, "");
        // Also report the viewport size so the model knows the coord space.
        const [{ result: size }] = await chrome.scripting.executeScript({
          target: { tabId },
          func: () => ({ w: window.innerWidth, h: window.innerHeight }),
        });
        return { format: "png", data: base64, width: size.w, height: size.h };
      }
      case "click_at": {
        const [{ result }] = await chrome.scripting.executeScript({
          target: { tabId },
          func: clickAtPoint,
          args: [Number(p.x), Number(p.y)],
        });
        return result;
      }
      case "links": {
        const [{ result }] = await chrome.scripting.executeScript({
          target: { tabId },
          func: harvestLinks,
        });
        return result;
      }
      case "download": {
        // Fetch a URL and return its bytes. This is a powerful primitive, so it
        // is hardened against being turned into a credentialed SSRF /
        // exfiltration tool:
        //   * The target host is checked against private/loopback/link-local/
        //     reserved ranges BEFORE any network request is made.
        //   * Cookies are NOT sent by default (credentials:"omit"). Sending the
        //     user's session cookies is opt-in via p.credentials === true, and
        //     even then only to public hosts that passed the block-list.
        // The existing 25 MB size cap is preserved.
        try {
          const blocked = isBlockedDownloadUrl(p.url);
          if (blocked) return { ok: false, error: blocked };

          // Default to omitting cookies; only include when explicitly requested.
          const credentials = p.credentials === true ? "include" : "omit";
          const r = await fetch(p.url, {
            credentials,
            redirect: "follow",
          });
          // A redirect could land us on a private host; re-check the final URL.
          const finalBlocked = isBlockedDownloadUrl(r.url);
          if (finalBlocked) {
            return { ok: false, error: `redirected to ${finalBlocked}` };
          }
          if (!r.ok) return { ok: false, error: `HTTP ${r.status}` };
          const buf = await r.arrayBuffer();
          const MAX = 25 * 1024 * 1024;     // 25 MB
          if (buf.byteLength > MAX) {
            return { ok: false, error:
              `file is ${(buf.byteLength/1e6).toFixed(1)} MB — too large (cap ${MAX/1e6} MB)` };
          }
          const bytes = new Uint8Array(buf);
          let s = "";
          const CHUNK = 0x8000;
          for (let i = 0; i < bytes.length; i += CHUNK) {
            s += String.fromCharCode.apply(null, bytes.subarray(i, i + CHUNK));
          }
          return {
            ok: true,
            url: r.url,
            contentType: r.headers.get("content-type") || "",
            size: bytes.length,
            data: btoa(s),
          };
        } catch (e) {
          console.warn("Cagentic: download failed", e);
          return { ok: false, error: String((e && e.message) || e) };
        }
      }
      default:
        throw new Error("unknown action: " + action);
    }
  } finally {
    if (tabId != null) glowOffSoon(tabId);
  }
}

async function resolveTab(tabId) {
  if (tabId) return tabId;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (!tab) throw new Error("no active tab");
  return tab.id;
}

// ---- "Cagentic" tab group -------------------------------------------------

async function ensureGroup(tabId) {
  if (!chrome.tabGroups) return;       // older Chrome, incognito, etc.
  try {
    // Verify the saved group still exists; Chrome forgets it across restarts.
    if (cagGroupId != null) {
      try { await chrome.tabGroups.get(cagGroupId); }
      catch (e) { console.debug("Cagentic: cached tab group gone", e); cagGroupId = null; }
    }
    if (cagGroupId == null) {
      cagGroupId = await chrome.tabs.group({ tabIds: [tabId] });
      await chrome.tabGroups.update(cagGroupId, {
        title: "Cagentic", color: "grey",
      });
      return;
    }
    // Add the tab only if it isn't already in the group — avoids fighting
    // a user who has moved it out.
    const t = await chrome.tabs.get(tabId);
    if (t.groupId !== cagGroupId) {
      await chrome.tabs.group({ tabIds: [tabId], groupId: cagGroupId });
    }
  } catch (e) {
    // tabGroups not allowed on this tab (chrome://, devtools, incognito).
    console.debug("Cagentic: ensureGroup skipped", e);
  }
}

// ---- accent "AI is working" glow -----------------------------------------

async function glowOn(tabId) {
  // Cancel any pending hide so a fresh action keeps the glow continuous.
  const prev = glowTimers.get(tabId);
  if (prev) { clearTimeout(prev); glowTimers.delete(tabId); }
  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      func: showCagGlow,
      args: [CAG_ACCENT],
    });
  } catch (e) {
    // chrome:// page, detached, or restricted — glow is cosmetic only.
    console.debug("Cagentic: glowOn skipped", e);
  }
}

function glowOffSoon(tabId) {
  const prev = glowTimers.get(tabId);
  if (prev) clearTimeout(prev);
  const t = setTimeout(async () => {
    glowTimers.delete(tabId);
    try {
      await chrome.scripting.executeScript({
        target: { tabId },
        func: hideCagGlow,
      });
    } catch (e) {
      // tab gone or restricted — glow is cosmetic only.
      console.debug("Cagentic: glowOff skipped", e);
    }
  }, 900);
  glowTimers.set(tabId, t);
}

// ---- injected page functions (must be self-contained) ---------------------

function showCagGlow(accent) {
  if (document.getElementById("__cag-glow")) return;
  const style = document.createElement("style");
  style.id = "__cag-glow-style";
  style.textContent = `
    @keyframes __cagGlowPulse {
      0%, 100% { box-shadow: inset 0 0 0 3px ${accent}cc,
                             inset 0 0 36px 4px ${accent}55; }
      50%      { box-shadow: inset 0 0 0 3px ${accent},
                             inset 0 0 56px 9px ${accent}88; }
    }
    #__cag-glow {
      position: fixed; inset: 0; pointer-events: none;
      z-index: 2147483647;
      animation: __cagGlowPulse 1.6s ease-in-out infinite;
    }
    @media (prefers-reduced-motion: reduce) {
      #__cag-glow { animation: none; box-shadow: inset 0 0 0 3px ${accent}cc; }
    }
  `;
  document.head.appendChild(style);
  const div = document.createElement("div");
  div.id = "__cag-glow";
  document.documentElement.appendChild(div);
}

function hideCagGlow() {
  const a = document.getElementById("__cag-glow");
  const b = document.getElementById("__cag-glow-style");
  if (a) a.remove();
  if (b) b.remove();
}

// Cursor helpers are inlined inside each action below — Chrome serializes
// the `func` source, so anything the action references has to be defined
// in the same function body.

async function clickInPage(selector, text) {
  // Cursor helpers — inlined so the serialized function is self-contained.
  function ensureCagCursor() {
    if (document.getElementById("__cag-cursor")) return;
    const s = document.createElement("style");
    s.id = "__cag-cursor-style";
    s.textContent =
      "#__cag-cursor{position:fixed;width:26px;height:26px;pointer-events:none;" +
      "z-index:2147483647;background:radial-gradient(circle,rgba(199,155,216,1) 0 30%," +
      "rgba(199,155,216,.45) 55%,transparent 72%);border-radius:50%;opacity:0;" +
      "left:50vw;top:50vh;transform:translate(-50%,-50%);" +
      "transition:left .36s cubic-bezier(.4,0,.2,1),top .36s cubic-bezier(.4,0,.2,1)," +
      "opacity .2s,transform .18s}" +
      "#__cag-cursor.on{opacity:1}" +
      "#__cag-cursor.click{transform:translate(-50%,-50%) scale(1.65);" +
      "background:radial-gradient(circle,rgba(226,193,237,1) 0 38%," +
      "rgba(199,155,216,.55) 60%,transparent 75%)}" +
      "@media(prefers-reduced-motion:reduce){#__cag-cursor{transition:opacity .12s!important}}";
    document.head.appendChild(s);
    const c = document.createElement("div");
    c.id = "__cag-cursor";
    document.documentElement.appendChild(c);
  }
  function cagCursorTo(x, y) {
    ensureCagCursor();
    const c = document.getElementById("__cag-cursor");
    c.style.left = x + "px";
    c.style.top = y + "px";
    c.classList.add("on");
    return new Promise((r) => setTimeout(r, 380));
  }
  function cagCursorClick() {
    const c = document.getElementById("__cag-cursor");
    if (!c) return;
    c.classList.add("click");
    setTimeout(() => c.classList.remove("click"), 280);
  }

  let el = null;
  if (selector) el = document.querySelector(selector);
  if (!el && text) {
    const want = text.toLowerCase();
    const candidates = Array.from(document.querySelectorAll(
      "a, button, input[type=submit], input[type=button], [role=button], [onclick]"
    ));
    el = candidates.find((e) =>
      ((e.innerText || e.value || "").toLowerCase()).includes(want));
  }
  if (!el) return { ok: false, error: "no matching element" };

  el.scrollIntoView({ block: "center" });
  await new Promise((r) => setTimeout(r, 90));
  const r = el.getBoundingClientRect();
  await cagCursorTo(r.left + r.width / 2, r.top + r.height / 2);
  cagCursorClick();
  await new Promise((r) => setTimeout(r, 170));
  el.click();
  return {
    ok: true,
    clicked: el.tagName.toLowerCase() + (el.id ? "#" + el.id : ""),
  };
}

async function fillInPage(selector, value) {
  function ensureCagCursor() {
    if (document.getElementById("__cag-cursor")) return;
    const s = document.createElement("style");
    s.id = "__cag-cursor-style";
    s.textContent =
      "#__cag-cursor{position:fixed;width:26px;height:26px;pointer-events:none;" +
      "z-index:2147483647;background:radial-gradient(circle,rgba(199,155,216,1) 0 30%," +
      "rgba(199,155,216,.45) 55%,transparent 72%);border-radius:50%;opacity:0;" +
      "left:50vw;top:50vh;transform:translate(-50%,-50%);" +
      "transition:left .36s cubic-bezier(.4,0,.2,1),top .36s cubic-bezier(.4,0,.2,1)," +
      "opacity .2s,transform .18s}" +
      "#__cag-cursor.on{opacity:1}" +
      "@media(prefers-reduced-motion:reduce){#__cag-cursor{transition:opacity .12s!important}}";
    document.head.appendChild(s);
    const c = document.createElement("div");
    c.id = "__cag-cursor";
    document.documentElement.appendChild(c);
  }
  function cagCursorTo(x, y) {
    ensureCagCursor();
    const c = document.getElementById("__cag-cursor");
    c.style.left = x + "px";
    c.style.top = y + "px";
    c.classList.add("on");
    return new Promise((r) => setTimeout(r, 380));
  }

  const el = document.querySelector(selector);
  if (!el) return { ok: false, error: "no field matching: " + selector };

  // Never type into a credential or payment field. The assistant has no
  // business filling these even when asked: if the value came from the model
  // it is fabricated, and if it came from the page it is being exfiltrated.
  // Refuse at the point of contact rather than trusting every caller upstream.
  const type = String(el.type || "").toLowerCase();
  const auto = String(el.getAttribute("autocomplete") || "").toLowerCase();
  const name = (String(el.name || "") + " " + String(el.id || "")).toLowerCase();
  const SENSITIVE_AUTOCOMPLETE = [
    "current-password", "new-password", "one-time-code",
    "cc-number", "cc-csc", "cc-exp", "cc-name",
  ];
  const SENSITIVE_NAME = /pass(word|wd)|passcode|\bpin\b|\botp\b|\bcvv\b|\bcvc\b|card.?number|ssn|social.?security|secret|api.?key|token/;
  if (
    type === "password" ||
    SENSITIVE_AUTOCOMPLETE.includes(auto) ||
    SENSITIVE_NAME.test(name)
  ) {
    return {
      ok: false,
      error:
        "refused: '" + selector + "' looks like a password, one-time code or " +
        "payment field. Cagentic never fills credentials — ask the user to type it.",
    };
  }

  el.scrollIntoView({ block: "center" });
  await new Promise((r) => setTimeout(r, 90));
  const r = el.getBoundingClientRect();
  await cagCursorTo(r.left + r.width / 2, r.top + r.height / 2);
  el.focus();
  if ("value" in el) el.value = value;
  else el.textContent = value;
  el.dispatchEvent(new Event("input", { bubbles: true }));
  el.dispatchEvent(new Event("change", { bubbles: true }));
  return { ok: true, filled: selector };
}

async function clickAtPoint(x, y) {
  // Inline cursor helpers (Chrome serializes func source).
  function ensureCagCursor() {
    if (document.getElementById("__cag-cursor")) return;
    const s = document.createElement("style");
    s.id = "__cag-cursor-style";
    s.textContent =
      "#__cag-cursor{position:fixed;width:26px;height:26px;pointer-events:none;" +
      "z-index:2147483647;background:radial-gradient(circle,rgba(199,155,216,1) 0 30%," +
      "rgba(199,155,216,.45) 55%,transparent 72%);border-radius:50%;opacity:0;" +
      "left:50vw;top:50vh;transform:translate(-50%,-50%);" +
      "transition:left .36s cubic-bezier(.4,0,.2,1),top .36s cubic-bezier(.4,0,.2,1)," +
      "opacity .2s,transform .18s}" +
      "#__cag-cursor.on{opacity:1}" +
      "#__cag-cursor.click{transform:translate(-50%,-50%) scale(1.65);" +
      "background:radial-gradient(circle,rgba(226,193,237,1) 0 38%," +
      "rgba(199,155,216,.55) 60%,transparent 75%)}" +
      "@media(prefers-reduced-motion:reduce){#__cag-cursor{transition:opacity .12s!important}}";
    document.head.appendChild(s);
    const c = document.createElement("div");
    c.id = "__cag-cursor";
    document.documentElement.appendChild(c);
  }
  function cagCursorTo(cx, cy) {
    ensureCagCursor();
    const c = document.getElementById("__cag-cursor");
    c.style.left = cx + "px";
    c.style.top = cy + "px";
    c.classList.add("on");
    return new Promise((r) => setTimeout(r, 380));
  }
  function cagCursorClick() {
    const c = document.getElementById("__cag-cursor");
    if (!c) return;
    c.classList.add("click");
    setTimeout(() => c.classList.remove("click"), 280);
  }

  const el = document.elementFromPoint(x, y);
  if (!el) return { ok: false, error: `no element at (${x}, ${y})` };

  await cagCursorTo(x, y);
  cagCursorClick();
  await new Promise((r) => setTimeout(r, 170));

  // Full mouse-event sequence so frameworks (React, Vue) react properly,
  // not just the bare .click() — some apps only listen for mousedown/up.
  const opts = {
    bubbles: true, cancelable: true, composed: true,
    clientX: x, clientY: y, button: 0, view: window,
  };
  el.dispatchEvent(new MouseEvent("mousedown", opts));
  el.dispatchEvent(new MouseEvent("mouseup", opts));
  el.dispatchEvent(new MouseEvent("click", opts));

  return {
    ok: true,
    clicked: el.tagName.toLowerCase() + (el.id ? "#" + el.id : ""),
    at: { x, y },
  };
}

function harvestLinks() {
  // Pull every clickable thing on the page with the bits a model needs to
  // pick the right one — text, href, aria-label, role — without ever
  // touching eval. Works on strict-CSP pages and on the page-internal
  // links that browser_read's innerText doesn't surface (Drive's file
  // list, classroom tiles, etc.).
  const out = [];
  const seen = new Set();
  const sel = 'a[href], [role="link"], [role="button"], button';
  const nodes = document.querySelectorAll(sel);
  for (let i = 0; i < nodes.length && out.length < 250; i++) {
    const el = nodes[i];
    // Skip hidden things.
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    const text = (el.innerText || el.textContent || "").trim().slice(0, 160);
    const href = el.href ||
                 el.getAttribute("data-href") ||
                 el.getAttribute("href") || "";
    const aria = el.getAttribute("aria-label") || "";
    const key = href || (text + "\x00" + aria);
    if (!key || seen.has(key)) continue;
    if (!text && !href && !aria) continue;
    seen.add(key);
    out.push({ text, href, aria });
  }
  return { ok: true, count: out.length, links: out };
}

function scrollInPage(to, y, selector) {
  try {
    if (selector) {
      const el = document.querySelector(selector);
      if (!el) return { ok: false, error: "no element matching: " + selector };
      el.scrollIntoView({ block: "center", behavior: "instant" });
      return { ok: true, scrolled: "into-view", selector };
    }
    if (typeof y === "number") {
      window.scrollTo({ left: 0, top: y, behavior: "instant" });
      return { ok: true, scrolled: y };
    }
    if (to === "top") {
      window.scrollTo({ left: 0, top: 0, behavior: "instant" });
      return { ok: true, scrolled: "top" };
    }
    if (to === "bottom" || to == null) {
      const h = Math.max(
        document.body ? document.body.scrollHeight : 0,
        document.documentElement ? document.documentElement.scrollHeight : 0
      );
      window.scrollTo({ left: 0, top: h, behavior: "instant" });
      return { ok: true, scrolled: "bottom" };
    }
    return { ok: false, error: "unknown scroll target: " + to };
  } catch (e) {
    return { ok: false, error: String((e && e.message) || e) };
  }
}

// ---- keep the loop alive --------------------------------------------------

chrome.runtime.onInstalled.addListener(() => pollLoop());
chrome.runtime.onStartup.addListener(() => pollLoop());
chrome.alarms.create("cagentic-keepalive", { periodInMinutes: 1 });
chrome.alarms.onAlarm.addListener(() => pollLoop());
pollLoop();
