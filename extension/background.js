// Cagentic Bridge — service worker.
//
// Long-polls the local Cagentic bridge (http://127.0.0.1:<port>/next) for
// commands, runs them with Chrome's APIs, and posts results back. The whole
// channel is localhost-only; Cagentic gates every mutating action behind an
// approval prompt before it ever reaches here.

importScripts("connection.js");

const VERSION = chrome.runtime.getManifest().version;
let looping = false;
let busy = 0;                   // commands that are being carried out
const glowTimers = new Map();   // tabId -> timeoutHandle for hide-soon

// A command is carried out once, also when it is offered again: the worker can be ended and
// started again between taking one and answering it.
const seenCommandIds = new Set();

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

// A pause of the loop, which a new key ends: whoever pastes one looks at the popup and waits.
let wake = () => {};
const nap = (ms) => new Promise((done) => {
  const timer = setTimeout(done, ms);
  wake = () => { clearTimeout(timer); done(); };
});

// ---- the poll loop --------------------------------------------------------

async function pollLoop() {
  if (looping) return;
  looping = true;
  try {
    while (true) {
      const to = await connection();
      let answer = null;
      if (to.token) {
        try {
          const res = await askWhoeverIsThere(to, "/next");
          // A wrong key is answered at once, and only the wait here keeps the loop from asking
          // as fast as the computer can. That is what filled the terminal with warnings.
          if (res.status === 403) {
            await nap(10000);
            continue;
          }
          if (res.ok) answer = await res.json();
        } catch (e) {
          // Cagentic isn't running. Not worth a warning: Chrome counts those as errors of the
          // extension and shows a red button for them.
        }
      }
      if (!answer) {
        await nap(3000);
        continue;
      }
      if (answer.extension && answer.extension !== VERSION && !busy) await renew(answer.extension);
      const { command } = answer;
      if (command && !seenCommandIds.has(command.id)) {
        seenCommandIds.add(command.id);
        if (seenCommandIds.size > 500) seenCommandIds.delete(seenCommandIds.values().next().value);
        // Not waited for. The next poll goes out meanwhile, and tells Cagentic that the browser
        // is still there while a slow page loads.
        carryOut(to, command);
      }
    }
  } finally {
    looping = false;
  }
}

// An update of Cagentic has put newer files into this folder. Chrome reads them when the
// extension is loaded anew, which otherwise happens with its next start. Tried once a version, in
// case Chrome has the extension from another folder.
async function renew(version) {
  const { renewed } = await chrome.storage.local.get("renewed");
  if (renewed === version) return;
  await chrome.storage.local.set({ renewed: version });
  chrome.runtime.reload();
}

async function carryOut(to, command) {
  let ok = true;
  let result;
  busy += 1;
  try {
    result = await dispatch(command.action, command.params || {}, command.sites);
  } catch (e) {
    ok = false;
    result = inPlainWords(String((e && e.message) || e));
  }
  busy -= 1;
  try {
    await ask(to, "/result", { id: command.id, ok, result });
  } catch (e) {
    console.debug("Cagentic: nobody took the result", e);
  }
}

// What Chrome says when it refuses, as something the assistant can act on.
function inPlainWords(message) {
  if (/error page/i.test(message)) {
    return "the page didn't open: the address may be wrong, or the site can't be reached";
  }
  if (/cannot access|cannot be scripted|must request permission|activeTab/i.test(message)) {
    return "the browser lets no extension into this page. That goes for its own pages, the " +
      "extension store and files on the computer. Open a web page instead";
  }
  if (/no tab with id/i.test(message)) {
    return "this tab is closed. browser_tabs lists the ones that are open";
  }
  if (/frame .*removed|context was destroyed|frame with id/i.test(message)) {
    return "the page changed just then. Try again";
  }
  return message;
}

// ---- command dispatch -----------------------------------------------------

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
  // The brackets of an IPv6 address are part of the hostname here. They were taken to be gone,
  // so none of the checks below ever matched one.
  const host = u.hostname.toLowerCase().replace(/^\[|\]$/g, "").replace(/\.$/, "");
  if (!host) return "missing host";

  // Named loopback.
  if (host === "localhost" || host.endsWith(".localhost")) {
    return "blocked host: localhost";
  }

  // IPv6 — block loopback, link-local and ULA.
  if (host.includes(":")) {
    if (host === "::1" || host === "::") return "blocked IPv6 loopback";
    if (/^fe[89ab]/.test(host)) return "blocked IPv6 link-local";       // fe80::/10
    if (/^f[cd]/.test(host)) return "blocked IPv6 ULA"; // fc00::/7
    // An IPv4 address in IPv6 clothes, which is always spelled in hex here (::ffff:7f00:1).
    const inside = host.match(/^(?:::ffff:|::|64:ff9b::)([0-9a-f]{1,4}):([0-9a-f]{1,4})$/);
    if (inside) {
      const [high, low] = [parseInt(inside[1], 16), parseInt(inside[2], 16)];
      return blockedIPv4([high >> 8, high & 255, low >> 8, low & 255].join("."));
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

// What is done in a tab: the one named, or else the one the person is looking at.
const IN_A_TAB = {
  navigate, close, read, click, fill, scroll, screenshot, links,
  eval: evaluate,
  click_at: clickAt,
};
const WITHOUT_A_TAB = { tabs: listTabs, open, download };

async function dispatch(action, p, sites) {
  if (WITHOUT_A_TAB[action]) return WITHOUT_A_TAB[action](p);
  if (!IN_A_TAB[action]) throw new Error("unknown action: " + action);
  let tab = await resolveTab(p);
  // Check BEFORE the glow side effect, so a blocked action leaves no
  // trace on a page the assistant was never allowed to touch.
  if (action !== "navigate") {
    const why = hostAllowed(tab.url || "", sites);
    if (why) throw new Error("blocked: " + why);
    // Asked for right after a page was opened, it gave the page before that one.
    if (action !== "close") tab = await loaded(tab.id);
    glowOn(tab.id);
  }
  try {
    const result = await IN_A_TAB[action](tab, p);
    return { tab: tab.id, ...result };
  } finally {
    glowOffSoon(tab.id);
  }
}

// ---- tabs -----------------------------------------------------------------

// Cagentic itself, open in a tab. "This page" is never that one.
const isOwn = (tab) =>
  /^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?\//.test(tab.url || "") &&
  /(^|· )Cagentic$/.test(tab.title || "");

async function lookedAt() {
  const tabs = (await chrome.tabs.query({ windowType: "normal" })).filter((tab) => !isOwn(tab));
  if (!tabs.length) throw new Error("no page is open in the browser. browser_open opens one");
  const here = await chrome.windows.getLastFocused({ windowTypes: ["normal"] }).catch(() => null);
  return (
    tabs.find((tab) => tab.active && here && tab.windowId === here.id) ||
    tabs.reduce((a, b) => ((b.lastAccessed || 0) > (a.lastAccessed || 0) ? b : a))
  );
}

async function resolveTab(p) {
  if (p.tab_id != null) return chrome.tabs.get(Number(p.tab_id));
  // Where the assistant was a moment ago: somebody who looks at another page while it works
  // had its next click land there.
  if (p.last_tab != null) {
    const last = await chrome.tabs.get(p.last_tab).catch(() => null);
    if (last) return last;
  }
  return lookedAt();
}

// The tab once its page is there. After 15 seconds as it is: one stuck picture must not keep the
// text from being read.
async function loaded(tabId) {
  const until = Date.now() + 15000;
  let tab = await chrome.tabs.get(tabId);
  if (tab.discarded) {
    await chrome.tabs.reload(tabId); // put to sleep to save memory
    tab = await chrome.tabs.get(tabId);
  }
  while ((tab.status !== "complete" || tab.pendingUrl) && Date.now() < until) {
    await sleep(100);
    tab = await chrome.tabs.get(tabId);
  }
  return tab;
}

async function opened(tabId) {
  const tab = await loaded(tabId);
  try {
    await inPage(tabId, () => true);
  } catch (e) {
    if (/error page/i.test(e.message)) throw e;
    // A page that lets nobody in is open all the same.
  }
  return { tab: tab.id, url: tab.url, title: tab.title };
}

async function listTabs() {
  const here = await lookedAt().catch(() => null);
  const tabs = await chrome.tabs.query({});
  return tabs.map((t) => ({ id: t.id, title: t.title, url: t.url, active: !!here && t.id === here.id }));
}

async function open(p) {
  const here = await chrome.windows.getLastFocused({ windowTypes: ["normal"] }).catch(() => null);
  // Chrome can run without a window, waiting in the tray.
  const tab = here
    ? await chrome.tabs.create({ url: p.url, active: p.active !== false, windowId: here.id })
    : (await chrome.windows.create({ url: p.url })).tabs[0];
  ensureGroup(tab);
  const result = await opened(tab.id);
  glowOn(tab.id);
  glowOffSoon(tab.id);
  return result;
}

async function navigate(tab, p) {
  await chrome.tabs.update(tab.id, { url: p.url });
  await sleep(50);
  const result = await opened(tab.id);
  glowOn(tab.id);
  return result;
}

async function close(tab) {
  await chrome.tabs.remove(tab.id);
  return { closed: tab.id, title: tab.title };
}

// Only what Cagentic opened goes into the "Cagentic" group. Every tab it read used to be moved
// there, away from where its owner had it, and into another window if the group was in one.
async function ensureGroup(tab) {
  if (!chrome.tabGroups) return;       // older Chrome, incognito, etc.
  try {
    const { windowId } = tab;
    const [group] = await chrome.tabGroups.query({ title: "Cagentic", windowId });
    const groupId = await chrome.tabs.group({
      tabIds: [tab.id],
      ...(group ? { groupId: group.id } : { createProperties: { windowId } }),
    });
    if (!group) await chrome.tabGroups.update(groupId, { title: "Cagentic", color: "grey" });
  } catch (e) {
    console.debug("Cagentic: ensureGroup skipped", e);
  }
}

// ---- in the page ----------------------------------------------------------

// Runs `work` in the page, or in its frames as well, with page.js loaded first. Returns
// [{ frameId, result }]. It doesn't wait for the page to be complete: `loaded` did.
async function run(target, work, args = []) {
  await chrome.scripting.executeScript({ target, files: ["page.js"], injectImmediately: true });
  return chrome.scripting.executeScript({
    target, func: work, injectImmediately: true, args: args.map((arg) => arg ?? null),
  });
}

// A page that shows a message box, or is caught in a loop of its own, never answers.
async function within(limit, answer) {
  let timer;
  const late = new Promise((_, fail) => {
    const message = "the page doesn't answer. It may show a message box, which only the user can close";
    timer = setTimeout(() => fail(new Error(message)), limit);
  });
  try {
    return await Promise.race([answer, late]);
  } finally {
    clearTimeout(timer);
  }
}

async function inPage(tabId, work, args, frameId = 0) {
  const [first] = await within(10000, run({ tabId, frameIds: [frameId] }, work, args));
  return first && first.result;
}

async function inFrames(tabId, work, args) {
  const frames = await within(10000, run({ tabId, allFrames: true }, work, args));
  return frames.filter((frame) => frame.result);
}

async function read(tab) {
  const frames = await inFrames(tab.id, () => cagentic.read());
  const page = (frames.find((frame) => frame.frameId === 0) || frames[0] || {}).result;
  if (!page) throw new Error("there is nothing to read in this tab");
  // What fills a good part of the window belongs to the page: a mail, a course, an embedded
  // document. The small ones are advertisements.
  const inside = frames
    .map((frame) => frame.result)
    .filter((result) => result !== page && result.area > page.area / 4)
    .map(({ url, html }) => ({ url, html }));
  return { title: page.title, url: page.url, kind: page.kind, html: page.html, frames: inside.slice(0, 5) };
}

async function readForPanel(tabId) {
  const tab = await loaded(tabId);
  const [{ result: selection }] = await within(10000, chrome.scripting.executeScript({
    target: { tabId }, func: () => String(getSelection()), injectImmediately: true,
  }));
  const page = await read(tab);
  if (/pdf/.test(page.kind)) throw new Error("PDF");
  return { ...page, selection };
}

// The same for somebody who looks at it, who has no browser_open.
function whyNot(message) {
  if (message === "PDF") return "The browser gives no extension the text of a PDF. Download it, and add the file with the paperclip.";
  if (/cannot access|cannot be scripted|must request permission|activeTab/i.test(message)) {
    return "The browser lets no extension read this page.";
  }
  return "This page could not be read. Try again.";
}

// Asks every frame, and returns the one that has it. What the page itself has comes first.
async function find(tab, work, args, missing) {
  const frames = await inFrames(tab.id, work, args);
  frames.sort((a, b) => b.result.score - a.result.score || a.frameId - b.frameId);
  if (frames.length && frames[0].result.score) return frames[0];
  const there = [...new Set(frames.flatMap((frame) => frame.result.there || []))].slice(0, 30);
  throw new Error(`${missing}. ${there.length ? "What there is: " + there.join(" · ") : "There is nothing of the kind"}`);
}

// A click may load another page, or open one in a new tab. Waits for it, and says where one is.
// `act` returns what it did and in which frame.
async function andThen(tab, act) {
  const made = [];
  const note = (fresh) => { if (fresh.openerTabId === tab.id) made.push(fresh.id); };
  chrome.tabs.onCreated.addListener(note);
  try {
    const { frame, ...done } = await act();
    if (done.ok === false) return done;
    await sleep(500);
    if (!made.length) {
      const url = await within(1000, inPage(tab.id, () => cagentic.newTab(), [], frame)).catch(() => "");
      if (url) made.push((await chrome.tabs.create({ url, openerTabId: tab.id })).id);
    }
    try {
      const now = await loaded(made[0] ?? tab.id);
      return { ...done, tab: now.id, url: now.url, title: now.title, new_tab: made.length > 0 };
    } catch (e) {
      return { ...done, tab: null }; // it was the button that closes the window
    }
  } finally {
    chrome.tabs.onCreated.removeListener(note);
  }
}

async function click(tab, p) {
  const { frameId, result } = await find(
    tab, (selector, text) => cagentic.findToClick(selector, text), [p.selector, p.text],
    p.selector ? `nothing on this page matches ${p.selector}` : `there is no "${p.text}" to click on this page`
  );
  return andThen(tab, async () => {
    const done = await inPage(tab.id, () => cagentic.click(), [], frameId);
    return { ...done, same: result.same, frame: frameId };
  });
}

async function clickAt(tab, p) {
  return andThen(tab, async () => {
    let [x, y, frame] = [Number(p.x), Number(p.y), 0];
    for (let depth = 0; depth < 5; depth++) {
      const done = await inPage(tab.id, (a, b) => cagentic.clickAt(a, b), [x, y], frame);
      if (!done.inside) return { ...done, frame };
      frame = await frameLike(tab, done.inside, frame);
      if (!frame) break;
      ({ x, y } = done); // counted from that frame's own corner
    }
    return { ok: false, error: "that place is in a frame that can't be reached" };
  });
}

// The frame an element shows. Chrome doesn't say which one it is, so it goes by size and address.
async function frameLike(tab, { src, width, height }, outer) {
  const frames = await inFrames(tab.id, () => ({ url: location.href, ...cagentic.size() }));
  const alike = frames.filter(({ frameId, result }) =>
    frameId && frameId !== outer &&
    Math.abs(result.width - width) < 3 && Math.abs(result.height - height) < 3
  );
  return (alike.find(({ result }) => result.url === src) || alike[0] || {}).frameId;
}

async function fill(tab, p) {
  const { frameId } = await find(
    tab, (which) => cagentic.findToFill(which), [p.selector], `there is no field "${p.selector}" on this page`
  );
  const type = async () => ({
    ...(await inPage(
      tab.id, (value, submit) => cagentic.fill(value, submit), [String(p.value ?? ""), !!p.submit], frameId
    )),
    frame: frameId,
  });
  return p.submit ? andThen(tab, type) : type();
}

function scroll(tab, p) {
  return inPage(tab.id, (to, y, selector) => cagentic.scroll(to, y, selector), [p.to, p.y, p.selector]);
}

async function links(tab, p) {
  const frames = await inFrames(tab.id, (contains) => cagentic.things(contains), [p.contains]);
  return {
    links: frames.flatMap((frame) => frame.result.links),
    more: frames.reduce((sum, frame) => sum + frame.result.more, 0),
  };
}

async function evaluate(tab, p) {
  // Trust model: this runs ARBITRARY JavaScript in the page's MAIN world.
  // It is only reachable for commands handed back by /next, which the
  // bridge serves only to clients presenting the valid shared token (see
  // connection.js). An unauthenticated/cross-origin caller
  // cannot reach this path. The MAIN world is used so the PAGE's CSP
  // applies (most pages allow eval) rather than the extension's strict
  // no-unsafe-eval CSP.
  const [{ result }] = await within(20000, chrome.scripting.executeScript({
    target: { tabId: tab.id },
    world: "MAIN",
    injectImmediately: true,
    func: async (code) => {
      const show = (value) => {
        if (value instanceof Element) return value.outerHTML;
        if (typeof value !== "object" || value === null) return String(value);
        try {
          return JSON.stringify(value, null, 1);
        } catch (e) {
          return String(value);
        }
      };
      try {
        let value;
        try {
          value = (0, eval)(code);
        } catch (e) {
          if (!(e instanceof SyntaxError)) throw e;
          // "await" and "return" are only allowed in a function.
          const AsyncFunction = Object.getPrototypeOf(async () => {}).constructor;
          try {
            value = AsyncFunction(`return (${code}\n)`)();
          } catch (e) {
            value = AsyncFunction(code)();
          }
        }
        return { ok: true, value: show(await value).slice(0, 200000) };
      } catch (e) {
        return { ok: false, error: String((e && e.message) || e) };
      }
    },
    args: [p.code],
  }));
  return result;
}

async function screenshot(tab) {
  const [before] = await chrome.tabs.query({ active: true, windowId: tab.windowId });
  if (before.id !== tab.id) {
    // Chrome only takes pictures of what is in front, and gave the page there under the name of
    // the one that was asked for.
    await chrome.tabs.update(tab.id, { active: true });
    await sleep(300);
  }
  try {
    let size;
    try {
      size = await inPage(tab.id, () => { cagentic.glow(false); return cagentic.size(); });
      await sleep(80);
    } catch (e) {
      const zoom = await chrome.tabs.getZoom(tab.id);
      size = { width: Math.round(tab.width / zoom), height: Math.round(tab.height / zoom) };
    }
    return { format: "png", data: await smaller(await capture(tab.windowId), size), ...size };
  } finally {
    if (before.id !== tab.id) await chrome.tabs.update(before.id, { active: true }).catch(() => {});
  }
}

async function capture(windowId) {
  for (let attempt = 0; ; attempt++) {
    try {
      return await chrome.tabs.captureVisibleTab(windowId, { format: "png" });
    } catch (e) {
      // Chrome allows two a second.
      if (attempt < 2 && /MAX_CAPTURE/.test(e.message)) await sleep(700);
      else if (/readback|image/i.test(e.message)) throw new Error("the browser window is minimised, so there is nothing to take a picture of");
      else throw e;
    }
  }
}

// In the page's own measure. A display set to 150 % gives a picture one and a half times as large
// as the page thinks it is, and the places the assistant read off it were beside the target.
async function smaller(picture, { width, height }) {
  const bitmap = await createImageBitmap(await (await fetch(picture)).blob(), {
    resizeWidth: width, resizeHeight: height, resizeQuality: "high",
  });
  const canvas = new OffscreenCanvas(width, height);
  canvas.getContext("2d").drawImage(bitmap, 0, 0);
  return base64(new Uint8Array(await (await canvas.convertToBlob({ type: "image/png" })).arrayBuffer()));
}

function base64(bytes) {
  let s = "";
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    s += String.fromCharCode.apply(null, bytes.subarray(i, i + CHUNK));
  }
  return btoa(s);
}

async function download(p) {
  // Fetch a URL and return its bytes. This is a powerful primitive, so it
  // is hardened against being turned into a credentialed SSRF /
  // exfiltration tool:
  //   * The target host is checked against private/loopback/link-local/
  //     reserved ranges BEFORE any network request is made.
  //   * Cookies are only sent when p.credentials === true, and
  //     even then only to public hosts that passed the block-list.
  // The 25 MB size cap is what the bridge accepts.
  const MAX = 25 * 1024 * 1024;     // 25 MB
  const tooLarge = (size) => new Error(
    `this file has ${(size / 1024 / 1024).toFixed(0)} MB, and 25 MB is the most that fits. ` +
    "The user can download it in the browser"
  );
  const blocked = isBlockedDownloadUrl(p.url);
  if (blocked) throw new Error(blocked);

  const credentials = p.credentials === true ? "include" : "omit";
  let r;
  try {
    r = await fetch(p.url, { credentials, redirect: "follow" });
  } catch (e) {
    throw new Error("the site can't be reached, or it broke off the download");
  }
  // A redirect could land us on a private host; re-check the final URL.
  const finalBlocked = isBlockedDownloadUrl(r.url);
  if (finalBlocked) throw new Error(`redirected to ${finalBlocked}`);
  if (!r.ok) throw new Error(`the site refused the download (HTTP ${r.status})`);
  const said = Number(r.headers.get("content-length"));
  if (said > MAX) throw tooLarge(said);
  const bytes = new Uint8Array(await r.arrayBuffer());
  if (bytes.length > MAX) throw tooLarge(bytes.length);
  return {
    url: r.url,
    contentType: r.headers.get("content-type") || "",
    disposition: r.headers.get("content-disposition") || "",
    size: bytes.length,
    data: base64(bytes),
  };
}

// ---- accent "AI is working" glow -----------------------------------------

async function glowOn(tabId) {
  // Cancel any pending hide so a fresh action keeps the glow continuous.
  const prev = glowTimers.get(tabId);
  if (prev) { clearTimeout(prev); glowTimers.delete(tabId); }
  // chrome:// page, detached, or restricted — glow is cosmetic only.
  await inPage(tabId, () => { cagentic.glow(true); }).catch(() => {});
}

function glowOffSoon(tabId) {
  clearTimeout(glowTimers.get(tabId));
  glowTimers.set(tabId, setTimeout(() => {
    glowTimers.delete(tabId);
    inPage(tabId, () => { cagentic.glow(false); }).catch(() => {});
  }, 900));
}

// ---- keep the loop alive --------------------------------------------------

chrome.runtime.onInstalled.addListener(() => pollLoop());
chrome.runtime.onStartup.addListener(() => pollLoop());
chrome.alarms.create("cagentic-keepalive", { periodInMinutes: 0.5 });
chrome.alarms.onAlarm.addListener(() => pollLoop());
chrome.runtime.onMessage.addListener((message, _, reply) => {
  if (message === "wake") { // the popup is open, so somebody waits for the connection
    wake();
    pollLoop();
  } else if (message.read) { // "Add page" in the side panel
    readForPanel(message.read).then(reply, (e) => reply({ problem: whyNot(String((e && e.message) || e)) }));
    return true; // the answer comes later
  }
});
chrome.storage.onChanged.addListener((changes) => { if (changes.token || changes.port) wake(); });
pollLoop();
