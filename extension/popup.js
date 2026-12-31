// Cagentic's popup: whether it is connected, what it is doing, and which sites it may use.
// connection.js, loaded before this, knows where Cagentic is.

const POLL_MS = 1500;
const $ = (id) => document.getElementById(id);
const show = (id, on) => $(id).classList.toggle("hidden", !on);
let to = null;

function ago(ts) {
  const d = Date.now() / 1000 - ts;
  if (d < 5) return "just now";
  if (d < 60) return Math.floor(d) + "s ago";
  if (d < 3600) return Math.floor(d / 60) + "m ago";
  return Math.floor(d / 3600) + "h ago";
}

function cap(s) {
  s = String(s || "");
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

function put(tag, className, text) {
  // Always as text, never as HTML: names and addresses come from web pages.
  const el = document.createElement(tag);
  el.className = className;
  el.textContent = text;
  return el;
}

function renderActivity(activity) {
  const idle = !activity || activity === "idle";
  const text = put("span", "", idle ? "Idle" : cap(activity));
  text.style.color = idle ? "var(--cag-text-2)" : "var(--cag-warn)";
  $("vActivity").replaceChildren(...(idle ? [] : [put("span", "pulse", "")]), text);
}

const DONE = {
  open: "Opened", navigate: "Went to", read: "Read", click: "Clicked", click_at: "Clicked at",
  fill: "Filled in", scroll: "Scrolled", screenshot: "Took a picture", links: "Looked for links",
  tabs: "Listed the tabs", eval: "Ran a script", download: "Downloaded", close: "Closed",
};

function renderRecent(recent) {
  const rows = (recent || []).map((r) => {
    const row = put("div", "act " + (r.ok ? "ok" : "bad"), "");
    const sum = put("span", "sum", r.summary || "");
    sum.title = r.summary || "";
    row.append(
      put("span", "mk", r.ok ? "✓" : "✗"),
      put("span", "name", DONE[r.action] || r.action || "?"), sum, put("span", "when", ago(r.ts))
    );
    return row;
  });
  $("recent").replaceChildren(...(rows.length ? rows : [put("div", "empty", "Nothing yet.")]));
}

// ---- which sites it may use ------------------------------------------------
// What is blocked wins. As soon as one site is allowed, all others are not.
let rules = { allow: [], deny: [] };
let host = "";  // of the page behind the popup
let shown = "";

// A rule for a site goes for everything below it as well, so "www." says too little: with
// www.bank.com blocked, login.bank.com was still open.
async function currentHost() {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    const url = new URL(tab.url);
    return /^https?:$/.test(url.protocol) ? url.hostname.toLowerCase().replace(/^www\./, "") : "";
  } catch (e) {
    return "";
  }
}

const covers = (rule, name) => name === rule || name.endsWith("." + rule);

function renderSites(now) {
  rules = { allow: (now && now.allow) || [], deny: (now && now.deny) || [] };
  // Drawn anew every second, a button was gone between pressing and letting go of the mouse.
  const key = JSON.stringify([rules, host]);
  if (key === shown) return;
  shown = key;
  const row = (site, kind) => {
    const remove = put("button", "site-x", "Remove");
    remove.setAttribute("aria-label", `Remove the rule for ${site}`);
    remove.onclick = () => save({ ...rules, [kind]: rules[kind].filter((s) => s !== site) });
    const el = put("div", "site " + kind, "");
    el.append(put("span", "mk", kind === "deny" ? "✗" : "✓"), put("span", "name", site), remove);
    return el;
  };
  const note = rules.allow.length ? "Cagentic can only use the sites with a tick."
    : rules.deny.length ? "Cagentic can use every other site." : "Cagentic can use every site.";
  $("sites").replaceChildren(
    ...rules.deny.map((site) => row(site, "deny")), ...rules.allow.map((site) => row(site, "allow")),
    put("div", "empty", note)
  );
  const blocked = rules.deny.some((rule) => covers(rule, host));
  const allowed = rules.allow.some((rule) => covers(rule, host));
  show("siteActions", !!host);
  $("denySite").textContent = blocked ? "Unblock this site" : "Block this site";
  $("denySite").classList.toggle("danger", !blocked);
  $("denySite").onclick = () => save(blocked
    ? { ...rules, deny: rules.deny.filter((rule) => !covers(rule, host)) }
    : { allow: rules.allow.filter((site) => site !== host), deny: [...rules.deny, host] });
  // "Allow this site" shut Cagentic out of all others, and nothing said so before it was pressed.
  show("allowSite", !blocked && !allowed);
  $("allowSite").textContent = rules.allow.length ? "Allow this site too" : "Only allow this site";
  $("allowSite").onclick = () => save({ ...rules, allow: [...rules.allow, host] });
}

async function save(next) {
  try {
    const res = await ask(to, "/sites", next);
    renderSites((await res.json()).sites);
  } catch (e) {
    poll();
  }
}

// ---- how it stands ---------------------------------------------------------

function renderState(dot, text, help = "") {
  $("dot").className = "dot " + dot;
  $("statusText").textContent = text;
  $("statusHelp").textContent = help;
  show("statusHelp", !!help);
  show("details", dot === "on");
  show("useHere", false);
}

async function poll() {
  to = await connection();
  show("pairing", !to.byFile);
  if (!to.token) {
    renderState("off", "Not connected yet", "Easiest is to add the extension from the folder that " +
      "Cagentic shows under Settings > Tools > Browser: the key is in it. Or paste the key here.");
    return;
  }
  let s;
  try {
    const res = await askWhoeverIsThere(to, "/status");
    if (res.status === 403) {
      renderState("off", "This extension has an old key", to.byFile
        ? "Remove it on chrome://extensions, and add it again. Cagentic shows how under Settings > " +
          "Tools > Browser."
        : "Paste the new one here.");
      return;
    }
    s = await res.json();
  } catch (e) {
    renderState("off", "Cagentic isn’t running", "Open the app, or start it in a terminal. This connects by itself.");
    return;
  }
  if (s.connected) {
    renderState("on", "Connected");
  } else {
    // Chrome has put the worker behind this popup to sleep.
    chrome.runtime.sendMessage("wake").catch(() => {});
    renderState("wait", "Connecting…");
  }
  if (!s.in_use) {
    renderState("wait", "Connected, but not in use", "Cagentic is using another browser at the moment.");
    show("useHere", true);
    return;
  }
  $("vModel").textContent = s.model || "None yet";
  renderActivity(s.activity);
  renderSites(s.sites);
  renderRecent(s.recent);
  $("ver").textContent = "Cagentic " + (s.version || "");
}

$("useHere").onclick = async () => {
  await ask(to, "/use", {}).catch(() => {});
  poll();
};

$("save").onclick = async () => {
  const port = parseInt($("port").value, 10) || DEFAULT_PORT;
  await chrome.storage.local.set({ port, token: $("token").value.trim() });
  poll();
};

// The panel is opened with the click itself. Asked for the window first, Chrome no longer took it
// for something a person did.
let windowId = null;
$("openPanel").onclick = async () => {
  try {
    await chrome.sidePanel.open({ windowId });
    window.close();
  } catch (e) {
    console.debug("Cagentic: could not open the side panel", e);
  }
};

(async () => {
  const saved = await chrome.storage.local.get(["port", "token"]);
  $("port").value = saved.port || DEFAULT_PORT;
  $("token").value = saved.token || "";
  windowId = (await chrome.windows.getCurrent()).id;
  host = await currentHost();
  for (;;) {
    await poll();
    await new Promise((done) => setTimeout(done, POLL_MS));
  }
})();
