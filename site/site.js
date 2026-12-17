/* cagentic.vercel.app
 *
 * Two jobs, both entirely in the visitor's browser:
 *
 * 1. The probe asks the visitor's own computer whether Cagentic (its gateway,
 *    GET /api/presence on 127.0.0.1:8700+) or Ollama (127.0.0.1:11434) is
 *    running. Cagentic answers only allowed sites, and only with its version
 *    and model names; opening it hands the visitor to the local UI, which
 *    authenticates on its own. Nothing is sent to any server of ours.
 *
 * 2. The demo plays recorded Cagentic runs, labelled as such. If the probe
 *    found an Ollama that lets this site list its models, the visitor can also
 *    chat with one of them directly. That is plain chat, and the page says so:
 *    tools, memory and files live in the Python app, not in a web page.
 *
 * Browser reach to localhost: Chrome and Edge ask once ("Local network
 * access"); fetches declare targetAddressSpace so an https page may call an
 * http loopback address. Firefox asks in its own words. Safari may block the
 * fetch silently, so a failure is reported as "nothing found", never as an
 * error, and the plain localhost link is always on the page.
 */
(() => {
  "use strict";

  const GATEWAY_PORTS = [8700, 8701, 8702, 8703, 8704];
  const OLLAMA = "http://127.0.0.1:11434";
  const LOOPBACK = { targetAddressSpace: "loopback" };
  const KEY_AUTO = "cagentic.autoOpen";
  const KEY_CHECKED = "cagentic.checked";

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;

  const store = {
    get: (k) => { try { return localStorage.getItem(k); } catch { return null; } },
    set: (k, v) => { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch { /* private mode */ } },
  };

  /* -- small UI bits ------------------------------------------------------ */

  const top = $(".top");
  const onScroll = () => top.classList.toggle("scrolled", scrollY > 8);
  addEventListener("scroll", onScroll, { passive: true });
  onScroll();

  document.addEventListener("click", async (e) => {
    const btn = e.target.closest(".copy");
    if (!btn) return;
    const code = btn.parentElement.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      btn.textContent = "Copied";
      btn.classList.add("done");
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      getSelection().removeAllRanges();
      getSelection().addRange(range);
      btn.textContent = "Selected";
    }
    setTimeout(() => { btn.textContent = "Copy"; btn.classList.remove("done"); }, 1600);
  });

  /* -- the probe ---------------------------------------------------------- */

  const probe = $("#probe");
  const sub = $("#probe-sub");
  const SUBTITLES = {
    idle: "Not checked yet",
    checking: "Checking…",
    cagentic: "Cagentic found",
    ollama: "Ollama found",
    "ollama-locked": "Ollama found",
    none: "Nothing running",
    denied: "Check blocked",
    opening: "Cagentic found",
  };

  function show(state) {
    probe.dataset.state = state;
    sub.textContent = SUBTITLES[state];
    $$(".pane", probe).forEach((p) => { p.hidden = p.dataset.pane !== state; });
  }

  async function loopbackPermission() {
    // Chrome's current name. The legacy "local-network-access" name is
    // deliberately not queried: it can crash older Chrome renderers.
    try {
      const status = await navigator.permissions.query({ name: "loopback-network" });
      return status.state;
    } catch {
      return "unknown";
    }
  }

  function get(url, opts = {}) {
    return fetch(url, { cache: "no-store", signal: AbortSignal.timeout(2500), ...LOOPBACK, ...opts });
  }

  async function findCagentic() {
    // The default port first, so a normal install costs one request; the
    // gateway only moves up when 8700 is taken.
    const at = async (port) => {
      try {
        const res = await get(`http://127.0.0.1:${port}/api/presence`);
        if (!res.ok) return null;
        const data = await res.json();
        return data && data.app === "cagentic" ? { port, data } : null;
      } catch {
        return null;
      }
    };
    const first = await at(GATEWAY_PORTS[0]);
    if (first) return first;
    const rest = await Promise.all(GATEWAY_PORTS.slice(1).map(at));
    return rest.find(Boolean) || null;
  }

  async function findOllama() {
    try {
      const res = await get(`${OLLAMA}/api/tags`);
      if (res.ok) {
        const data = await res.json();
        const models = (data.models || []).map((m) => String(m.name || m.model || "")).filter(Boolean);
        return { readable: true, models };
      }
    } catch { /* blocked by CORS, by the browser, or not running */ }
    try {
      // An opaque answer still proves something is listening on Ollama's port.
      await get(`${OLLAMA}/`, { mode: "no-cors" });
      return { readable: false, models: [] };
    } catch {
      return null;
    }
  }

  // Where a model comes from, in the words a visitor would use.
  function source(name) {
    if (/^(hf\.co|huggingface\.co)\//.test(name)) return "Hugging Face";
    if (/^openai:/.test(name)) return "OpenAI";
    if (/^anthropic:/.test(name)) return "Anthropic";
    return "Ollama";
  }

  function fillModels(tbody, models, active) {
    tbody.replaceChildren();
    const bare = (active || "").replace(/^ollama:/, "");
    const shown = models.slice(0, 8);
    shown.forEach((name, i) => {
      const row = tbody.insertRow();
      row.style.setProperty("--row", String(i));
      row.insertCell().textContent = name;
      row.insertCell().textContent = source(name);
      const state = row.insertCell();
      if (name === bare) {
        const dot = document.createElement("span");
        dot.className = "dot dot-ok";
        dot.setAttribute("aria-hidden", "true");
        state.append(dot, "In use");
      }
    });
    if (models.length > shown.length) {
      const row = tbody.insertRow();
      const cell = row.insertCell();
      cell.colSpan = 3;
      cell.className = "more";
      cell.textContent = `and ${models.length - shown.length} more`;
    }
    tbody.closest("table").hidden = models.length === 0;
  }

  let openTimer = null;

  async function check({ auto = false } = {}) {
    show("checking");
    const started = performance.now();
    const [cagentic, ollama] = await Promise.all([findCagentic(), findOllama()]);
    // Let the scan read as a scan even when localhost answers instantly.
    const left = 900 - (performance.now() - started);
    if (left > 0 && !reducedMotion) await sleep(left);

    if (ollama && ollama.readable && ollama.models.length) enableOwnModel(ollama.models);

    if (cagentic) {
      store.set(KEY_CHECKED, "1");
      const { port, data } = cagentic;
      const url = `http://127.0.0.1:${port}${data.ui || "/"}`;
      const pane = $('[data-pane="cagentic"]');
      $('[data-fill="version"]', pane).textContent = data.version ? String(data.version) : "";
      $('[data-fill="model-line"]', pane).textContent = data.model ? `Using ${String(data.model).replace(/^ollama:/, "")}.` : "";
      const models = (data.models && data.models.length) ? data.models : (ollama?.models || []);
      fillModels($('[data-fill="models"]', pane), models, data.model);
      $("#open-cagentic").href = url;
      $("#probe-addr").textContent = `127.0.0.1:${port}`;
      $("#auto-open").checked = store.get(KEY_AUTO) === "1";

      const stay = new URLSearchParams(location.search).has("stay");
      if (store.get(KEY_AUTO) === "1" && !stay) {
        show("opening");
        openTimer = setTimeout(() => { location.href = url; }, reducedMotion ? 400 : 1200);
        return;
      }
      show("cagentic");
      return;
    }

    if (ollama) {
      store.set(KEY_CHECKED, "1");
      if (ollama.readable) {
        const pane = $('[data-pane="ollama"]');
        const n = ollama.models.length;
        $('[data-fill="count"]', pane).textContent = n === 1 ? "1 model" : `${n} models`;
        fillModels($('[data-fill="models"]', pane), ollama.models);
        $("#talk-own").hidden = n === 0;
        $("#probe-addr").textContent = "127.0.0.1:11434";
        show("ollama");
      } else {
        show("ollama-locked");
      }
      return;
    }

    if (!auto && (await loopbackPermission()) === "denied") {
      show("denied");
      return;
    }
    show(auto ? "idle" : "none");
  }

  $("#probe-run").addEventListener("click", () => check());
  $$("[data-recheck]").forEach((b) => b.addEventListener("click", () => check()));
  $("#auto-open").addEventListener("change", (e) => store.set(KEY_AUTO, e.target.checked ? "1" : null));
  $("#stay").addEventListener("click", () => {
    clearTimeout(openTimer);
    store.set(KEY_AUTO, null);
    $("#auto-open").checked = false;
    show("cagentic");
  });

  // Commands that let this exact site list Ollama's models.
  const origin = location.origin.startsWith("http") ? location.origin : "https://cagentic.vercel.app";
  const ORIGIN_CMDS = {
    mac: `launchctl setenv OLLAMA_ORIGINS "${origin}"`,
    win: `setx OLLAMA_ORIGINS "${origin}"`,
    linux: `sudo systemctl edit ollama\n# add under [Service]:\nEnvironment="OLLAMA_ORIGINS=${origin}"\nsudo systemctl restart ollama`,
  };
  $$("[data-origin-cmd]").forEach((el) => { el.textContent = ORIGIN_CMDS[el.dataset.originCmd]; });
  const tabs = $$(".tabs [role=tab]");
  tabs.forEach((tab) => tab.addEventListener("click", () => {
    tabs.forEach((t) => t.setAttribute("aria-selected", String(t === tab)));
    $$("[data-os-panel]").forEach((p) => { p.hidden = p.dataset.osPanel !== tab.dataset.os; });
  }));
  const ua = navigator.userAgent;
  const guess = /Windows/.test(ua) ? "win" : /Linux/.test(ua) && !/Android/.test(ua) ? "linux" : "mac";
  tabs.find((t) => t.dataset.os === guess)?.click();

  // Only check without a click when it can't surprise anyone with a prompt.
  (async () => {
    const perm = await loopbackPermission();
    if (perm === "granted" || (perm === "unknown" && store.get(KEY_CHECKED) === "1")) check({ auto: true });
  })();

  /* -- downloads, from GitHub Releases ----------------------------------- */

  // The release workflow (.github/workflows/desktop.yml) attaches
  // Cagentic-Setup-<v>.exe and Cagentic-<v>-portable.zip to a v* release.
  // Patterns rather than exact names, so a Mac or Linux build slots in later.
  const PLATFORMS = [
    { os: "win", label: "Windows installer", test: /setup.*\.exe$|\.msi$/i },
    { os: "win", label: "Windows, portable", test: /portable.*\.zip$/i },
    { os: "mac", label: "macOS", test: /\.dmg$/i },
    { os: "linux", label: "Linux", test: /\.AppImage$|\.deb$/i },
  ];

  function size(bytes) {
    return bytes > 1e6 ? `${(bytes / 1e6).toFixed(0)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} KB`;
  }

  async function loadRelease() {
    let rel;
    try {
      const res = await fetch("https://api.github.com/repos/Darthness2/Cagentic/releases/latest", {
        headers: { Accept: "application/vnd.github+json" },
        signal: AbortSignal.timeout(6000),
      });
      if (!res.ok) return; // 404 until the first full release: keep the "coming soon" state.
      rel = await res.json();
    } catch {
      return;
    }
    const files = [];
    for (const asset of rel.assets || []) {
      const kind = PLATFORMS.find((p) => p.test.test(asset.name));
      if (kind) files.push({ ...kind, name: asset.name, url: asset.browser_download_url, bytes: asset.size });
    }
    if (!files.length) return;

    const box = $("#download");
    const version = String(rel.tag_name || "").replace(/^v/, "");
    const mine = files.find((f) => f.os === guess) || files[0];
    $("#dl-sub").textContent = `Cagentic ${version}`;
    $("#dl-version").textContent = rel.published_at ? new Date(rel.published_at).toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" }) : "";
    $("#dl-lede").textContent = mine.os === guess
      ? `The latest release for your computer is ready.`
      : `There's no build for your system yet. Here's what this release has; or run it from source with python run.py --desktop.`;
    const primary = $("#dl-primary");
    primary.href = mine.url;
    primary.textContent = `Download for ${mine.label.replace(/ installer$/, "")}`;
    const list = $("#dl-files");
    list.replaceChildren();
    for (const f of files) {
      const li = document.createElement("li");
      const name = document.createElement("code");
      name.textContent = f.name;
      const meta = el("span", "meta", `${f.label}, ${size(f.bytes)}`);
      const link = el("a", null, "Download");
      link.href = f.url;
      li.append(name, meta, link);
      list.append(li);
    }
    $("#dl-unsigned").hidden = !files.some((f) => f.os === "win");
    box.dataset.state = "ready";
    $('[data-dl="none"]', box).hidden = true;
    $('[data-dl="ready"]', box).hidden = false;
  }

  /* -- the demo ----------------------------------------------------------- */

  // Recorded runs. Tool names and labels are the real ones (tool_labels.py).
  const SCENARIOS = [
    {
      title: "Remember I'm allergic to peanuts",
      tag: "Memory",
      keys: ["remember", "allerg", "peanut", "dinner", "recipe"],
      turns: [
        {
          user: "Remember that I'm allergic to peanuts.",
          steps: [
            { tool: "note_write", label: "Saved a note", arg: "allergies", out: "Saved \"allergies\": allergic to peanuts. Avoid in recipes, snacks and restaurant picks." },
            { say: [{ p: "Got it. I saved that, and I'll check for peanuts whenever I suggest recipes, snacks or places to eat." }] },
          ],
        },
        {
          user: "Find me a quick dinner for tonight.",
          steps: [
            { tool: "note_search", label: "Searched notes", arg: "food, diet, allergies", out: "allergies: allergic to peanuts. Avoid in recipes, snacks and restaurant picks." },
            { tool: "web_search", label: "Searched the web", arg: "20 minute weeknight dinner", out: "8 results" },
            { say: [
              { p: "Three that take about 20 minutes, all peanut-free:" },
              { ul: [
                "Lemon garlic shrimp with orzo. One pan, done in 18 minutes.",
                "Black bean tacos with lime slaw. Skip the peanut salsa most recipes suggest.",
                "Chicken fried rice. Use sesame oil, not peanut oil.",
              ] },
              { p: "Want the shopping list for one of them?" },
            ] },
          ],
        },
      ],
    },
    {
      title: "Fix the failing test",
      tag: "Coding",
      keys: ["test", "fix", "bug", "code", "fail"],
      turns: [
        {
          user: "The checkout tests are failing. Can you fix it?",
          steps: [
            { tool: "run_bash", label: "Ran command", arg: "pytest -q", ask: "Run pytest -q in ~/shop?", rule: "pytest", out: "1 failed, 41 passed\nFAILED tests/test_cart.py::test_discount_rounds\n  assert 17.99 == 18.0" },
            { tool: "grep", label: "Searched file contents", arg: "def apply_discount", out: "shop/cart.py:42: def apply_discount(total, rate):" },
            { tool: "read_file", label: "Read file", arg: "shop/cart.py", out: "42  def apply_discount(total, rate):\n43      return round(total * (1 - rate), 1)" },
            { tool: "edit_file", label: "Edited file", arg: "shop/cart.py", ask: "Edit shop/cart.py?", diff: ["-    return round(total * (1 - rate), 1)", "+    return round(total * (1 - rate), 2)"] },
            { tool: "run_bash", label: "Ran command", arg: "pytest -q", ask: "Run pytest -q in ~/shop?", rule: "pytest", out: "42 passed in 0.84s" },
            { say: [{ p: "Fixed. apply_discount rounded prices to one decimal place, so $17.99 came out as $18.0. It now rounds to cents, and all 42 tests pass." }] },
          ],
        },
      ],
    },
    {
      title: "Pull the dates out of my lease",
      tag: "Documents",
      keys: ["pdf", "lease", "date", "document", "contract", "summar"],
      turns: [
        {
          user: "Pull the important dates out of lease.pdf.",
          steps: [
            { tool: "read_file", label: "Read file", arg: "~/Documents/lease.pdf", out: "Extracted 12 pages of text" },
            { say: [
              { p: "Here's what the lease commits you to:" },
              { table: { head: ["When", "What"], rows: [
                ["Feb 1, 2027", "Move-in and first month's rent"],
                ["1st of each month", "Rent due, late fee after the 5th"],
                ["Dec 2, 2027", "Last day to give 60 days' notice"],
                ["Jan 31, 2028", "Lease ends"],
              ] } },
              { p: "Want me to set reminders for rent and the notice deadline?" },
            ] },
          ],
        },
        {
          user: "Yes, set both.",
          steps: [
            { tool: "reminder_add", label: "Set a reminder", arg: "Pay rent, monthly on the 1st", out: "Reminder set: Pay rent (repeats monthly)" },
            { tool: "reminder_add", label: "Set a reminder", arg: "Decide on renewing the lease, Nov 25, 2027", out: "Reminder set: Decide on renewing the lease" },
            { say: [{ p: "Done. You'll get a nudge every month for rent, and one a week before the notice deadline so there's time to decide." }] },
          ],
        },
      ],
    },
    {
      title: "Plan my week",
      tag: "Calendar and goals",
      keys: ["plan", "week", "calendar", "schedule", "goal"],
      turns: [
        {
          user: "Plan my week. Keep my evenings for practice.",
          steps: [
            { tool: "calendar_event_list", label: "Checked the calendar", arg: "this week", out: "6 events: 2 classes, team practice Tue/Thu 6pm, dentist Wed 3:30pm" },
            { tool: "goal_list", label: "Listed goals", arg: "active", out: "Finish history essay (due Fri)\nRead 20 pages a day" },
            { say: [
              { p: "Here's a week that gets the essay done before Friday and keeps evenings clear:" },
              { table: { head: ["Day", "Focus"], rows: [
                ["Mon", "Essay outline and sources, 4–5pm"],
                ["Tue", "Draft first half, then practice at 6"],
                ["Wed", "Dentist at 3:30, reading after"],
                ["Thu", "Finish the draft, then practice at 6"],
                ["Fri", "Edit and submit the essay by noon"],
              ] } },
              { p: "I can put these on your calendar if they look right." },
            ] },
          ],
        },
      ],
    },
    {
      title: "Compare laptops in my tabs",
      tag: "Browser",
      keys: ["browser", "tab", "laptop", "compare", "shop"],
      turns: [
        {
          user: "Compare the laptops I have open in my tabs.",
          steps: [
            { tool: "browser_tabs", label: "Listed tabs", arg: "", out: "3 product pages open" },
            { tool: "browser_read", label: "Read the page", arg: "Aero 14 product page", out: "Price, specs and reviews read" },
            { tool: "browser_read", label: "Read the page", arg: "Nimbus 13 product page", out: "Price, specs and reviews read" },
            { tool: "browser_read", label: "Read the page", arg: "Vector 15 product page", out: "Price, specs and reviews read" },
            { say: [
              { table: { head: ["", "Aero 14", "Nimbus 13", "Vector 15"], rows: [
                ["Price", "$1,099", "$899", "$1,249"],
                ["Memory", "16 GB", "8 GB", "32 GB"],
                ["Battery", "14 h", "11 h", "8 h"],
                ["Weight", "1.4 kg", "1.2 kg", "2.1 kg"],
              ] } },
              { p: "For running local models, the Vector's 32 GB matters most. For carrying to class, the Aero is the better balance. I'd skip the Nimbus: 8 GB is tight even for small models." },
            ] },
          ],
        },
      ],
    },
  ];

  const chat = $("#chat");
  const empty = $("#chat-empty");
  const promptList = $("#prompts");
  const input = $("#composer-input");
  const sendBtn = $("#composer-send");
  const mode = $("#app-mode");
  let busy = false;
  let runId = 0;
  const alwaysAllowed = new Set();

  SCENARIOS.forEach((s, i) => {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.index = String(i);
    b.append(s.title);
    const tag = document.createElement("span");
    tag.textContent = s.tag;
    b.append(tag);
    b.addEventListener("click", () => play(i));
    li.append(b);
    promptList.append(li);
  });

  function setBusy(v) {
    busy = v;
    $$("button", promptList).forEach((b) => { b.disabled = v; });
    sendBtn.disabled = v;
  }

  function scrollChat() { chat.scrollTop = chat.scrollHeight; }

  function add(el) {
    empty.hidden = true;
    chat.append(el);
    scrollChat();
    return el;
  }

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  }

  async function type(node, text, id) {
    if (reducedMotion) { node.textContent = text; return; }
    node.classList.add("caret");
    const words = text.split(/(\s+)/);
    for (let i = 0; i < words.length; i++) {
      if (id !== runId) return;
      node.textContent += words[i];
      if (i % 2 === 0) { scrollChat(); await sleep(18 + Math.random() * 30); }
    }
    node.classList.remove("caret");
  }

  async function say(blocks, id) {
    const msg = add(el("div", "msg msg-bot"));
    for (const block of blocks) {
      if (id !== runId) return;
      if (block.p) {
        const p = msg.appendChild(el("p"));
        await type(p, block.p, id);
      } else if (block.ul) {
        const ul = msg.appendChild(el("ul"));
        for (const item of block.ul) {
          const li = ul.appendChild(el("li"));
          await type(li, item, id);
        }
      } else if (block.table) {
        const t = msg.appendChild(el("table"));
        const head = t.createTHead().insertRow();
        block.table.head.forEach((h) => head.appendChild(el("th", null, h)));
        const body = t.createTBody();
        block.table.rows.forEach((r) => {
          const row = body.insertRow();
          r.forEach((c) => row.appendChild(el("td", null, c)));
        });
        scrollChat();
        await sleep(reducedMotion ? 0 : 260);
      }
    }
  }

  function askPermission(card, step) {
    return new Promise((resolve) => {
      card.classList.add("waiting");
      const box = card.appendChild(el("div", "ask"));
      box.appendChild(el("p", null, step.ask));
      const actions = box.appendChild(el("div", "ask-actions"));
      const choices = [["Allow once", "once", "btn-primary"]];
      if (step.rule) choices.push([`Always allow ${step.rule}`, "always", "btn-quiet"]);
      choices.push(["Deny", "deny", "btn-quiet"]);
      for (const [label, value, cls] of choices) {
        const b = actions.appendChild(el("button", `btn ${cls}`, label));
        b.type = "button";
        b.addEventListener("click", () => {
          box.remove();
          card.classList.remove("waiting");
          if (value === "always") alwaysAllowed.add(step.rule);
          resolve(value !== "deny");
        });
      }
      scrollChat();
      actions.querySelector("button").focus({ preventScroll: true });
    });
  }

  async function runTool(step, id) {
    const card = add(el("div", "tool"));
    const head = card.appendChild(el("div", "tool-head"));
    head.appendChild(el("span", "tool-state"));
    head.appendChild(el("span", "tool-label", step.label));
    if (step.arg) head.appendChild(el("span", "tool-arg", step.arg));

    if (step.ask && !(step.rule && alwaysAllowed.has(step.rule))) {
      const ok = await askPermission(card, step);
      if (!ok) { card.classList.add("denied"); return false; }
    }
    await sleep(reducedMotion ? 0 : 520 + Math.random() * 380);
    if (id !== runId) return false;
    const out = card.appendChild(el("pre", "tool-out"));
    if (step.diff) {
      step.diff.forEach((line, i) => {
        if (i) out.append("\n");
        out.appendChild(el("span", line.startsWith("+") ? "add" : "del", line));
      });
    } else {
      out.textContent = step.out;
    }
    card.classList.add("done");
    scrollChat();
    return true;
  }

  async function play(index) {
    if (busy) return;
    if (ownModel.value) { ownModel.value = ""; ownModel.dispatchEvent(new Event("change")); }
    const s = SCENARIOS[index];
    const id = ++runId;
    setBusy(true);
    $$("button", promptList).forEach((b) => b.setAttribute("aria-current", String(b.dataset.index === String(index))));
    chat.querySelectorAll(".msg, .tool").forEach((n) => n.remove());
    alwaysAllowed.clear();
    try {
      for (const turn of s.turns) {
        add(el("div", "msg msg-user", turn.user));
        await sleep(reducedMotion ? 0 : 420);
        for (const step of turn.steps) {
          if (id !== runId) return;
          if (step.tool) {
            const ok = await runTool(step, id);
            if (!ok) {
              await say([{ p: "Okay, I won't run that. Tell me if you'd like to do it another way." }], id);
              return;
            }
          } else if (step.say) {
            await say(step.say, id);
          }
          await sleep(reducedMotion ? 0 : 160);
        }
        await sleep(reducedMotion ? 0 : 700);
      }
    } finally {
      if (id === runId) setBusy(false);
    }
  }

  /* -- chatting with the visitor's own model ------------------------------ */

  const ownBox = $("#own-model");
  const ownModel = $("#own-select");
  let history = [];

  function enableOwnModel(models) {
    ownModel.replaceChildren(new Option("Recorded demo", ""));
    models.forEach((m) => ownModel.append(new Option(m, m)));
    ownBox.hidden = false;
  }

  ownModel.addEventListener("change", () => {
    history = [];
    runId++;
    setBusy(false);
    chat.querySelectorAll(".msg, .tool").forEach((n) => n.remove());
    empty.hidden = false;
    $$("button", promptList).forEach((b) => b.setAttribute("aria-current", "false"));
    if (ownModel.value) {
      mode.textContent = `Live: ${ownModel.value}, plain chat`;
      mode.classList.add("live");
      input.placeholder = `Message ${ownModel.value}`;
      add(el("p", "msg-note", `You're talking straight to ${ownModel.value} on your computer. This is plain chat with no memory, tools or files; those come from Cagentic.`));
      input.focus();
    } else {
      mode.textContent = "Demo, no model running";
      mode.classList.remove("live");
      input.placeholder = "Pick a request, or type one";
    }
  });

  $("#talk-own").addEventListener("click", () => {
    if (ownModel.options.length > 1) {
      ownModel.selectedIndex = 1;
      ownModel.dispatchEvent(new Event("change"));
    }
  });

  async function liveChat(text) {
    const id = ++runId;
    setBusy(true);
    add(el("div", "msg msg-user", text));
    history.push({ role: "user", content: text });
    const msg = add(el("div", "msg msg-bot"));
    const p = msg.appendChild(el("p", "caret"));
    let reply = "";
    try {
      const res = await fetch(`${OLLAMA}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: ownModel.value, messages: history, stream: true }),
        ...LOOPBACK,
      });
      if (!res.ok || !res.body) throw new Error(`Ollama answered ${res.status}`);
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done || id !== runId) break;
        buf += decoder.decode(value, { stream: true });
        let nl;
        while ((nl = buf.indexOf("\n")) >= 0) {
          const line = buf.slice(0, nl).trim();
          buf = buf.slice(nl + 1);
          if (!line) continue;
          const chunk = JSON.parse(line);
          if (chunk.error) throw new Error(chunk.error);
          reply += chunk.message?.content || "";
          p.textContent = reply;
          scrollChat();
        }
      }
      history.push({ role: "assistant", content: reply });
    } catch (err) {
      p.textContent = "";
      msg.replaceWith(el("p", "msg-note", `Couldn't reach ${ownModel.value}: ${err.message}. Is Ollama still running?`));
      history.pop();
    } finally {
      p.classList.remove("caret");
      if (id === runId) setBusy(false);
    }
  }

  $("#composer").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text || busy) return;
    input.value = "";
    if (ownModel.value) { liveChat(text); return; }
    const lower = text.toLowerCase();
    const match = SCENARIOS.findIndex((s) => s.keys.some((k) => lower.includes(k)));
    if (match >= 0) { play(match); return; }
    add(el("div", "msg msg-user", text));
    add(el("p", "msg-note", "This demo plays recorded runs, so it can't answer that one. Pick a request on the left, or install Cagentic to ask it anything."));
  });
  loadRelease();
})();
