// What Cagentic does inside a page: reading it, finding a link, a button or a field, clicking,
// typing, scrolling. background.js puts this into the page just before it is needed. It runs
// apart from the page's own scripts, which don't see it, and stays until the page is left.

(() => {
  if (globalThis.cagentic) return;

  const pause = (ms) => new Promise((done) => setTimeout(done, ms));
  const tidy = (text) => String(text || "").replace(/\s+/g, " ").trim();
  const shorten = (text, most = 80) => (text.length > most ? text.slice(0, most - 1) + "…" : text);

  // ---- looking ------------------------------------------------------------

  // Components keep their insides in a shadow tree, which querySelector doesn't look into.
  const shadowOf = (el) =>
    el.shadowRoot || (chrome.dom && el.localName.includes("-") && chrome.dom.openOrClosedShadowRoot(el));

  function* trees(root = document) {
    yield root;
    for (const el of root.querySelectorAll("*")) {
      const inner = shadowOf(el);
      if (inner) yield* trees(inner);
    }
  }

  const all = (selector) => [...trees()].flatMap((root) => [...root.querySelectorAll(selector)]);

  const isSeen = (el) =>
    el.checkVisibility
      ? el.checkVisibility({ checkVisibilityCSS: true, visibilityProperty: true })
      : el.getClientRects().length > 0;

  // Its own box can be missing while what is in it shows. And what is folded away under a
  // question can be unfolded, so it is part of the page.
  const isShown = (el) =>
    isSeen(el) || getComputedStyle(el).display === "contents" || !!el.closest("details:not([open])");

  // ---- reading ------------------------------------------------------------

  const NOT_READ = new Set([
    "SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "SVG", "CANVAS", "VIDEO", "AUDIO", "OBJECT",
    "EMBED", "IFRAME", "LINK", "META", "INPUT", "TEXTAREA", "SELECT", "HEAD",
  ]);
  const TOLD = [
    "href", "alt", "title", "role", "class", "id", "itemprop", "aria-hidden", "datetime",
    "colspan", "rowspan", "start", "value", "reversed", "type", "srcset", "src",
  ];
  const MOST = 8_000_000;

  const safe = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // The page as it stands, in HTML, without what isn't shown. Its text alone would do for
  // reading, but not for telling an article from the menus around it.
  function read() {
    const out = [];
    let size = 0;
    const put = (piece) => {
      out.push(piece);
      size += piece.length;
    };
    const write = (node) => {
      if (size > MOST) return;
      if (node.nodeType === Node.TEXT_NODE) {
        put(safe(node.data));
        return;
      }
      if (node.nodeType !== Node.ELEMENT_NODE) return;
      const tag = node.tagName.toUpperCase();
      if (NOT_READ.has(tag) || node.id.startsWith("__cag-")) {
        put(" "); // the labels on both sides of a field are not one word
        return;
      }
      if (tag !== "BODY" && !isShown(node)) return;
      const told = TOLD.filter((name) => node.hasAttribute(name)).map(
        (name) => ` ${name}="${safe(node.getAttribute(name).slice(0, 2000)).replace(/"/g, "&quot;")}"`
      );
      put(`<${node.localName}${told.join("")}>`);
      const inner = shadowOf(node);
      const slotted = tag === "SLOT" ? node.assignedNodes({ flatten: true }) : [];
      for (const kid of slotted.length ? slotted : (inner || node).childNodes) write(kid);
      if (!["BR", "HR", "IMG", "WBR"].includes(tag)) put(`</${node.localName}>`);
    };
    for (const el of document.querySelectorAll('meta, base, script[type="application/ld+json"]')) {
      put(el.outerHTML);
    }
    if (document.body) write(document.body);
    return {
      title: document.title,
      url: location.href,
      kind: document.contentType,
      html: `<!DOCTYPE html><title>${safe(document.title)}</title>${out.join("")}`,
      area: innerWidth * innerHeight,
    };
  }

  // ---- finding ------------------------------------------------------------

  const CLICKABLE =
    "a[href], button, summary, label, input[type=submit], input[type=button], input[type=reset]," +
    "input[type=image], input[type=checkbox], input[type=radio], [role=button], [role=link]," +
    "[role=tab], [role=menuitem], [role=menuitemcheckbox], [role=menuitemradio], [role=option]," +
    "[role=checkbox], [role=switch], [role=radio], [role=treeitem], [onclick]";
  const FIELDS =
    "input:not([type=hidden]):not([type=submit]):not([type=button]):not([type=reset])" +
    ":not([type=image]):not([type=file]), textarea, select, [contenteditable='']," +
    "[contenteditable=true], [contenteditable=plaintext-only], [role=textbox], [role=searchbox]";

  const attribute = (el, name) => tidy(el.getAttribute(name));

  // Everything somebody would call it: what it says, or what it tells a screen reader.
  function namesOf(el) {
    const names = [tidy(el.innerText), attribute(el, "aria-label"), attribute(el, "title")];
    if (el.localName === "input") {
      names.push(["checkbox", "radio"].includes(el.type) ? "" : tidy(el.value), attribute(el, "alt"));
      names.push(...[...(el.labels || [])].map(labelText));
    }
    const picture = el.querySelector("img[alt], svg[aria-label], svg > title");
    if (picture) {
      names.push(tidy(picture.textContent) || attribute(picture, "alt") || attribute(picture, "aria-label"));
    }
    return names.filter(Boolean);
  }

  // What to call it in an answer: "Close dialog" rather than the "x" that is on the button.
  function nameOf(el) {
    const names = namesOf(el);
    return names.find((name) => name.length > 2) || names[0] || "";
  }

  // A label is often wrapped around its field, whose choices are not part of the name.
  function labelText(label) {
    if (!label) return "";
    const copy = label.cloneNode(true);
    for (const field of copy.querySelectorAll("select, textarea, button")) field.remove();
    return tidy(copy.textContent);
  }

  function labelsOf(el) {
    const by = attribute(el, "aria-labelledby")
      .split(" ")
      .map((id) => id && el.getRootNode().getElementById(id));
    return [
      ...[...(el.labels || []), ...by].map(labelText),
      ...["aria-label", "placeholder", "aria-placeholder", "title", "name", "id"].map((name) =>
        attribute(el, name)
      ),
    ].filter(Boolean);
  }

  // 3 it is called exactly this, 2 it begins with it, 1 it says it somewhere, 0 not at all.
  function closeness(names, want) {
    return Math.max(
      0,
      ...names.map((name) => {
        const said = name.toLowerCase();
        return said === want ? 3 : said.startsWith(want) ? 2 : said.includes(want) ? 1 : 0;
      })
    );
  }

  // The best of `elements` for `text`, or null. "Next" is the button that says so, not the
  // article "What comes next" above it, which used to be clicked because it came first.
  function closest(elements, text, names) {
    const want = tidy(text).toLowerCase();
    if (!want) return null;
    let best = null;
    for (const el of elements) {
      const called = names(el);
      const score = closeness(called, want);
      if (!score) continue;
      const length = Math.min(...called.map((name) => name.length));
      if (!best || score > best.score || (score === best.score && length < best.length)) {
        best = { el, score, length, same: 1 };
      } else if (score === best.score && length === best.length) {
        best.same += 1;
      }
    }
    return best;
  }

  // Small models write what other tools understand: button:contains("Next"), text=Next.
  function saidIn(selector) {
    const said = selector.match(/(?::contains|:has-text|:text(?:-is)?)\(\s*["']?(.*?)["']?\s*\)/);
    return said ? said[1] : (selector.match(/^text\s*=\s*["']?(.*?)["']?$/i) || [])[1] || "";
  }

  function bySelector(selector) {
    try {
      const found = all(selector);
      return found.find(isSeen) || found[0] || null;
    } catch (e) {
      return null; // not CSS
    }
  }

  let found = null; // what the last find…() chose, for the click or the typing that follows

  function findToClick(selector, text) {
    found = selector ? bySelector(selector) : null;
    if (found) return { score: 4, seen: isSeen(found) };
    const said = text || saidIn(selector || "") || (selector ? "" : text);
    let best = said && closest(all(CLICKABLE).filter(isSeen), said, namesOf);
    if (said && !best) {
      // Not marked as anything one can click, but it says so, and may well react.
      const saying = all("body *").filter(
        (el) => isSeen(el) && [...el.childNodes].some((kid) => kid.nodeType === 3 && tidy(kid.data))
      );
      best = closest(saying, said, (el) => [tidy(el.innerText)].filter((name) => name.length < 200));
    }
    if (!best) {
      const names = all(CLICKABLE).filter(isSeen).map(nameOf);
      return { score: 0, there: [...new Set(names.filter(Boolean).map((name) => shorten(name, 50)))] };
    }
    found = best.el;
    return { score: best.score, same: best.same };
  }

  function findToFill(which) {
    found = bySelector(which);
    if (found) return { score: 4, seen: isSeen(found) };
    const fields = all(FIELDS).filter(isSeen);
    const best = closest(fields, saidIn(which) || which, labelsOf);
    if (!best) return { score: 0, there: fields.map((el) => `"${shorten(labelsOf(el)[0] || el.localName, 50)}"`) };
    found = best.el;
    return { score: best.score, same: best.same };
  }

  const describe = (el) => {
    const name = nameOf(el);
    return el.localName + (el.id ? "#" + el.id : "") + (name ? ` "${shorten(name, 60)}"` : "");
  };

  // ---- showing the person what happens ------------------------------------

  // Light on a dark page and dark on a light one: a near-white frame on a white page is none.
  function ink() {
    let el = document.body || document.documentElement;
    let color = "";
    while (el && !color) {
      const own = getComputedStyle(el).backgroundColor;
      if (!/^(transparent|rgba\(.*, 0\))$/.test(own)) color = own;
      el = el.parentElement;
    }
    const [r, g, b] = (color.match(/[\d.]+/g) || [255, 255, 255]).map(Number);
    return r * 0.3 + g * 0.6 + b * 0.1 > 128 ? "23,23,23" : "237,237,237";
  }

  function put(id, css) {
    if (document.getElementById(id)) return document.getElementById(id);
    const style = document.createElement("style");
    style.id = id + "-style";
    style.textContent = css;
    (document.head || document.documentElement).appendChild(style);
    const el = document.createElement("div");
    el.id = id;
    document.documentElement.appendChild(el);
    return el;
  }

  function glow(on) {
    if (!on) {
      for (const id of ["__cag-glow", "__cag-glow-style", "__cag-cursor", "__cag-cursor-style"]) {
        document.getElementById(id)?.remove();
      }
      return;
    }
    const color = ink();
    put(
      "__cag-glow",
      `@keyframes __cagGlowPulse {
         0%, 100% { box-shadow: inset 0 0 0 3px rgba(${color},.8), inset 0 0 36px 4px rgba(${color},.33); }
         50% { box-shadow: inset 0 0 0 3px rgb(${color}), inset 0 0 56px 9px rgba(${color},.53); }
       }
       #__cag-glow { position: fixed; inset: 0; pointer-events: none; z-index: 2147483647;
         animation: __cagGlowPulse 1.6s ease-in-out infinite; }
       @media (prefers-reduced-motion: reduce) {
         #__cag-glow { animation: none; box-shadow: inset 0 0 0 3px rgba(${color},.8); }
       }`
    );
  }

  async function point(x, y) {
    const color = ink();
    const cursor = put(
      "__cag-cursor",
      `#__cag-cursor { position: fixed; width: 26px; height: 26px; pointer-events: none;
         z-index: 2147483647; border-radius: 50%; opacity: 0; left: 50vw; top: 50vh;
         background: radial-gradient(circle, rgb(${color}) 0 30%, rgba(${color},.45) 55%, transparent 72%);
         transform: translate(-50%,-50%); transition: left .36s cubic-bezier(.4,0,.2,1),
         top .36s cubic-bezier(.4,0,.2,1), opacity .2s, transform .18s; }
       #__cag-cursor.on { opacity: 1; }
       #__cag-cursor.click { transform: translate(-50%,-50%) scale(1.65); }
       @media (prefers-reduced-motion: reduce) { #__cag-cursor { transition: opacity .12s !important; } }`
    );
    cursor.style.left = x + "px";
    cursor.style.top = y + "px";
    cursor.classList.add("on");
    await pause(380);
    return cursor;
  }

  // ---- acting -------------------------------------------------------------

  async function goTo(el) {
    el.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
    await pause(90);
    const box = el.getBoundingClientRect();
    return [box.left + box.width / 2, box.top + box.height / 2];
  }

  async function press(el, x, y) {
    const cursor = await point(x, y);
    cursor.classList.add("click");
    setTimeout(() => cursor.classList.remove("click"), 280);
    await pause(170);
    // The whole sequence: some menus open on the first half of a click.
    const at = { bubbles: true, cancelable: true, composed: true, clientX: x, clientY: y, view: window };
    el.dispatchEvent(new PointerEvent("pointerdown", { ...at, pointerId: 1, isPrimary: true }));
    el.dispatchEvent(new MouseEvent("mousedown", at));
    el.focus?.({ preventScroll: true });
    el.dispatchEvent(new PointerEvent("pointerup", { ...at, pointerId: 1, isPrimary: true }));
    el.dispatchEvent(new MouseEvent("mouseup", at));
    // After this has been answered: a click can open a message box, and everything here stands
    // still until somebody closes it.
    leadsTo = "";
    setTimeout(() => {
      let event = null;
      addEventListener("click", (e) => { event = e; }, { capture: true, once: true });
      if (el.click) el.click();
      else el.dispatchEvent(new MouseEvent("click", at));
      const link = el.closest("a[href]");
      if (link && link.target === "_blank" && !event?.defaultPrevented) leadsTo = link.href;
    }, 0);
  }

  // Where the last click would have led, had a hand made it: Chrome opens no new tab for one that
  // a program made. Empty when the page did something else with it.
  let leadsTo = "";
  const newTab = () => leadsTo;

  async function click() {
    const el = found;
    if (el.disabled || el.getAttribute("aria-disabled") === "true") {
      return { ok: false, error: `${describe(el)} is greyed out at the moment` };
    }
    const clicked = describe(el);
    await press(el, ...(await goTo(el)));
    return { ok: true, clicked };
  }

  function elementAt(x, y) {
    let el = document.elementFromPoint(x, y);
    for (let inner = el && shadowOf(el); inner; inner = el && shadowOf(el)) {
      const deeper = inner.elementFromPoint(x, y);
      if (!deeper || deeper === el) break;
      el = deeper;
    }
    return el;
  }

  async function clickAt(x, y) {
    const el = elementAt(x, y);
    if (!el) {
      return { ok: false, error: `(${x}, ${y}) is outside of what the page shows, ${innerWidth} × ${innerHeight}` };
    }
    if (el.localName === "iframe" || el.localName === "frame") {
      // What is in there is another page to Chrome. background.js goes on in that one.
      const box = el.getBoundingClientRect();
      return {
        inside: { src: el.src, width: el.clientWidth, height: el.clientHeight },
        x: x - box.left - el.clientLeft,
        y: y - box.top - el.clientTop,
      };
    }
    const clicked = describe(el);
    await press(el, x, y);
    return { ok: true, clicked };
  }

  // Never type into a credential or payment field. The assistant has no
  // business filling these even when asked: if the value came from the model
  // it is fabricated, and if it came from the page it is being exfiltrated.
  // Refuse at the point of contact rather than trusting every caller upstream.
  const SECRET_AUTOCOMPLETE = [
    "current-password", "new-password", "one-time-code", "cc-number", "cc-csc", "cc-exp", "cc-name",
  ];
  const SECRET_NAME = /pass(word|wd)|passcode|\bpin\b|\botp\b|\bcvv\b|\bcvc\b|card.?number|ssn|social.?security|secret|api.?key|token/;
  const SECRET_LABEL = /pass(word|code)|\bcv[vc]\b|card number|security code|one.time code/;

  function isSecret(el) {
    const type = String(el.type || "").toLowerCase();
    const auto = String(el.getAttribute("autocomplete") || "").toLowerCase().split(/\s+/);
    const name = (String(el.name || "") + " " + String(el.id || "")).toLowerCase();
    return (
      type === "password" ||
      auto.some((token) => SECRET_AUTOCOMPLETE.includes(token)) ||
      SECRET_NAME.test(name) ||
      SECRET_LABEL.test(labelsOf(el).join(" ").toLowerCase())
    );
  }

  const EXAMPLES = {
    date: "2026-12-25", time: "18:30", "datetime-local": "2026-12-25T18:30", month: "2026-12",
    week: "2026-W52", number: "42", range: "42", color: "#1a2b3c",
  };

  function choose(select, value) {
    const options = [...select.options];
    const want = tidy(value).toLowerCase();
    const option =
      options.find((o) => o.value === value) ||
      options.find((o) => tidy(o.text).toLowerCase() === want) ||
      options.find((o) => want && tidy(o.text).toLowerCase().startsWith(want));
    if (!option) {
      const there = options.slice(0, 30).map((o) => `"${shorten(tidy(o.text), 40)}"`);
      return `it has no choice "${value}". It has: ${there.join(", ")}`;
    }
    option.selected = true;
    return "";
  }

  function type(el, value) {
    if (el.localName === "select") return choose(el, value);
    if (el.type === "checkbox" || el.type === "radio") {
      if (el.checked !== /^(true|on|yes|1|checked)$/i.test(value.trim())) el.click();
      return "";
    }
    if (el.isContentEditable) {
      // As if typed, so that the editors of mail and chat sites take it for the text they send.
      getSelection().selectAllChildren(el);
      if (value ? document.execCommand("insertText", false, value) : document.execCommand("delete")) return "";
      el.textContent = value;
      return "";
    }
    if (!("value" in el)) return "one can't type into it";
    el.value = value;
    if (el.value === value || !(el.type in EXAMPLES)) return "";
    return `it only takes something like ${EXAMPLES[el.type]}`;
  }

  async function fill(value, submit) {
    const el = found;
    const called = `"${shorten(labelsOf(el)[0] || el.localName, 60)}"`;
    if (isSecret(el)) {
      return {
        ok: false,
        error:
          `refused: ${called} looks like a password, one-time code or payment field. ` +
          "Cagentic never fills credentials — ask the user to type it.",
      };
    }
    if (el.disabled || el.readOnly) return { ok: false, error: `${called} can't be changed at the moment` };
    await point(...(await goTo(el)));
    el.focus();
    const problem = type(el, value);
    if (problem) return { ok: false, error: `${called}: ${problem}` };
    el.dispatchEvent(new InputEvent("input", { bubbles: true, composed: true, data: value, inputType: "insertText" }));
    el.dispatchEvent(new Event("change", { bubbles: true }));
    if (submit) {
      const enter = { key: "Enter", code: "Enter", keyCode: 13, which: 13, bubbles: true, cancelable: true, composed: true };
      setTimeout(() => {
        const goOn = el.dispatchEvent(new KeyboardEvent("keydown", enter));
        el.dispatchEvent(new KeyboardEvent("keypress", enter));
        if (goOn && el.form) el.form.requestSubmit();
        el.dispatchEvent(new KeyboardEvent("keyup", enter));
      }, 0);
    }
    return { ok: true, filled: called };
  }

  // ---- what there is to click and to fill ---------------------------------

  function things(contains) {
    const want = tidy(contains).toLowerCase();
    const out = [];
    const known = new Set();
    let more = 0;
    for (const el of all(CLICKABLE + "," + FIELDS)) {
      if (!isSeen(el) || el.localName === "label") continue;
      const field = el.matches(FIELDS) && !["checkbox", "radio"].includes(el.type);
      const kind = el.matches("a[href]") ? "link" : field ? "field" : "button";
      const text = shorten(field ? labelsOf(el)[0] || "" : nameOf(el) || labelsOf(el)[0] || "", 100);
      const href = kind === "link" ? el.href : "";
      const key = `${kind} ${href} ${text}`;
      if ((!text && !href) || known.has(key)) continue;
      if (want && !`${text} ${href}`.toLowerCase().includes(want)) continue;
      known.add(key);
      if (out.length < 400) out.push({ kind, text, href });
      else more += 1;
    }
    return { ok: true, links: out, more };
  }

  // ---- moving -------------------------------------------------------------

  function scroll(to, y, selector) {
    if (selector) {
      const el = bySelector(selector);
      if (!el) return { ok: false, error: `there is no ${selector} on this page` };
      el.scrollIntoView({ block: "center", behavior: "instant" });
    } else {
      // Many apps keep the page still and scroll a part of it.
      const parts = [...document.querySelectorAll("main, [role=main], div, section, ul")].filter(
        (el) => el.scrollHeight > el.clientHeight + 200 && el.clientHeight > innerHeight / 2 &&
          /auto|scroll/.test(getComputedStyle(el).overflowY)
      );
      const page = document.scrollingElement || document.documentElement;
      const part = page.scrollHeight > innerHeight + 10 ? page : parts[0] || page;
      const screen = Math.round((part === page ? innerHeight : part.clientHeight) * 0.9);
      const places = { top: 0, up: part.scrollTop - screen, down: part.scrollTop + screen, bottom: part.scrollHeight };
      const place = y ?? places[to || "bottom"];
      if (place === undefined) return { ok: false, error: `it can scroll to: ${Object.keys(places).join(", ")}` };
      part.scrollTo({ top: place, behavior: "instant" });
      const at = Math.round(part.scrollTop);
      const end = Math.max(0, part.scrollHeight - (part === page ? innerHeight : part.clientHeight));
      return { ok: true, scrolled: at >= end - 2 ? "to the end of the page" : `to ${at} of ${end} pixels` };
    }
    return { ok: true, scrolled: `to ${selector}` };
  }

  const size = () => ({ width: innerWidth, height: innerHeight });

  globalThis.cagentic = { read, findToClick, findToFill, click, clickAt, newTab, fill, things, scroll, size, glow };
})();
