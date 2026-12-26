// Where Cagentic is, and how to speak to it. Shared by the worker, the popup and the side panel.

const DEFAULT_PORT = 8765;

// Cagentic writes its port and key into connection.json when it puts this folder in place, so
// nobody has to copy them. Loaded from the source folder there is no such file, and what was
// pasted into the popup counts.
async function connection() {
  // Asked first and every time: Chrome ends a worker that has called no extension API for 30
  // seconds, and this is the one call every round of the worker's loop makes.
  const saved = await chrome.storage.local.get(["port", "token", "browser"]);
  let { browser } = saved;
  if (!browser) {
    browser = crypto.randomUUID();
    await chrome.storage.local.set({ browser });
  }
  try {
    const file = await fetch(chrome.runtime.getURL("connection.json"), { cache: "no-store" });
    const told = await file.json(); // port, usual, token, and page: where the app's page is
    if (told.token) return { ...told, browser, byFile: true };
  } catch (e) { /* no such file */ }
  return { port: saved.port || DEFAULT_PORT, token: saved.token || "", browser, byFile: false };
}

// One request to Cagentic. The key goes with every one of them, or it answers 403.
function ask(to, path, body) {
  return fetch(`http://127.0.0.1:${to.port}${path}`, {
    method: body === undefined ? "GET" : "POST",
    // Otherwise Chrome writes each answer into its cache, with the text that is to be typed into
    // a form, and holds a poll back until it is done with the one before to the same address.
    cache: "no-store",
    headers: {
      "Content-Type": "application/json",
      "X-Cagentic-Token": to.token,
      "X-Cagentic-Browser": to.browser,
      "X-Cagentic-Extension": chrome.runtime.id,
    },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

// Asks the Cagentic that called this browser last. When that was one in a terminal which has been
// closed, the app is still there on the usual port. Leaves the port that answered in `to`.
async function askWhoeverIsThere(to, path) {
  try {
    return await ask(to, path);
  } catch (e) {
    if (!to.usual || to.usual === to.port) throw e;
    to.port = to.usual;
    return ask(to, path);
  }
}
