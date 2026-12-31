// Cagentic's side panel: the app's own page beside a web page, and a button that adds that web page
// to the message being written there.
//
// The chat in it is the one of the app, in a frame, and not a second one that would have to be
// kept in step. Cagentic lets this extension, and nobody else, show its page.

const $ = (id) => document.getElementById(id);
let app = "";  // where that page is, while it is shown

async function connect() {
  const { page } = await connection();
  const url = `http://127.0.0.1:${page || 8700}/`;
  const runs = await fetch(url, { cache: "no-store" }).then((res) => res.ok, () => false);
  $("frame").style.display = runs ? "block" : "none";
  $("fallback").style.display = runs ? "none" : "flex";
  $("ctxBtn").disabled = !runs;
  if (runs && app !== url) $("frame").src = app = url;
  if (!runs) setTimeout(connect, 2000);
}

// What is selected on the page, or else all of it.
async function pageInFront() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const page = { title: tab.title || "", url: tab.url || "" };
  try {
    const answer = await chrome.runtime.sendMessage({ read: tab.id });
    return answer.problem ? { ...page, problem: answer.problem } : { ...page, ...answer };
  } catch (e) {
    return { ...page, problem: "This page could not be read. Try again." };
  }
}

$("ctxBtn").onclick = async () => {
  $("ctxBtn").disabled = true;
  // The page in the frame shows it above its message box, or says there why it can't be added.
  $("frame").contentWindow.postMessage({ addPage: await pageInFront() }, new URL(app).origin);
  $("ctxBtn").disabled = false;
};

connect();
