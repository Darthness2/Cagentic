"""The Models dialog while its answers are slow, late, wrong or missing.

test_browser_smoke.py walks the paths a person takes first, with every answer there at once. This
file is about the rest: a search answered after the next tab was opened, a request that never came
back, a model deleted in a terminal while the dialog is open. That is where the dialog showed
things that weren't so.

One gateway and one browser serve the whole file. Each test gets a fresh page whose model requests
are answered here, so a test decides when an answer arrives instead of waiting for one.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from typing import Any
from urllib.parse import parse_qsl, urlsplit

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from cagentic import gateway as gateway_module  # noqa: E402
from cagentic import model_hub  # noqa: E402
from cagentic.agent import Agent  # noqa: E402
from cagentic.gateway import Gateway  # noqa: E402

PORT = 18960
GB = 10**9

INSTALLED = "/api/models/installed"
LIBRARY = "/api/models/library"
SEARCH = "/api/models/hf/search"
FILES = "/api/models/hf/files"
LOADED = "/api/models/loaded"
LOAD = "/api/models/load"
UNLOAD = "/api/models/unload"
RECOMMENDED = "/api/models/recommended"
PULLS = "/api/models/pulls"
PULL = "/api/models/pull"
USE = "/api/model"
CATALOG = "/api/models/catalog"


def chosen(dialog: Any) -> list[str]:
    """The models that were asked for, whichever chat they are for."""
    return [asked["model"] for path, asked in dialog.asked if path == USE]


class _Client:
    """The chat's model. Nothing here chats; the page only needs one to be selected."""

    def list_models(self) -> list[dict]:
        return [{"name": "test-model"}]


def model(name: str, size: int = 5 * GB, **more: Any) -> dict:
    """A row of the installed list."""
    source = "huggingface" if name.startswith(("hf.co/", "huggingface.co/")) else "ollama"
    return {"name": name, "size": size, "source": source, "params": "8B", "quant": "Q4_K_M", **more}


def repo(name: str, **more: Any) -> dict:
    """A row of the Hugging Face search."""
    owner, short = name.split("/")
    row = {"id": name, "author": owner, "name": short, "downloads": 1200, "likes": 30}
    return {**row, "variants": [], **more}


def file(repo_id: str, label: str, size: int = 2 * GB, **more: Any) -> dict:
    """A row of a repository's file list."""
    row = {"label": label, "model": f"hf.co/{repo_id}:{label}", "files": [f"m-{label}.gguf"]}
    return {**row, "size": size, "split": False, "downloadable": True, "fit": "good", **more}


def pull(name: str, state: str = "running", **more: Any) -> dict:
    """A row of the downloads list."""
    row = {"model": name, "label": name, "state": state, "status": "Downloading", "error": ""}
    return {
        **row,
        "completed": 0,
        "total": 0,
        "detail": "",
        "warning": "",
        "blocked": False,
        **more,
    }


FAMILIES = [
    {"name": "qwen3", "desc": "Alibaba’s general model.", "caps": ["tools"], "sizes": ["4b", "8b"]},
    {"name": "gemma3", "desc": "Google’s open model.", "caps": ["vision"], "sizes": ["4b"]},
]
for _family in FAMILIES:
    _family["url"] = f"https://ollama.com/library/{_family['name']}"


class Dialog:
    """The page, and the answers it gets."""

    def __init__(self, page: Any) -> None:
        self.page = page
        self.errors: list[str] = []
        # path -> the answer, or a function of what was asked. An int is that HTTP status, and
        # None is no answer at all: the connection fails.
        self.says: dict[str, Any] = {
            PULLS: {"pulls": []},
            INSTALLED: {"available": True, "reason": "", "models": [model("llama3.2:3b")]},
            LOADED: {"available": True, "big": False, "models": []},
            RECOMMENDED: {
                "hardware": {"known": True, "summary": "Models up to about 14 GB run well here"},
                "picks": [{"model": "qwen3:8b", "title": "Qwen 3 8B", "role": "best", "caps": []}],
            },
            LIBRARY: lambda q: {
                "results": [
                    f for f in FAMILIES if q["q"].strip().lower().split(":")[0] in f["name"]
                ]
            },
            SEARCH: {"results": [repo("acme/Tiny-GGUF"), repo("other/Big-GGUF")]},
            FILES: lambda q: {"quants": [file(q["repo"], "Q4_K_M")], "recommended": ""},
        }
        self.asked: list[tuple[str, dict]] = []
        self.held: dict[str, list[Any]] = {}
        page.on("pageerror", lambda exc: self.errors.append(str(exc)))
        page.route("**/api/model*/**", self._answer)
        page.route("**/api/model", self._answer)

    def _answer(self, route: Any) -> None:
        url = urlsplit(route.request.url)
        posted = route.request.method == "POST"
        asked = (
            route.request.post_data_json
            if posted
            else dict(parse_qsl(url.query, keep_blank_values=True))
        )
        self.asked.append((url.path, asked))
        if url.path in self.held:
            self.held[url.path].append((route, asked))
        elif url.path in self.says:
            self._send(route, self.says[url.path], asked)
        else:
            route.continue_()

    def _send(self, route: Any, answer: Any, asked: dict) -> None:
        if callable(answer):
            answer = answer(asked)
        if answer is None:
            route.abort("connectionrefused")
        elif isinstance(answer, int):
            route.fulfill(status=answer, json={"error": "the server said no"})
        else:
            route.fulfill(json=answer)

    def hold(self, path: str) -> None:
        """Keep the next answers on this path back until `let_go`."""
        self.held[path] = []

    def wait_held(self, path: str, count: int = 1) -> None:
        self.until(lambda: len(self.held[path]) >= count, f"{count} held request(s) to {path}")

    def let_go(self, path: str, *answers: Any) -> None:
        """Send everything held back, oldest first, with these answers or the usual one."""
        for i, (route, asked) in enumerate(self.held.pop(path)):
            self._send(route, answers[i] if i < len(answers) else self.says[path], asked)

    def let_oldest_go(self, path: str, answer: Any) -> None:
        """Send only the first one held back, and give the page time to take it in."""
        route, asked = self.held[path].pop(0)
        self._send(route, answer, asked)
        self.page.wait_for_timeout(100)

    def until(self, test: Callable[[], Any], what: str, seconds: float = 5) -> None:
        """Wait for something only the test can see (the page forbids eval, so no JS waits)."""
        for _ in range(int(seconds * 50)):
            if test():
                return
            self.page.wait_for_timeout(20)
        raise AssertionError(f"never happened: {what}")

    def wait_for_request(self, path: str, count: int = 1) -> None:
        def seen() -> bool:
            return sum(1 for p, _ in self.asked if p == path) >= count

        self.until(seen, f"{count} request(s) to {path}")

    def open(self, tab: str = "") -> None:
        self.page.click("#sidebarModelsBtn")
        if tab:
            self.page.click(f"#mbTab{tab}")

    def paste(self, text: str) -> None:
        """Put *text* in the search box the way Ctrl+V does (that event says it was a paste)."""
        self.page.evaluate(
            """text => { const box = document.querySelector('#mbSearch'); box.focus(); box.value = text;
              const how = { bubbles: true, inputType: 'insertFromPaste' };
              box.dispatchEvent(new InputEvent('input', how)); }""",
            text,
        )

    def choose(self, name: str) -> None:
        """Make *name* the model in use, as the gateway's list says it."""
        row = {"spec": name, "name": name, "size": 2 * GB, "fit": "good"}
        groups = [{"id": "local", "label": "On this computer", "models": [row]}]
        self.says[CATALOG] = {"active": name, "groups": groups}
        self.page.evaluate("loadModelCatalog()")

    def rows(self) -> list[str]:
        return self.page.locator("#mbList .mb-row-title").all_inner_texts()

    def delete(self) -> None:
        """Delete the first installed model, which is in the menu behind its three dots."""
        self.page.click("#mbList [data-dots]")
        self.page.click("#ctxMenu [data-do=delete]")
        self.page.click("#confirmOk")


@pytest.fixture(scope="module")
def browser(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Any, int]]:
    folder = tmp_path_factory.mktemp("dialog")
    patch = pytest.MonkeyPatch()
    patch.setenv("XDG_CONFIG_HOME", str(folder / "config"))
    patch.setenv("CAGENTIC_WORKSPACE_ROOTS", str(folder))
    patch.setattr(gateway_module, "_warm_model_cache", lambda _cfg: None)
    gw = Gateway(Agent(_Client(), "test-model", folder), {"gateway": {"port": PORT}}, port=PORT)
    assert gw.start()
    try:
        with sync_api.sync_playwright() as p:
            exe = os.environ.get("CAGENTIC_E2E_CHROMIUM") or None
            chromium = p.chromium.launch(executable_path=exe)
            yield chromium, gw.port
            chromium.close()
    finally:
        gw.stop()
        patch.undo()


@pytest.fixture()
def dialog(browser: tuple[Any, int]) -> Iterator[Dialog]:
    chromium, port = browser
    page = chromium.new_page()
    page.set_default_timeout(5000)
    models = Dialog(page)
    page.goto(f"http://127.0.0.1:{port}/")
    page.wait_for_selector("#input:enabled")  # by then it has its settings, too
    yield models
    for held in models.held.values():  # none of these may reach the gateway the next test uses
        for route, _ in held:
            route.abort()
    page.unroute_all(behavior="ignoreErrors")
    page.close()
    assert models.errors == []


# -- an answer that belongs to another tab ------------------------------------------


def test_a_search_typed_just_before_changing_tab_stays_in_its_own_tab(dialog: Dialog) -> None:
    """The pause before a search ran its timer on whatever tab was open by then, so Installed
    listed the Ollama library as if all of it were on this computer."""
    dialog.open("Hf")
    dialog.page.locator("#mbSearch").press_sequentially("qwen", delay=5)
    dialog.page.click("#mbTabInstalled")
    dialog.page.wait_for_selector("#mbList .mb-installed")
    dialog.page.wait_for_timeout(450)
    assert dialog.rows() == ["Llama 3.2 3B"]
    dialog.page.click("#mbTabHf")
    dialog.until(lambda: (SEARCH, {"q": "qwen", "sort": "trending"}) in dialog.asked, "the search")

    # One that was asked already belongs there too: its answer took the installed models' place.
    dialog.hold(LIBRARY)
    dialog.page.click("#mbTabLib")
    dialog.wait_for_request(LIBRARY)
    dialog.page.click("#mbTabInstalled")
    dialog.until(lambda: dialog.rows() == ["Llama 3.2 3B"], "the installed models")
    dialog.let_go(LIBRARY)
    dialog.page.wait_for_timeout(300)
    assert dialog.rows() == ["Llama 3.2 3B"]


def test_magnitudes_version_stands_out_and_says_why(dialog: Dialog) -> None:
    """Mete, Dec 2026: "right now it just looks like any other lab's version"."""
    own = "magnitudedev/Glimmer-30B-Magnitude"
    spec = f"magnitude:hf:{own}/EQ3/g-EQ3.gguf"
    why = [
        {"kind": "fits", "title": "Fits your graphics card", "text": "EQ3 takes 12.1 GB."},
        {"kind": "helper", "title": "A helper guesses ahead", "text": "Quicker."},
    ]
    dialog.says[SEARCH] = {
        "results": [repo("acme/Glimmer-30B-GGUF", variants=[repo(own, for_magnitude=True)])]
    }
    dialog.says[FILES] = lambda q: (
        {
            "quants": [file(own, "EQ3", 12 * GB, model=spec, hint="3-bit")],
            "recommended": spec,
            "why": why,
        }
        if q["repo"] == own
        else {"quants": [file(q["repo"], "Q4_K_M")], "recommended": "", "why": []}
    )
    pulls = "/api/models/pull"
    dialog.says[pulls] = {"needs_setup": True, "update": True, "pulls": []}
    dialog.open("Hf")
    page = dialog.page
    row = page.locator("#mbList button.mb-row")
    row.wait_for()
    assert "also from Magnitude" in row.inner_text()
    row.click()
    page.click("#mbMagnitude .mb-magnitude")
    page.wait_for_selector(".mb-why li")
    assert page.locator(".mb-why li").count() == 2
    assert "3-bit" in page.locator("#mbQuants").inner_text()
    assert page.locator("#mbMagnitude .mb-magnitude").count() == 0  # it is the one that is open
    page.locator("#mbQuants .mb-quant-action button").first.click()
    page.get_by_role("button", name="Update and download").click()
    dialog.until(lambda: any(p == pulls and a.get("setup") for p, a in dialog.asked), "the yes")
    page.wait_for_timeout(300)  # the files are asked for once more, and the page closes after this


def test_magnitudes_versions_are_one_click_away(dialog: Dialog) -> None:
    dialog.open("Hf")
    dialog.page.click("[data-magnitude]")
    dialog.until(lambda: any(a.get("q") == "magnitudedev" for _, a in dialog.asked), "the search")


def test_the_words_go_along_to_the_other_search(dialog: Dialog) -> None:
    """ "gpt-oss 120b" was typed under Hugging Face, and a look at Ollama's library for the same model
    began with an empty box."""
    page, box = dialog.page, dialog.page.locator("#mbSearch")

    def words(tab: str) -> str:
        page.click(f"#mbTab{tab}")
        return box.input_value()

    dialog.open("Hf")
    box.fill("qwen3")
    assert words("Lib") == "qwen3"
    page.locator("#mbList .mb-row-title", has_text="Qwen3").wait_for()
    # They are only lent: what is typed next goes along, too.
    assert words("Hf") == "qwen3"
    box.fill("gemma3")
    assert words("Lib") == "gemma3"
    page.locator("#mbList .mb-row-title", has_text="Gemma 3").wait_for()
    # What was typed here belongs here, and the other tab keeps its own.
    box.fill("gemma")
    assert (words("Hf"), words("Lib"), words("Installed"), words("Lib")) == (
        "gemma3",
        "gemma",
        "",
        "gemma",
    )
    # A name that is looked for in one tab is no loan either.
    page.evaluate("findModel('qwen3:8b')")
    assert (box.input_value(), words("Hf"), words("Lib")) == ("qwen3:8b", "gemma3", "qwen3:8b")


def test_an_answer_that_comes_while_somebody_types_is_not_kept_for_the_new_words(
    dialog: Dialog,
) -> None:
    """What was found for an empty box was kept as what "qwen" had found, and coming back to the tab
    showed that instead of searching."""
    dialog.hold(SEARCH)
    dialog.open("Hf")
    dialog.wait_for_request(SEARCH)
    dialog.page.locator("#mbSearch").press_sequentially("qwen", delay=5)
    dialog.let_go(SEARCH)
    dialog.page.wait_for_selector("#mbList .mb-row:not(.mb-skel)")
    dialog.page.click("#mbTabInstalled")
    dialog.page.click("#mbTabHf")
    dialog.until(lambda: (SEARCH, {"q": "qwen", "sort": "trending"}) in dialog.asked, "the search")


def test_home_and_end_go_to_the_first_and_the_last_tab(dialog: Dialog) -> None:
    # As in Settings, whose sections did that already.
    page = dialog.page
    dialog.open("Lib")
    page.focus("#mbTabLib")
    for key, tab in (
        ("End", "installed"),
        ("ArrowRight", "recommended"),
        ("ArrowLeft", "installed"),
    ):
        page.keyboard.press(key)
        assert page.evaluate("[mb.tab, document.activeElement.dataset.tab]") == [tab, tab], key
    page.keyboard.press("Home")
    assert page.evaluate("[mb.tab, document.activeElement.dataset.tab]") == ["recommended"] * 2


def test_grey_boxes_say_what_they_wait_for(dialog: Dialog) -> None:
    """With Hugging Face slow the window was seven grey bars for up to half a minute, without a word
    about whom it waits for, or whether it still does."""
    page, slow = dialog.page, "Hugging Face is slow to answer"
    dialog.hold(SEARCH)
    dialog.open("Hf")
    dialog.wait_held(SEARCH)
    page.wait_for_timeout(1000)
    assert slow not in page.inner_text("#mbList")  # a moment is nothing to talk about
    sync_api.expect(page.locator("#mbList")).to_contain_text(slow)
    dialog.hold(FILES)
    dialog.let_go(SEARCH)
    page.click("#mbList .mb-row:has-text('Tiny')")
    assert slow not in page.inner_text("#mbList")
    sync_api.expect(page.locator("#mbQuants")).to_contain_text(slow)
    dialog.let_go(FILES)
    sync_api.expect(page.locator("#mbQuants [data-pull]")).to_be_visible()
    assert slow not in page.inner_text("#mbDetail")


def test_the_menu_does_not_give_a_model_a_second_size(dialog: Dialog) -> None:
    """ "Qwen4 35B A3B" said "56B parameters" under the pointer: its file holds a table beside the
    model, and Ollama counts all of it. The name says how big a model is; most people know no other
    number, and two of them read like a mistake."""
    rows = [
        {
            "spec": "ollama:qwen4:35b-a3b",
            "name": "qwen4:35b-a3b",
            "params": "56B",
            "quant": "Q4_K_M",
        },
        {"spec": "ollama:phi4:latest", "name": "phi4:latest", "params": "14.7B", "quant": "Q4_K_M"},
    ]
    dialog.says[CATALOG] = {
        "active": "ollama:phi4:latest",
        "groups": [{"id": "local", "label": "On this computer", "models": rows}],
    }
    dialog.page.click("#modelSwitch")
    row = dialog.page.locator("#mmList .mm-item")
    sync_api.expect(row).to_have_count(2)
    tips = {tip.split("\n")[0]: tip for tip in (r.get_attribute("title") for r in row.all())}
    assert "56B" not in tips["qwen4:35b-a3b"] and "Q4_K_M" in tips["qwen4:35b-a3b"]
    assert "14.7B parameters" in tips["phi4:latest"]


def test_a_tab_whose_answer_is_late_shows_nothing_of_the_tab_before(dialog: Dialog) -> None:
    """The library left the last tab's rows on screen until it answered: installed models with Use
    and Delete under a library heading. Redrawn meanwhile, it read Hugging Face rows as families and
    the script stopped there."""
    dialog.open("Installed")
    dialog.page.wait_for_selector("#mbList .mb-installed")
    dialog.hold(LIBRARY)
    dialog.page.click("#mbTabLib")
    dialog.wait_for_request(LIBRARY)
    assert dialog.rows() == []
    assert dialog.page.locator("#mbList .mb-skel").count() > 0
    dialog.let_go(LIBRARY)
    dialog.until(lambda: dialog.rows() == ["Qwen3", "Gemma 3"], "the library's own rows")

    # Left before its search was made, so the library has to ask when it is opened again.
    dialog.page.evaluate(
        """() => { const box = document.querySelector('#mbSearch'); box.value = 'gem';
          box.dispatchEvent(new InputEvent('input', { bubbles: true }));
          document.querySelector('#mbTabHf').click(); }"""
    )
    dialog.until(lambda: "Tiny" in dialog.rows(), "Hugging Face's rows")
    dialog.hold(LIBRARY)
    dialog.page.click("#mbTabLib")
    dialog.wait_for_request(LIBRARY, 2)
    dialog.says[PULLS] = {"pulls": [pull("gemma3:4b")]}  # any change redraws the open tab
    dialog.page.wait_for_selector("#mbDownloads .mb-dl", timeout=8000)
    assert dialog.rows() == []
    dialog.let_go(LIBRARY)
    dialog.until(lambda: dialog.rows() == ["Gemma 3"], "the library's own rows")


# -- how much is asked at once --------------------------------------------------------


def _on_their_way(page: Any) -> set[Any]:
    """The page's requests that have no answer yet."""
    flying: set[Any] = set()
    page.on("request", flying.add)
    for over in ("requestfinished", "requestfailed"):
        page.on(over, flying.discard)
    return flying


def test_a_search_typed_letter_by_letter_waits_for_one_answer(dialog: Dialog) -> None:
    """The browser has six connections to the app. With Hugging Face taking ten seconds, each pause
    in typing took another one, also after the window was closed, and the next click or message
    waited until one was free."""
    page, flying = dialog.page, _on_their_way(dialog.page)
    dialog.hold(SEARCH)
    dialog.open("Hf")
    for n, letter in enumerate("qwen3", start=2):
        page.locator("#mbSearch").press_sequentially(letter)
        dialog.wait_held(SEARCH, n)
    # The page has let go of the one before by now, but the browser says so a moment later.
    for _ in range(150):
        searches = [r.url for r in flying if SEARCH in r.url]
        if len(searches) == 1:
            break
        page.wait_for_timeout(30)
    assert len(searches) == 1 and "q=qwen3&" in searches[0]

    page.keyboard.press("Escape")
    dialog.until(lambda: not any(SEARCH in r.url for r in flying), "the end of the last one")
    dialog.let_go(SEARCH)
    dialog.page.click("#sidebarModelsBtn")  # and it looks again for what is still in the box
    dialog.until(lambda: "Tiny" in dialog.rows(), "what was found")


def test_a_download_is_followed_after_an_answer_that_never_came(dialog: Dialog) -> None:
    """A connection can die without a word, as when the computer slept. The question about downloads
    waited for it for ever, and the bar stood still until the window was opened again."""
    page = dialog.page
    page.evaluate("mem.patience = 400")
    dialog.says[PULLS] = {"pulls": [pull("qwen3:8b", completed=1 * GB, total=4 * GB)]}
    page.evaluate("mbPoll()")
    dialog.until(lambda: "25%" in page.inner_text("#sidebarPullBadge"), "its progress")
    dialog.hold(PULLS)
    dialog.wait_held(PULLS)
    del dialog.held[PULLS]  # that one is never answered
    dialog.says[PULLS] = {"pulls": [pull("qwen3:8b", completed=2 * GB, total=4 * GB)]}
    dialog.until(lambda: "50%" in page.inner_text("#sidebarPullBadge"), "the next look")


def test_a_window_nobody_sees_asks_next_to_nothing(dialog: Dialog) -> None:
    """Closed to the tray with the Models window open, the page went on asking every four seconds
    for days. Coming back asks at once, and asks once."""
    page = dialog.page
    page.evaluate(
        """() => { window.away = false; Object.defineProperty(document, 'hidden', { get: () => window.away });
          window.go = away => { window.away = away; document.dispatchEvent(new Event('visibilitychange'));
            if (!away) window.dispatchEvent(new Event('focus')); }; }"""
    )
    dialog.open("Installed")
    page.wait_for_selector("#mbList .mb-installed")
    page.evaluate("go(true)")
    page.wait_for_timeout(4300)  # the last look planned while it was in sight
    del dialog.asked[:]
    page.wait_for_timeout(4500)
    assert dialog.asked == []

    page.evaluate("go(false)")
    page.wait_for_timeout(500)
    asked = [path for path, _ in dialog.asked]
    assert [asked.count(path) for path in (LOADED, PULLS, INSTALLED, CATALOG)] == [1, 1, 1, 1]


# -- an answer that never came ------------------------------------------------------


def test_a_request_that_failed_says_so_and_offers_to_ask_again(dialog: Dialog) -> None:
    """A lost connection was drawn as an empty answer: "Not in the curated list", "This computer's
    memory couldn't be read", "Failed to fetch". Each sent people looking in the wrong place."""
    paths = {"Rec": RECOMMENDED, "Lib": LIBRARY, "Hf": SEARCH}
    usual = {path: dialog.says[path] for path in paths.values()}
    dialog.says.update(dict.fromkeys(usual))
    dialog.open()
    empty = dialog.page.locator("#modelsModal .mb-empty")
    for tab, path in paths.items():
        dialog.page.click(f"#mbTab{tab}")
        empty.wait_for()
        assert "Cagentic isn’t responding" in empty.inner_text()
        dialog.says[path] = usual[path]
        empty.get_by_role("button", name="Try again").click()
        empty.wait_for(state="hidden")
    dialog.until(lambda: dialog.rows() == ["Tiny", "Big"], "the search's rows")


def test_an_answer_with_nothing_in_it_is_no_answer(dialog: Dialog) -> None:
    """Grey bars for ever in two tabs, "Cannot read properties of null" in the other two."""
    page = dialog.page
    page.route(
        "**/api/models/**",
        lambda route: route.fulfill(body="null", content_type="application/json"),
    )
    dialog.open()
    for tab in ("Rec", "Hf", "Lib", "Installed"):
        page.click(f"#mbTab{tab}")
        page.wait_for_selector("#modelsModal .mb-empty button:has-text('Try again')")
        assert "answer couldn’t be read" in page.inner_text("#modelsModal .mb-empty")
        assert page.locator("#modelsModal .mb-skel").count() == 0


def test_suggestions_stay_when_a_later_request_for_them_fails(dialog: Dialog) -> None:
    dialog.open()
    dialog.page.wait_for_selector(".mb-pick")
    dialog.says[RECOMMENDED] = None
    dialog.page.click("#mbTabInstalled")
    dialog.page.click("#mbTabRec")
    dialog.wait_for_request(RECOMMENDED, 2)
    dialog.page.wait_for_timeout(100)
    assert dialog.page.locator(".mb-pick").count() == 1


@pytest.mark.parametrize(
    ("hardware", "heading", "lead", "eyebrow"),
    [
        (
            {"known": True, "comfortable": 9 * GB, "dedicated": True}
            | {
                "summary": "Models up to about 9 GB run well here, and mixtures of experts to 55 GB"
            },
            "Recommended for this computer",
            "Models up to about 9 GB run well here, and mixtures of experts to 55 GB.",
            "Best for this computer",
        ),
        (
            {"known": False, "summary": "This computer's memory couldn't be read"},
            "Models to start with",
            "This computer’s memory couldn’t be read. These run on almost any computer.",
            "A safe start",
        ),
        (
            {"known": False}
            | {
                "summary": "Your models run on another computer, so what fits there isn't known",
            },
            "Models to start with",
            "Your models run on another computer, so what fits there isn’t known."
            " These run on almost any computer.",
            "A safe start",
        ),
    ],
)
def test_the_sentence_above_the_suggestions_is_the_servers(
    dialog: Dialog, hardware: dict, heading: str, lead: str, eyebrow: str
) -> None:
    """The page made its own from one number: "Models up to about 9 GB run well here. Bigger ones may
    still load, slowly", right above a 36 GB one that "Runs well". With Ollama on another computer it
    said that this one's memory couldn't be read, and still called one the best for this computer."""
    dialog.says[RECOMMENDED] = {**dialog.says[RECOMMENDED], "hardware": hardware}
    dialog.open()
    dialog.page.wait_for_selector(".mb-pick")
    assert dialog.page.inner_text(".mb-hw h3") == heading
    assert dialog.page.inner_text(".mb-hw p") == lead
    assert dialog.page.inner_text(".mb-pick .mb-eyebrow") == eyebrow


def test_the_best_model_for_this_computer_is_shown_when_it_is_here_already(dialog: Dialog) -> None:
    """It was left out without a word, and the second best headed the page."""
    dialog.says[INSTALLED]["models"] = [model("qwen3:8b"), model("llama3.2:3b")]
    dialog.says[RECOMMENDED] = {
        **dialog.says[RECOMMENDED],
        "best_installed": "qwen3:8b",
        "picks": [{"model": "gemma3:4b", "role": "alt", "caps": []}],
    }
    dialog.open()
    cards = dialog.page.locator(".mb-pick")
    sync_api.expect(cards).to_have_count(2)
    says = [line for line in cards.first.inner_text().splitlines() if line]
    assert says[:2] == ["Best for this computer", "Qwen3 8B"]
    assert says[2:] == ["You already have the model that suits this computer best.", "5 GB", "Use"]
    assert "lead" in cards.first.get_attribute("class")
    assert "lead" not in cards.last.get_attribute("class")
    dialog.says[USE] = lambda asked: {"model": asked["model"], "models": ["qwen3:8b"]}
    cards.first.get_by_role("button", name="Use Qwen3 8B").click()
    dialog.until(lambda: "qwen3:8b" in chosen(dialog), "it was chosen")


def test_a_best_model_that_is_deleted_is_a_suggestion_again(dialog: Dialog) -> None:
    has = {"available": True, "reason": "", "models": [model("qwen3:8b"), model("llama3.2:3b")]}
    dialog.says[INSTALLED] = has
    alone = {**dialog.says[RECOMMENDED], "best_installed": "qwen3:8b", "picks": []}
    again = dialog.says[RECOMMENDED]
    dialog.says[RECOMMENDED] = alone
    dialog.open()
    dialog.page.wait_for_selector(".mb-pick [data-use]")
    assert dialog.page.locator(".mb-empty").count() == 0  # one is shown, so there is no "nothing"
    dialog.says[INSTALLED] = {**has, "models": [model("llama3.2:3b")]}
    dialog.says[RECOMMENDED] = again
    dialog.page.evaluate("mbRefreshInstalled()")
    dialog.page.wait_for_selector(".mb-pick [data-pull='qwen3:8b']")


def test_a_computer_too_small_for_any_model_is_shown_another_way(dialog: Dialog) -> None:
    """The page sent people to the library and to Hugging Face, where nothing runs well either."""
    dialog.says[RECOMMENDED] = {
        "hardware": {
            "known": True,
            "summary": "This computer has too little memory for local models",
        },
        "picks": [],
        "best_installed": "",
    }
    dialog.open()
    empty = dialog.page.locator(".mb-empty")
    assert "ChatGPT or Claude" in empty.inner_text()
    empty.get_by_role("button", name="Use ChatGPT or Claude").click()
    dialog.page.wait_for_selector("#settingsModal:not(.hidden) #setOpenaiKey")
    assert dialog.page.locator("#modelsModal").get_attribute("class").find("hidden") > 0


def test_getting_models_begins_with_what_runs_here(dialog: Dialog) -> None:
    """ "Get models" opened the tab somebody had been on last: after tidying up, the installed list."""
    tab = dialog.page.locator("#modelsModal [role=tab][aria-selected=true]")
    for way in ("menu", "settings", "palette"):
        dialog.open("Installed")
        dialog.page.keyboard.press("Escape")
        if way == "menu":
            dialog.page.click("#modelSwitch")
            dialog.page.click("#mmBrowse")
        elif way == "settings":
            dialog.page.evaluate("openSettings('models')")
            dialog.page.click("#stBrowseModels")
        else:
            dialog.page.keyboard.press("Control+k")
            dialog.page.wait_for_selector("#paletteInput:focus")
            dialog.page.keyboard.type("get models")
            dialog.page.keyboard.press("Enter")
        sync_api.expect(tab).to_have_attribute("data-tab", "recommended")
        dialog.page.keyboard.press("Escape")
    # The sidebar's own button goes back to where one was.
    dialog.open("Installed")
    dialog.page.keyboard.press("Escape")
    dialog.open()
    sync_api.expect(tab).to_have_attribute("data-tab", "installed")


def test_the_installed_list_never_guesses_before_it_has_an_answer(dialog: Dialog) -> None:
    """Until the first answer came, Installed said "No local models yet" and an installed model was
    offered for download; when none came at all it said "Ollama isn't running"."""
    dialog.page.evaluate("() => { state.settings.models = ['qwen3:8b']; }")  # what the menu lists
    dialog.hold(INSTALLED)
    dialog.open()
    card = dialog.page.locator(".mb-pick")
    card.wait_for()
    assert card.get_by_role("button", name="Use").count() == 1
    dialog.page.click("#mbTabInstalled")
    assert dialog.page.locator("#mbList .mb-skel").count() > 0
    assert dialog.page.locator("#mbList .mb-empty").count() == 0

    empty = dialog.page.locator("#mbList .mb-empty")
    dialog.let_go(INSTALLED, *[None] * 9)
    empty.wait_for()
    assert "Your models couldn’t be listed" in empty.inner_text()
    assert "Ollama" not in empty.inner_text()
    empty.get_by_role("button", name="Try again").click()
    dialog.until(lambda: dialog.rows() == ["Llama 3.2 3B"], "the installed models")

    dialog.says[INSTALLED] = None
    dialog.page.click("#mbTabRec")
    dialog.page.click("#mbTabInstalled")
    dialog.page.wait_for_timeout(150)
    assert dialog.rows() == ["Llama 3.2 3B"]  # what was known a moment ago still is


def test_an_ollama_that_hangs_is_named_where_its_models_would_be(dialog: Dialog) -> None:
    """Installed showed grey bars for as long as Ollama hung, without a word."""
    page = dialog.page
    dialog.says[LOADED] = {"available": False, "ollama": "slow", "big": False, "models": []}
    dialog.hold(INSTALLED)
    dialog.open("Installed")
    page.evaluate("memPoll()")
    dialog.until(lambda: page.evaluate("mem.slowSince") > 0, "a slow Ollama")
    assert page.locator("#mbList .mb-skel").count() > 0  # one slow answer says nothing
    page.evaluate("mem.slowSince-=9000; memPoll()")
    empty = page.locator("#mbList .mb-empty")
    sync_api.expect(empty).to_contain_text("Ollama isn\u2019t answering")
    there = {"available": True, "reason": "", "models": [model("llama3.2:3b")]}
    dialog.let_go(INSTALLED, *[there] * 9)
    dialog.until(lambda: dialog.rows() == ["Llama 3.2 3B"], "the installed models")


# -- the engine changes behind the dialog's back -----------------------------------


def test_a_model_removed_or_added_elsewhere_is_noticed_while_the_dialog_is_open(
    dialog: Dialog,
) -> None:
    """`ollama rm` in a terminal, or a delete in another window, left the model listed with Use and
    Delete for as long as the dialog stayed open."""
    dialog.page.clock.install()
    dialog.open("Installed")
    dialog.until(lambda: dialog.rows() == ["Llama 3.2 3B"], "the installed models")
    dialog.says[INSTALLED] = {"available": True, "models": [model("qwen3:8b"), model("phi4:14b")]}
    dialog.page.clock.run_for(25_000)
    dialog.until(lambda: dialog.rows() == ["Qwen3 8B", "Phi 4 14B"], "the new list")
    assert dialog.page.inner_text("#mbInstalledCount") == "2"

    # Coming back to the window is when it is most likely to have changed.
    dialog.says[INSTALLED] = {"available": True, "models": [model("qwen3:8b")]}
    dialog.page.evaluate("() => { window.dispatchEvent(new Event('focus')); }")
    dialog.until(lambda: dialog.rows() == ["Qwen3 8B"], "the new list")

    dialog.page.click("#modelsClose")
    dialog.page.clock.run_for(5_000)  # the two looks that were already due
    dialog.page.wait_for_timeout(100)
    before = len(dialog.asked)
    for _ in range(24):  # two minutes, in steps in which a request still gets its answer
        dialog.page.clock.run_for(5_000)
        dialog.page.wait_for_timeout(30)
    # Closed, with nothing downloading. The header still follows its own model.
    assert not {path for path, _ in dialog.asked[before:]} & {INSTALLED, PULLS, RECOMMENDED}
    dialog.page.evaluate("() => { window.dispatchEvent(new Event('focus')); }")
    dialog.page.wait_for_timeout(100)
    # A download can have been started in another window, so that is asked once.
    asked = [path for path, _ in dialog.asked[before:]]
    assert asked.count(PULLS) == 1 and not {*asked} & {INSTALLED, RECOMMENDED}


def test_ollama_stopped_or_started_later_is_noticed_while_the_dialog_is_open(
    dialog: Dialog,
) -> None:
    dialog.page.clock.install()
    here = dialog.says[INSTALLED]
    dialog.says[RECOMMENDED]["picks"][0]["model"] = "llama3.2:3b"
    dialog.open("Installed")
    dialog.until(lambda: dialog.rows() == ["Llama 3.2 3B"], "the installed models")
    dialog.says[INSTALLED] = {"available": False, "reason": "nothing there", "models": []}
    dialog.says[LOADED] = {"available": False, "big": False, "models": []}
    dialog.page.clock.run_for(5_000)
    dialog.page.wait_for_selector("#mbList .mb-empty:has-text('Ollama isn’t running')")
    assert dialog.rows() == []

    # Off is not uninstalled: the model isn't offered for download again, and isn't usable either.
    dialog.page.click("#mbTabRec")
    foot = dialog.page.locator(".mb-pick-foot")
    dialog.until(lambda: foot.inner_text() == "Installed", "no Download button")

    dialog.says[INSTALLED] = here
    dialog.page.clock.run_for(5_000)
    dialog.until(lambda: foot.inner_text() == "Use", "the model can be used again")


# -- answers that arrive in the wrong order -----------------------------------------


def test_a_late_poll_cannot_hide_a_download_that_just_started(dialog: Dialog) -> None:
    """The poll that was already on its way when Download was pressed answered "no downloads", and
    the new row vanished until the next one."""
    dialog.open()
    dialog.page.wait_for_selector(".mb-pick")
    dialog.hold(PULLS)
    dialog.wait_held(PULLS)
    dialog.says[PULL] = {"pull": pull("qwen3:8b"), "pulls": [pull("qwen3:8b")]}
    dialog.page.click(".mb-pick [data-pull]")
    row = dialog.page.locator("#mbDownloads .mb-dl")
    row.wait_for(state="attached")
    dialog.let_oldest_go(PULLS, {"pulls": []})
    assert row.count() == 1
    assert dialog.page.locator(".mb-pick .mb-inline-progress").count() == 1


def test_a_late_list_cannot_bring_a_deleted_model_back(dialog: Dialog) -> None:
    dialog.open("Installed")
    dialog.until(lambda: dialog.rows() == ["Llama 3.2 3B"], "the installed models")
    dialog.hold(INSTALLED)
    dialog.page.evaluate("() => { window.dispatchEvent(new Event('focus')); }")
    dialog.wait_held(INSTALLED)
    dialog.says["/api/models/delete"] = {"available": True, "models": []}
    dialog.delete()
    dialog.page.wait_for_selector("#mbList .mb-empty:has-text('No models yet')")
    dialog.let_oldest_go(INSTALLED, dialog.says[INSTALLED])  # the list from before the delete
    assert dialog.page.inner_text("#mbInstalledCount") == ""
    dialog.page.evaluate("mbRerender()")  # with nothing to filter there is no box to type in
    assert dialog.rows() == []


def test_a_model_being_deleted_says_so_at_once(dialog: Dialog) -> None:
    """Thirteen seconds on a busy computer in which the row stood there with Load, Use and Delete, as
    if nothing had been pressed. The natural thing was to press again."""
    dialog.says[INSTALLED]["models"] = [model("llama3.2:3b"), model("qwen3:8b")]
    dialog.open("Installed")
    row = dialog.page.locator('#mbList [data-row="llama3.2:3b"]')
    sync_api.expect(row.get_by_role("button", name="Use Llama")).to_be_visible()
    dialog.hold("/api/models/delete")
    dialog.delete()
    sync_api.expect(row).to_contain_text("Deleting…")
    assert row.locator("button:visible").count() == 0
    # Drawn again meanwhile, it still says so. The other one can be used.
    dialog.page.evaluate("mbRefreshInstalled()")
    dialog.page.select_option("#mbOrder", "size")
    sync_api.expect(row).to_contain_text("Deleting…")
    assert dialog.page.locator('#mbList [data-row="qwen3:8b"] [data-use]').count() == 1
    dialog.page.click("#mbTabRec")
    dialog.page.click("#mbTabInstalled")
    sync_api.expect(row).to_contain_text("Deleting…")
    # It didn't work: the row is as it was, and the reason is said.
    dialog.wait_held("/api/models/delete")
    dialog.let_go("/api/models/delete", {"error": "This model is writing a reply."})
    sync_api.expect(row.get_by_role("button", name="Use Llama")).to_be_visible()
    sync_api.expect(dialog.page.locator("#mbToast.show")).to_have_text(
        "This model is writing a reply."
    )
    # The keyboard is somewhere it can go on from, all the while.
    assert dialog.page.evaluate("$('#modelsModal').contains(document.activeElement)")


def test_the_same_model_downloaded_again_in_another_window_is_noticed(dialog: Dialog) -> None:
    """A finished model was remembered by name, so its second download ended without a word and the
    buttons kept offering it."""
    name = "qwen3:8b"
    dialog.page.clock.install()
    dialog.open()
    foot = dialog.page.locator(".mb-pick-foot")
    for _ in range(2):
        dialog.says[INSTALLED] = {"available": True, "models": []}
        dialog.says[PULLS] = {"pulls": [pull(name)]}
        dialog.page.clock.run_for(4_000)
        dialog.page.wait_for_selector(".mb-pick .mb-inline-progress")
        dialog.says[INSTALLED] = {"available": True, "models": [model(name)]}
        dialog.says[PULLS] = {"pulls": [pull(name, "done")]}
        dialog.page.clock.run_for(1_000)
        dialog.until(lambda: foot.inner_text() == "Use", "the finished model")
        dialog.page.wait_for_selector("#mbDownloads .mb-dl-done")
        dialog.says[PULLS] = {"pulls": []}
        dialog.page.clock.run_for(5_000)


# -- the downloads bar --------------------------------------------------------------


def test_a_finished_row_says_the_newest_thing_the_server_said(dialog: Dialog) -> None:
    """An ended download kept the words it had ended with: only a change of state redrew the bar,
    not a change of words."""
    row = pull("llama3.2:3b", "done", status="Ready to use")
    dialog.says[PULLS] = {"pulls": [row]}
    dialog.page.clock.install()
    dialog.open("Hf")
    said = dialog.page.locator("#mbDownloads .mb-dl-meta")
    said.wait_for()
    last = "Ready to use. It had already finished when you cancelled."
    dialog.says[PULLS] = {"pulls": [{**row, "status": last}]}
    dialog.page.clock.run_for(4_000)
    dialog.until(lambda: said.inner_text() == last, "the last word")


def test_a_finished_download_whose_model_is_gone_again_is_not_offered(dialog: Dialog) -> None:
    """ "Ready to use" and its button stayed for five minutes after the model had been deleted, and
    pressing it chose a model that wasn't there."""
    name = "llama3.2:3b"
    dialog.says[PULLS] = {"pulls": [pull(name, "done", status="Ready to use")]}
    dialog.open("Installed")
    row = dialog.page.locator("#mbDownloads .mb-dl")
    row.wait_for()
    assert row.get_by_role("button", name="Use Llama 3.2 3B").count() == 1
    dialog.says["/api/models/delete"] = dialog.says[INSTALLED] = {"available": True, "models": []}
    dialog.delete()
    row.wait_for(state="detached")
    dialog.page.evaluate("() => { mbPoll(); }")
    dialog.page.wait_for_timeout(100)
    assert row.count() == 0


def test_a_deleted_model_is_not_counted_among_the_loaded_ones(dialog: Dialog) -> None:
    """ "3 models loaded" stood over the two rows that were left, until the page looked again."""
    names = ["gemma3:4b", "llama3.2:3b", "qwen3:4b"]

    def loaded(names: list[str]) -> dict:
        rows = [{"name": n, "state": "loaded", "size": 2 * GB, "error": ""} for n in names]
        return {"available": True, "ollama": "running", "big": False, "models": rows}

    dialog.says[INSTALLED] = {"available": True, "models": [model(n) for n in names]}
    dialog.says[LOADED] = loaded(names)
    dialog.open("Installed")
    total = dialog.page.locator("#modelsModal [data-mem-total]:visible")
    sync_api.expect(total).to_contain_text("3 models loaded")
    dialog.page.evaluate("clearTimeout(mem.timer)")  # its next look by itself is far off
    left = {"available": True, "models": [model(n) for n in names[1:]]}
    dialog.says["/api/models/delete"] = dialog.says[INSTALLED] = left
    dialog.says[LOADED] = loaded(names[1:])
    dialog.delete()
    sync_api.expect(total).to_contain_text("2 models loaded", timeout=1000)


# -- a repository's files -----------------------------------------------------------


def test_a_repositorys_files_can_be_asked_for_again(dialog: Dialog) -> None:
    """The one error without a button: the only way on was to open another repository and return."""
    usual, dialog.says[FILES] = dialog.says[FILES], None
    dialog.open("Hf")
    dialog.page.click("#mbList .mb-row >> nth=0")
    failed = dialog.page.locator("#mbQuants .mb-empty")
    failed.wait_for()
    assert "Cagentic isn’t responding" in failed.inner_text()
    dialog.says[FILES] = usual
    failed.get_by_role("button", name="Try again").click()
    dialog.page.wait_for_selector("#mbQuants [data-pull]")

    # A download that ends asks for the files again. When that fails, the ones on screen stay.
    dialog.says[PULLS] = {"pulls": [pull("qwen3:8b")]}
    dialog.page.wait_for_selector("#mbDownloads .mb-dl", timeout=8000)
    dialog.says[PULLS], dialog.says[FILES] = {"pulls": []}, None
    dialog.page.wait_for_selector("#mbDownloads .mb-dl", state="detached")
    dialog.page.wait_for_timeout(100)
    assert dialog.page.locator("#mbQuants [data-pull]").count() == 1


def test_a_suggestion_says_each_thing_once(dialog: Dialog) -> None:
    """ "For writing code. Trained for writing and fixing code. Trained for coding agents." """

    def pick(role: str, why: str, desc: str) -> dict:
        return {"model": f"m-{role}:8b", "role": role, "why": why, "desc": desc, "caps": []}

    hardware = {"known": True, "summary": "Models up to about 14 GB run well here"}
    picks = [
        pick("best", "The most capable model that runs well.", "Alibaba's newest."),
        pick("code", "Trained for writing and fixing code.", "Writes code in many steps."),
        pick("fast", "Answers quicker.", ""),
        pick("big", "It takes a minute or more to load.", "NVIDIA's 74B model."),
    ]
    dialog.says[RECOMMENDED] = {"hardware": hardware, "picks": picks}
    dialog.open("Rec")
    dialog.page.wait_for_selector(".mb-pick")
    said = [card.inner_text() for card in dialog.page.locator(".mb-pick > p").all()]
    assert said == [
        "The most capable model that runs well. Alibaba's newest.",
        "Writes code in many steps.",
        "Answers quicker.",
        "It takes a minute or more to load. NVIDIA's 74B model.",
    ]


def test_the_results_say_what_cannot_run_as_soon_as_it_is_known(dialog: Dialog) -> None:
    """NVIDIA's Dory2.0 looked like any other in Trending until it was opened, because nobody had
    asked this Ollama about its kind yet. It is asked while the list is already there."""
    why = 'Ollama can\'t run this model yet: it is built in a new way ("dory2").'
    names = ("acme/Tiny-GGUF", "nvidia/Dory-GGUF", "other/Big-GGUF", "voice/Speaks-GGUF")
    big = {"fit": "no", "fit_note": "Needs at least 132 GB; this computer has 64 GB of memory"}
    speaks = {"cannot_chat": "This is a model for speech or sound, so you can't chat with it."}
    tiny, dory, giant, voice = (repo(n) for n in names)
    first = [tiny, dory, giant | big, voice | speaks]
    copy = repo("copy/Dory-GGUF", unsupported=why)
    # A search would put it last now. The open list stays as it is, with the label.
    known = [tiny, giant | big | {"unsupported": why}, dory | {"unsupported": why}]
    known[2]["variants"] = [copy]
    dialog.says[SEARCH] = {"results": first, "asking": True}
    dialog.open("Hf")
    rows = dialog.page.locator("#mbList .mb-row")
    rows.nth(3).wait_for()
    labels = [rows.nth(n).locator(".mb-fit") for n in range(4)]
    assert labels[0].count() == labels[1].count() == 0
    assert labels[2].inner_text() == "Too big" and labels[3].inner_text() == "Not for chat"
    assert "132 GB" in labels[2].get_attribute("title")

    dialog.page.click("#mbList .mb-row >> nth=0")
    dialog.says[SEARCH] = {"results": known, "asking": False}
    labels[1].wait_for()
    assert labels[1].inner_text() == "Can’t run yet" and labels[1].get_attribute("title") == why
    assert labels[2].inner_text() == "Too big"  # an update of Ollama wouldn't change that
    assert [rows.nth(n).get_attribute("data-row") for n in range(4)] == list(names)
    assert rows.nth(0).get_attribute("aria-selected") == "true"
    # With everything said, it isn't asked again.
    asked = sum(path == SEARCH for path, _ in dialog.asked)
    dialog.page.wait_for_timeout(1700)
    assert sum(path == SEARCH for path, _ in dialog.asked) == asked


def test_the_question_before_a_download_that_cannot_be_meant_has_its_numbers(
    dialog: Dialog,
) -> None:
    """ "Download Kimi K3 anyway? It needs more memory than this computer has": 541 GB, not a word."""
    page, asks = dialog.page, dialog.page.locator("#confirmModal")
    note = "Needs about 590 GB; this computer has 63 GB of memory"
    dialog.says[SEARCH] = {"results": [repo("acme/Huge-GGUF"), repo("acme/New-GGUF")]}
    dialog.says[FILES] = lambda q: {
        "quants": [file(q["repo"], "Q4_K_M", size=541 * GB, fit="no", fit_note=note)],
        "recommended": "",
        "unsupported": "Ollama can't run this model yet." if "New" in q["repo"] else "",
    }
    dialog.open("Hf")
    for row, why in (("Huge", "It needs about 590 GB; this computer has 63 GB"), ("New", "can’t")):
        page.click(f"#mbList .mb-row[data-row='acme/{row}-GGUF']")
        page.click(f"#mbQuants [data-pull*='{row}']")
        sync_api.expect(asks).to_contain_text("The download is 541 GB. ")
        sync_api.expect(asks).to_contain_text(why)
        page.keyboard.press("Escape")
        sync_api.expect(asks).to_be_hidden()


def test_the_results_say_what_runs_well(dialog: Dialog) -> None:
    """Only what can't run was marked. What one looks for took a click on every row."""
    page, expect = dialog.page, sync_api.expect
    good = repo("acme/Tiny-GGUF", fit="good", fit_note="Fits your graphics card")
    odd = [repo(name, fit="unknown", fit_note="") for name in ("other/Big-GGUF", "b/Parts-GGUF")]
    dialog.says[SEARCH] = {"results": [good, *odd]}
    dialog.says[FILES] = lambda q: {
        "quants": [file(q["repo"], "Q4_K_M", fit="slow", fit_note="Bigger than your card")],
        "recommended": f"hf.co/{q['repo']}:Q4_K_M",
        "unsupported": "Ollama can't run this model yet." if "Parts" in q["repo"] else "",
    }
    dialog.open("Hf")
    rows = page.locator("#mbList .mb-row")
    expect(rows.nth(0)).to_contain_text("Runs well")
    expect(rows.nth(1).locator(".mb-fit")).to_have_count(0)
    # Its files told, and the row keeps that.
    rows.nth(1).click()
    expect(rows.nth(1)).to_contain_text("Runs slowly")
    expect(rows.nth(1)).to_be_focused()
    # The page said "can't run", and its row said how well it does.
    rows.nth(2).click()
    expect(rows.nth(2)).to_contain_text("Can’t run yet")


def test_labels_that_are_still_to_come_survive_a_look_at_another_tab(dialog: Dialog) -> None:
    dialog.says[SEARCH] = {"results": [repo("nvidia/Dory-GGUF")], "asking": True}
    dialog.open("Hf")
    dialog.page.wait_for_selector("#mbList .mb-row")
    dialog.page.click("#mbTabLib")
    dialog.page.wait_for_selector("#mbList [data-row='qwen3']")
    dory = repo("nvidia/Dory-GGUF", unsupported="Ollama can't run this model yet.")
    dialog.says[SEARCH] = {"results": [dory], "asking": False}
    dialog.page.wait_for_timeout(900)
    assert dialog.page.locator("#mbList .mb-fit").count() == 0
    dialog.page.click("#mbTabHf")
    dialog.page.wait_for_selector("#mbList .mb-fit >> text=Can’t run yet")


def test_files_are_there_before_ollama_has_said_whether_it_can_run_them(dialog: Dialog) -> None:
    listed = {"quants": [file("acme/Tiny-GGUF", "Q4_K_M")], "recommended": ""}
    dialog.says[FILES] = {**listed, "unsupported": "", "asking": True}
    dialog.open("Hf")
    dialog.page.click("#mbList .mb-row >> nth=0")
    dialog.page.wait_for_selector("#mbQuants .mb-quant")
    assert dialog.page.locator("#mbQuants .mb-callout").count() == 0
    dialog.says[FILES] = {**listed, "unsupported": "Ollama can't run this model yet."}
    dialog.page.wait_for_selector("#mbQuants .mb-callout >> text=can't run")


def test_a_repositorys_files_follow_what_changes_on_this_computer(dialog: Dialog) -> None:
    """The answer was kept until a download started or ended. "Your Ollama can't run this" outlived
    the Ollama update that could, and a file kept the engine it no longer went to."""
    listed = {"quants": [file("acme/Tiny-GGUF", "Q4_K_M")], "recommended": ""}
    dialog.says[FILES] = {**listed, "unsupported": "Your Ollama can’t run this kind of model yet."}
    dialog.open("Hf")
    dialog.page.click("#mbList .mb-row >> nth=0")
    notice = dialog.page.locator("#mbQuants .mb-callout")
    notice.wait_for()
    dialog.says[FILES] = {**listed, "unsupported": ""}

    # Opened again: the old list at once, the new answer as soon as it is there.
    dialog.page.click("#mbList .mb-row >> nth=1")
    dialog.page.wait_for_selector("h3:has-text('Big')")
    dialog.hold(FILES)
    dialog.page.click("#mbList .mb-row >> nth=0")
    assert dialog.page.locator("#mbQuants .mb-quant").count() == 1
    dialog.let_go(FILES)
    notice.wait_for(state="detached")

    # Left open while something is installed in a terminal: that file is Magnitude's now.
    theirs = "magnitude:hf:acme/Tiny-GGUF/m-Q4_K_M.gguf"
    dialog.says[FILES] = {"quants": [file("acme/Tiny-GGUF", "Q4_K_M", model=theirs)]}
    dialog.says[INSTALLED] = {"available": True, "models": [model(theirs)]}
    dialog.page.evaluate("() => { window.dispatchEvent(new Event('focus')); }")
    dialog.page.wait_for_selector("#mbQuants [data-use]")


def test_the_recommended_file_comes_first(dialog: Dialog) -> None:
    """It was the 16th of 23, below the edge of the window, and the first one in view was the worst."""
    labels = ["Q2_K", "Q3_K_M", "Q4_K_M", "Q8_0"]
    dialog.says[FILES] = lambda q: {
        "quants": [file(q["repo"], label) for label in labels],
        "recommended": f"hf.co/{q['repo']}:Q4_K_M",
    }
    dialog.open("Hf")
    dialog.page.click("#mbList .mb-row >> nth=0")
    names = dialog.page.locator("#mbQuants .mb-quant code")
    names.first.wait_for()
    assert names.all_inner_texts() == ["Q4_K_M", "Q2_K", "Q3_K_M", "Q8_0"]


def test_a_file_that_runs_slowly_is_not_called_the_best_for_this_computer(dialog: Dialog) -> None:
    """GPT-OSS 120B, 63.4 GB on a computer with 63 GB: "Best choice for this computer", "Runs
    slowly", and a white button that said to get it."""
    page, expect = dialog.page, sync_api.expect
    fit = {"now": "slow"}
    dialog.says[FILES] = lambda q: {
        "quants": [
            file(q["repo"], label, 63 * GB, fit=fit["now"], fit_note="Takes nearly all the memory")
            for label in ("Q4_K_M", "Q8_0")
        ],
        "recommended": f"hf.co/{q['repo']}:Q4_K_M",
    }
    dialog.open("Hf")
    rows, lead = page.locator("#mbList .mb-row"), page.locator("#mbQuants .mb-quant.lead")
    rows.nth(0).click()
    expect(lead).to_contain_text("The smallest that keeps its quality")
    expect(page.locator("#mbQuants")).to_contain_text("Takes nearly all the memory.")
    expect(lead).to_contain_text("Q4_K_M")
    assert lead.locator("[data-pull].primary").count() == 0
    fit["now"] = "good"
    rows.nth(1).click()
    expect(lead).to_contain_text("Recommended for this computer")
    expect(page.locator("#mbQuants")).not_to_contain_text("Takes nearly all the memory.")
    assert lead.locator("[data-pull].primary").count() == 1


def test_a_model_that_is_here_from_elsewhere_is_not_offered_as_new(dialog: Dialog) -> None:
    """The first row for "qwen" was the model that the person has from Ollama: "Recommended for this
    computer, 37.1 GB, Download", and nothing said that it was here."""
    page, expect = dialog.page, sync_api.expect

    def here(*models: dict) -> None:
        dialog.says[INSTALLED] = {"available": True, "models": list(models)}
        page.evaluate("() => { window.dispatchEvent(new Event('focus')); }")

    mine = model("qwen4:35b-a3b", 36 * GB, identity="qwen4 35b", fit="good")
    here(mine)
    name = "acme/Qwen4-35B-A3B-GGUF"
    found = [repo(name, identity="qwen4 35b"), repo("other/Big-GGUF", identity="big")]
    dialog.says[SEARCH] = {"results": found}
    dialog.says[FILES] = lambda q: {
        "quants": [file(q["repo"], label, 37 * GB) for label in ("Q2_K", "Q4_K_M")],
        "recommended": f"hf.co/{q['repo']}:Q4_K_M",
    }
    dialog.open("Hf")
    rows = page.locator("#mbList .mb-row")
    expect(rows.nth(0)).to_contain_text("Installed")
    expect(rows.nth(1)).not_to_contain_text("Installed")
    rows.nth(0).click()
    lead = page.locator("#mbQuants .mb-quant.lead")
    expect(lead).to_have_count(1)
    for text in ("You have it from Ollama", "qwen4:35b-a3b", "36 GB", "Use"):
        expect(lead).to_contain_text(text)
    expect(page.locator("#mbQuants .mb-fold")).to_have_text("2 other sizes")
    # One that is slow here leaves room for a better one, below it.
    here({**mine, "fit": "slow"})
    expect(lead).to_have_count(2)
    expect(lead.nth(1)).to_contain_text("Recommended for this computer")
    # A file of this very repository is not "from" anywhere.
    here(model(f"hf.co/{name}:Q2_K", 37 * GB, identity="qwen4 35b", fit="good"))
    expect(lead).to_have_count(1)
    expect(lead).to_contain_text("On this computer")
    expect(lead).to_contain_text("Q2_K")
    # And gone: what was recommended is again.
    here(model("llama3.2:3b"))
    expect(lead).to_contain_text("Recommended for this computer")
    expect(rows.nth(0)).not_to_contain_text("Installed")


def test_the_library_knows_a_model_that_came_from_hugging_face(dialog: Dialog) -> None:
    page, expect = dialog.page, sync_api.expect
    theirs = model("hf.co/unsloth/Qwen3-8B-GGUF:Q8_0", 9 * GB, identity="qwen3 8b", fit="good")
    dialog.says[INSTALLED] = {"available": True, "models": [theirs]}
    family = {**FAMILIES[0], "fits": {"4b": "good", "8b": "good"}, "best": "8b"}
    family["identities"] = {"4b": "qwen3 4b", "8b": "qwen3 8b"}
    dialog.says[LIBRARY] = {"results": [family]}
    dialog.open("Lib")
    row = page.locator("#mbList [role=option]")
    expect(row).to_contain_text("Installed")
    row.click()
    lead = page.locator("#mbQuants .mb-quant.lead")
    for text in ("You have it from unsloth", "8B", "9 GB", "Use"):
        expect(lead).to_contain_text(text)


def test_the_library_shows_the_size_that_is_here_first(dialog: Dialog) -> None:
    """The list said "Installed", and the page behind it "Recommended for this computer: 14B" with
    seven other sizes folded away, one of which was the one on this computer."""
    page, expect = dialog.page, sync_api.expect
    here = [model("qwen3:4b", 3 * GB), model("qwen3:8b", 5 * GB)]
    dialog.says[INSTALLED] = {"available": True, "models": here}
    sizes = ["0.6b", "1.7b", "4b", "8b", "14b", "30b", "32b", "235b"]
    family = {**FAMILIES[0], "sizes": sizes, "best": "14b", "fits": dict.fromkeys(sizes, "good")}
    dialog.says[LIBRARY] = {"results": [family]}
    dialog.open("Lib")
    page.click("#mbList [role=option]")
    lead = page.locator("#mbQuants .mb-quant.lead")
    for text in ("On this computer", "4B", "Use"):
        expect(lead.nth(0)).to_contain_text(text)
    for text in ("On this computer", "8B", "Use"):
        expect(lead.nth(1)).to_contain_text(text)
    for text in ("Recommended for this computer", "14B", "Download"):
        expect(lead.nth(2)).to_contain_text(text)
    expect(page.locator("#mbQuants .mb-fold")).to_have_text("5 other sizes")
    # The one that was typed goes first, whatever is here.
    dialog.says[LIBRARY] = {"results": [{**family, "asked": "30b"}]}
    page.fill("#mbSearch", "qwen3:30b")
    expect(page.locator("#mbList [role=option]")).to_contain_text("30B runs well")
    page.click("#mbList [role=option]")
    expect(lead.nth(0)).to_contain_text("The one you asked for")


def test_a_model_with_one_size_is_not_spoken_of_as_several(dialog: Dialog) -> None:
    """ "All of these are too big", and below it "Bigger models answer better": there was one."""
    page, expect = dialog.page, sync_api.expect
    family = {**FAMILIES[0], "sizes": ["122b"], "best": "", "fits": {"122b": "no"}}
    dialog.says[LIBRARY] = {"results": [family]}
    dialog.open("Lib")
    page.click("#mbList [role=option]")
    choices = page.locator("#mbQuants")
    expect(choices).to_contain_text(
        "This model is too big for this computer. It would be very slow"
    )
    expect(choices).not_to_contain_text("Bigger models")


# -- what people paste ----------------------------------------------------------------

TINY = "acme/Tiny-GGUF"
FOLDER = "UD-Q8_0/Tiny-UD-Q8_0-00001-of-00002.gguf"


PASTED: dict[str, dict] = {
    # A Hugging Face page, as it is copied from a browser, a chat or a post.
    "https://huggingface.co/acme/Tiny-GGUF": {"hub": TINY, "file": ""},
    "https://huggingface.co/acme/Tiny-GGUF/tree/main": {"hub": TINY, "file": ""},
    "HTTPS://www.HuggingFace.co/acme/Tiny-GGUF/?library=ollama": {"hub": TINY, "file": ""},
    "<https://hf.co/acme/Tiny-GGUF>,": {"hub": TINY, "file": ""},
    "huggingface.co/acme/Tiny-GGUF:Q4_K_M": {"hub": TINY, "file": "Q4_K_M"},
    "hf://acme/Tiny-GGUF/Tiny-Q8_0.gguf": {"hub": TINY, "file": "Tiny-Q8_0.gguf"},
    "https://huggingface.co/acme/Tiny-GGUF/resolve/main/Tiny-Q8_0.gguf?download=true": {
        "hub": TINY,
        "file": "Tiny-Q8_0.gguf",
    },
    f"https://huggingface.co/acme/Tiny-GGUF/blob/main/{FOLDER}": {"hub": TINY, "file": FOLDER},
    "https://huggingface.co/acme/Tiny-GGUF?show_file_info=Tiny-Q8_0.gguf": {
        "hub": TINY,
        "file": "Tiny-Q8_0.gguf",
    },
    # The commands its pages offer to copy, with or without the prompt in front.
    "ollama run hf.co/acme/Tiny-GGUF:Q4_K_M": {"hub": TINY, "file": "Q4_K_M"},
    "$ docker model run hf.co/acme/Tiny-GGUF:Q4_K_M": {"hub": TINY, "file": "Q4_K_M"},
    "llama-server -hf acme/Tiny-GGUF:Q4_K_M": {"hub": TINY, "file": "Q4_K_M"},
    "hf download acme/Tiny-GGUF Tiny-Q8_0.gguf": {"hub": TINY, "file": "Tiny-Q8_0.gguf"},
    "acme/Tiny-GGUF": {"hub": TINY, "file": ""},
    # Addresses there that aren't a model's.
    "https://huggingface.co/unsloth": {"words": "unsloth"},
    "https://huggingface.co/models?library=gguf&search=qwen3": {"words": "qwen3"},
    "https://huggingface.co/datasets/acme/chats": {"words": ""},
    # Ollama's library.
    "ollama run qwen3:8b": {"name": "qwen3:8b"},
    "  C:\\Users\\me> ollama.exe  run  qwen3:8b --verbose": {"name": "qwen3:8b"},
    "`$ ollama pull --insecure qwen3:8b`": {"name": "qwen3:8b"},
    'ollama run --keepalive 5m qwen3:8b "Why is the sky blue?"': {"name": "qwen3:8b"},
    "https://ollama.com/library/qwen3": {"name": "qwen3"},
    "https://ollama.com/library/qwen3/tags": {"name": "qwen3"},
    "https://ollama.com/library/qwen3:8b/blobs/a3de86cd1c13": {"name": "qwen3:8b"},
    "https://registry.ollama.ai/library/qwen3:8b": {"name": "qwen3:8b"},
    "ollama.com/someone/tuned-qwen:8b": {"name": "someone/tuned-qwen:8b"},
    "https://ollama.com/search?q=gemma": {"words": "gemma"},
    "https://ollama.com/download": {"words": ""},
    # Names and words.
    "“qwen3:8b”": {"name": "qwen3:8b"},
    "someone/tuned-qwen:8b": {"name": "someone/tuned-qwen:8b"},
    "gpt oss": {"words": "gpt oss"},
    "": {"words": ""},
}


def test_what_a_pasted_text_names(dialog: Dialog) -> None:
    """What people paste is a command or a page's address more often than a name."""
    read = dialog.page.evaluate("texts => texts.map(mbRead)", list(PASTED))
    assert dict(zip(PASTED, read)) == PASTED


def test_the_page_reads_a_pasted_text_as_the_gateway_does(dialog: Dialog) -> None:
    """The same rules are written down twice, and the page's had stayed behind: it offered to
    download "qwen3:8b." with the full stop of the sentence that the name was copied from."""
    texts = [
        *PASTED,
        *("Try qwen3:8b.", "qwen3:8b.", "acme/Tiny-GGUF.", "qwen3:8b!", "hf.co/acme/Tiny-GGUF)."),
        *(
            "C:\\Users\\me>ollama run qwen3:8b",
            "$ ollama run qwen3:8b --verbose",
            "ollama show x:1b",
        ),
        *("ollama launch claude --model qwen4:35b-a3b", "ollama launch claude", "ollama run"),
        *(
            "\uff51wen3\uff1a8b",
            "qwen3\u200b:8b",
            "llama\u20113.2:3b",
            "[Tiny](https://hf.co/acme/Tiny-GGUF)",
        ),
        *(
            "https://huggingface.co",
            "https://hf.co?search=x",
            "https://ollama.com?q=x",
            "ollama.com",
        ),
        *("https://ollama.com/library/qwen3%3A8b", "https://github.com/ggml-org/llama.cpp"),
        *(
            "hf:acme/Tiny-GGUF/Tiny-Q8_0.gguf",
            "magnitude models pull hf:acme/Tiny-GGUF/Tiny-Q8_0.gguf",
        ),
        *("hf download acme/Tiny --include *.gguf Tiny-Q8_0.gguf", "lms get acme/Tiny-GGUF:Q8_0"),
    ]
    read = dialog.page.evaluate("texts => texts.map(mbRead)", texts)
    assert dict(zip(texts, read)) == {text: model_hub.read_pasted(text) for text in texts}


def test_a_pasted_link_opens_its_repository_at_the_file_it_names(dialog: Dialog) -> None:
    """A Hugging Face link found "No GGUF models" in the Hugging Face search, and in the other tabs
    it was looked up in Ollama's library or among the installed models."""
    dialog.says[SEARCH] = lambda q: {
        "results": [repo("popular/Tiny-GGUF", variants=[repo(TINY)])] if q["q"] == TINY else []
    }
    dialog.says[FILES] = lambda q: {
        "quants": [file(q["repo"], "Q4_K_M"), file(q["repo"], "UD-Q8_0", files=[FOLDER])],
        "recommended": f"hf.co/{q['repo']}:Q4_K_M",
    }
    title = dialog.page.locator("#mbDetail h3")
    names = dialog.page.locator("#mbQuants .mb-quant-text")
    dialog.open("Lib")
    dialog.paste(f"https://huggingface.co/{TINY}/blob/main/{FOLDER}")
    names.first.wait_for()
    assert title.inner_text() == "Tiny"
    assert dialog.page.locator("#mbTabHf").get_attribute("aria-selected") == "true"
    assert names.all_inner_texts() == [
        "The one you asked for\nUD-Q8_0",
        "Recommended for this computer\nQ4_K_M",
    ]
    dialog.page.click("#mbTabLib")
    assert dialog.page.input_value("#mbSearch") == ""

    # Typed, it waits for Enter: a pause in the middle of a name is not a choice.
    dialog.page.click("#mbTabHf")
    dialog.page.fill("#mbSearch", TINY)
    dialog.until(lambda: title.count() == 0, "a new search")
    dialog.until(lambda: dialog.rows() == ["Tiny"], "the search's row")
    assert title.count() == 0
    dialog.page.press("#mbSearch", "Enter")
    title.wait_for()
    assert title.inner_text() == "Tiny"


def test_a_pasted_link_to_the_original_weights_finds_their_gguf_versions(dialog: Dialog) -> None:
    """What people link to is usually the maker's own repository, which has no GGUF files."""
    found = {"maker/Tiny": [repo("maker/Tiny-Extra-GGUF")], "Tiny": [repo(TINY)]}
    dialog.says[SEARCH] = lambda q: {"results": found.get(q["q"], [])}
    dialog.open("Hf")
    dialog.paste("https://huggingface.co/maker/Tiny")
    dialog.until(lambda: dialog.rows() == ["Tiny"], "the versions others made")
    assert "No GGUF files in maker/Tiny" in dialog.page.inner_text("#mbList")


def test_the_library_search_finds_the_family_of_a_name_with_a_size(dialog: Dialog) -> None:
    """The library's own advice, "type it in the search box, like qwen3:8b", led to "Not in the
    curated list. If you know the name, download it above", with or without anything above."""
    direct = dialog.page.locator("#mbList .mb-direct code")
    dialog.open("Lib")
    dialog.page.fill("#mbSearch", "qwen3:8b")
    dialog.until(lambda: dialog.rows() == ["Qwen3"], "its family")
    assert direct.inner_text() == "qwen3:8b"

    dialog.paste("https://ollama.com/library/gemma3")
    dialog.page.wait_for_selector("#mbDetail h3:has-text('Gemma 3')")

    # A page of ollama.com or Hugging Face that isn't a model's is nothing to download.
    dialog.page.fill("#mbSearch", "https://ollama.com/search?q=gemma")
    dialog.until(lambda: direct.count() == 0, "no download on offer")
    assert dialog.rows() == ["Gemma 3"]
    dialog.page.fill("#mbSearch", "no such thing")
    empty = dialog.page.locator("#mbList .mb-empty")
    empty.wait_for()
    assert direct.count() == 0
    assert "above" not in empty.inner_text()


def test_a_row_of_the_library_answers_for_the_size_that_was_typed(dialog: Dialog) -> None:
    """ "gpt-oss 120b" was told "20B runs well", and "gemma 27b" that it is installed: the 4B was."""
    family = {
        **FAMILIES[1],
        "sizes": ["4b", "12b", "27b"],
        "fits": {"4b": "good", "12b": "good", "27b": "slow"},
        "best": "12b",
    }
    dialog.says[INSTALLED] = {"available": True, "reason": "", "models": [model("gemma3:4b")]}
    dialog.says[LIBRARY] = lambda q: {
        "results": [{**family, "asked": next((s for s in family["sizes"] if s in q["q"]), "")}]
    }
    side = dialog.page.locator("#mbList .mb-row-side")
    dialog.open("Lib")
    dialog.until(lambda: side.inner_text() == "Installed", "the family: one size of it is here")
    for typed, answer in (
        ("gemma 27b", "27B runs slowly"),
        ("gemma 12b", "12B runs well"),
        ("gemma 4b", "Installed"),
        # As Ollama writes it, and with half of the size typed.
        ("gemma3:27b", "27B runs slowly"),
        ("gemma3:27", "Installed"),
        ("gemma3:12b-it-q8_0", "12B runs well"),
    ):
        dialog.page.fill("#mbSearch", typed)
        dialog.until(lambda answer=answer: side.inner_text() == answer, answer)
    assert dialog.errors == []


def test_a_model_that_the_library_does_not_list_is_said_to_be_missing(dialog: Dialog) -> None:
    """ "mistral small" was answered with two other models, as if there were no Mistral Small. That
    the list is a selection was only said when nothing at all was found."""
    page, expect = dialog.page, sync_api.expect
    dialog.says[LIBRARY] = lambda q: {
        "results": [
            {**FAMILIES[0], "only_close": q["q"].startswith("mistral"), "slip": q["q"] == "qwem3"}
        ]
    }
    dialog.open("Lib")
    note, direct = page.locator("#mbList .mb-callout"), page.locator("#mbList .mb-direct code")
    page.fill("#mbSearch", "qwen")
    dialog.until(lambda: (LIBRARY, {"q": "qwen"}) in dialog.asked, "the search")
    expect(note).to_have_count(0)
    page.fill("#mbSearch", "mistral small")
    expect(note).to_contain_text("“mistral small” isn’t in this list")
    expect(note).to_contain_text("type that")
    assert direct.count() == 0 and dialog.rows() == ["Qwen3"]
    # A slip of the finger gets the word, too, but no model of that name to download.
    page.fill("#mbSearch", "qwem3")
    expect(note).to_contain_text("“qwem3” isn’t in this list")
    assert direct.count() == 0
    # As Ollama writes it, it can be downloaded right here.
    page.fill("#mbSearch", "mistral-small3.2")
    expect(direct).to_have_text("mistral-small3.2")
    expect(note).not_to_contain_text("type that")
    note.get_by_role("button", name="Search Hugging Face").click()
    dialog.until(
        lambda: any(p == SEARCH and "mistral-small3.2" in q["q"] for p, q in dialog.asked),
        "the same search there",
    )


def test_the_library_offers_the_file_of_a_model_that_runs_well(dialog: Dialog) -> None:
    """One model was "Runs well" for this computer and "Runs slowly" in the library, by two files."""
    page, expect = dialog.page, sync_api.expect
    theirs = "magnitude:hf:unsloth/Big-95B-A7B-GGUF/Big-95B-A7B-UD-Q4_K_XL.gguf"
    family = {**FAMILIES[1], "sizes": ["95b-a7b"], "about": {"95b-a7b": 58 * GB}, "best": ""}
    family["fits"] = {"95b-a7b": "slow"}
    family["better"] = {"95b-a7b": {"model": theirs, "size": 53 * GB, "fit": "good"}}
    dialog.says[LIBRARY] = {"results": [family]}
    dialog.open("Lib")
    row = page.locator("#mbList [role=option]")
    expect(row).to_contain_text("Runs well")
    row.click()
    sizes = page.locator("#mbQuants .mb-quant")
    expect(sizes).to_have_count(2)
    for text in ("Recommended for this computer", "95B-A7B from unsloth", "Runs well", "53 GB"):
        expect(sizes.nth(0)).to_contain_text(text)
    for text in ("95B-A7B", "Runs slowly", "about 58 GB"):
        expect(sizes.nth(1)).to_contain_text(text)
    assert sizes.nth(0).locator("[data-pull]").get_attribute("data-pull") == theirs


def test_what_magnitude_runs_says_so(dialog: Dialog) -> None:
    """ "Too big" stood at models that run, with Magnitude (Mete, Jan 2027)."""
    page, expect = dialog.page, sync_api.expect
    spec, note = "magnitude:hf:acme/Big-95B-A7B-GGUF/Big-{}.gguf", "Magnitude can read the rest"
    dialog.says[SEARCH] = {
        "results": [
            repo("acme/Big-95B-A7B-GGUF", fit="slow", fit_note=note, big=True),
            repo("acme/Tiny-GGUF", fit="good", fit_note="Fits your graphics card", big=False),
        ]
    }
    sizes = (("Q4_K_M", 105, "slow"), ("Q8_0", 400, "no"))
    dialog.says[FILES] = {
        "quants": [
            {
                **file("acme/Big-95B-A7B-GGUF", quant, size=size * GB, fit=fit, fit_note=note),
                "model": spec.format(quant),
            }
            for quant, size, fit in sizes
        ],
        "recommended": "",
    }
    dialog.open("Hf")
    rows = page.locator("#mbList .mb-row .mb-fit")
    expect(rows).to_have_text(["Runs slowly with Magnitude", "Runs well"])
    page.click("#mbList .mb-row")
    expect(page.locator("#mbQuants .mb-fit")).to_have_text(
        ["Runs slowly with Magnitude", "Too big"]
    )
    # The longer label ran into the size beside it.
    first = page.locator("#mbQuants .mb-quant").first
    label, size = first.locator(".mb-fit").bounding_box(), first.locator(".mb-quant-size")
    assert label["x"] + label["width"] <= size.bounding_box()["x"]
    expect(page.locator("#mbQuants .mb-callout")).to_contain_text(note)
    expect(page.locator("#mbQuants")).to_contain_text("Magnitude is free and open source")


def test_the_installed_filter_takes_words_in_any_order_and_links(dialog: Dialog) -> None:
    """ "gemma 4b" found nothing with gemma3:4b in the list, though the model menu finds it."""
    here = [model("gemma3:4b", params="4.3B"), model("hf.co/acme/Tiny-GGUF:Q8_0", quant="Q8_0")]
    dialog.says[INSTALLED] = {"available": True, "models": here}
    dialog.open("Installed")
    dialog.until(lambda: len(dialog.rows()) == 2, "the installed models")
    for text, left in (
        ("4b gemma", ["Gemma 3 4B"]),
        ("q8_0", ["Tiny"]),
        ("hugging face", ["Tiny"]),
        ("gemma q8_0", []),
    ):
        dialog.page.fill("#mbSearch", text)
        assert dialog.rows() == left, text
    dialog.paste("https://huggingface.co/acme/Tiny-GGUF")
    assert dialog.rows() == ["Tiny"]
    # A link to one that isn't here can only mean "get me this".
    dialog.paste("https://huggingface.co/other/Big-GGUF")
    dialog.page.wait_for_selector("#mbDetail h3:has-text('Big')")


# -- one model, written two ways ----------------------------------------------------


def test_the_same_model_written_another_way_is_recognised(dialog: Dialog) -> None:
    """Ollama takes `huggingface.co/…` for `hf.co/…` and any mix of capitals. The page didn't
    everywhere: such a model was offered for download again, or its progress stood still."""
    dialog.says[FILES] = lambda q: {"quants": [file(q["repo"], "Q4_K_M"), file(q["repo"], "Q8_0")]}
    here = "huggingface.co/acme/tiny-gguf:q4_k_m"
    dialog.says[INSTALLED] = {"available": True, "models": [model(here)]}
    going = pull("hf.co/ACME/Tiny-GGUF:q8_0", total=100, completed=10)
    dialog.says[PULLS] = {"pulls": [going]}
    dialog.open("Hf")
    dialog.page.click("#mbList .mb-row >> nth=0")
    row = dialog.page.locator("#mbQuants .mb-quant")
    dialog.until(lambda: "10%" in row.nth(1).inner_text(), "the progress")
    dialog.says[PULLS] = {"pulls": [{**going, "completed": 60}]}
    dialog.until(lambda: "60%" in row.nth(1).inner_text(), "the progress moving")

    # Used under the name it is installed by, not the one this page would have given it.
    dialog.says["/api/model"] = lambda asked: {"model": asked["model"]}
    row.nth(0).get_by_role("button", name="Use").click()
    dialog.wait_for_request("/api/model")
    assert here in chosen(dialog)


# -- pressing a button ----------------------------------------------------------------


def test_choosing_a_model_leads_to_the_composer(dialog: Dialog) -> None:
    """The dialog stayed open with the focus on nothing. After Escape it went back to the Models
    button, so the first space of the next message opened the dialog again and the rest of the
    message was typed into its search box."""
    dialog.says[USE] = lambda asked: {"model": asked["model"]}
    dialog.says[LOAD] = {"available": True, "big": False, "models": []}
    dialog.open("Installed")
    dialog.page.wait_for_selector("#mbList [data-use]")
    dialog.hold(USE)
    dialog.page.click("#mbList [data-use]")
    dialog.wait_held(USE)
    button = dialog.page.locator("#mbList .mb-row-actions button").first
    assert button.inner_text() == "Switching…"
    button.click(force=True)  # a double click asks once
    dialog.page.wait_for_timeout(50)
    assert len(dialog.held[USE]) == 1
    dialog.let_go(USE)
    dialog.page.wait_for_selector("#modelsModal", state="hidden")
    dialog.page.keyboard.type("What is the capital of France?")
    assert dialog.page.input_value("#input") == "What is the capital of France?"
    # The header names it, so no message says it again. Choosing is loading, as in the model menu.
    assert dialog.page.inner_text("#msName") == "Llama 3.2 3B"
    assert {asked["model"] for path, asked in dialog.asked if path == LOAD} == {"llama3.2:3b"}


def test_load_and_unload_show_the_moment_they_are_pressed(dialog: Dialog) -> None:
    """On a busy computer nothing changed for three seconds, so people pressed again. And a model
    that stayed in memory after all was simply there again, without a word."""

    def memory(state: str, **more: Any) -> dict:
        row = {"name": "llama3.2:3b", "state": state, "size": 2 * GB, "error": "", **more}
        return {"available": True, "ollama": "running", "big": False, "models": [row]}

    dialog.choose("llama3.2:3b")
    dialog.open("Installed")
    button = dialog.page.locator('#mbList [data-mem="llama3.2:3b"]')
    sync_api.expect(button).to_have_text("Load")
    dialog.hold(LOAD)
    button.click()
    sync_api.expect(button).to_have_text("Cancel")
    dialog.wait_held(LOAD)
    dialog.says[LOADED] = memory("loaded")
    dialog.let_go(LOAD, memory("loading"))
    sync_api.expect(button).to_have_text("Unload")

    dialog.hold(UNLOAD)
    button.click()
    sync_api.expect(button).to_have_text("Unloading")
    dialog.wait_held(UNLOAD)
    why = "Another program is using this model, so it stays in memory."
    dialog.says[LOADED] = memory("loaded", error=why)
    dialog.let_go(UNLOAD, memory("unloading"))
    sync_api.expect(button).to_have_text("Unload")
    sync_api.expect(dialog.page.locator("#mbList [data-mem-detail]")).to_have_text(why)


@pytest.mark.parametrize(
    ("share", "says", "why"),
    [
        (0, "unloads in 5 min", "It unloads in 5 min"),
        (
            40,
            "partly on the processor",
            "40% of it runs on the processor, because the graphics card",
        ),
        (100, "on the processor", "It runs on the processor alone"),
    ],
)
def test_a_model_on_the_processor_alone_is_not_called_partly_on_it(
    dialog: Dialog, share: int, says: str, why: str
) -> None:
    """With all of it there, the row said "partly" and the tooltip blamed a graphics card that is too
    small, also on a computer that has none."""
    row = {"name": "llama3.2:3b", "state": "loaded", "size": 2 * GB, "expires_in": 300}
    row |= {"cpu_percent": share}
    dialog.says[LOADED] = {"available": True, "ollama": "running", "big": False, "models": [row]}
    dialog.open("Installed")
    line = dialog.page.locator("#mbList [data-mem-detail]")
    sync_api.expect(line).to_have_text(f"Loaded, using 2 GB · {says}")
    assert line.get_attribute("title").startswith(why)
    assert ("graphics card" in line.get_attribute("title")) == (share == 40)


def test_a_switch_that_fails_leaves_the_dialog_open_and_the_button_usable(dialog: Dialog) -> None:
    dialog.says[USE] = {"error": "That model isn’t on this computer any more."}
    dialog.open("Installed")
    dialog.page.click("#mbList [data-use]")
    dialog.page.wait_for_selector("#mbToast.show:has-text('isn’t on this computer')")
    button = dialog.page.locator("#mbList [data-use]")
    assert button.inner_text() == "Use"
    assert button.get_attribute("aria-disabled") is None


# -- the window itself ----------------------------------------------------------------


def test_a_search_comes_back_as_it_was_left(dialog: Dialog) -> None:
    """A look at another tab, or closing the window, threw away the search, what it had found and
    the model that was open."""
    dialog.open("Hf")
    dialog.page.fill("#mbSearch", "tiny")
    dialog.until(lambda: (SEARCH, {"q": "tiny", "sort": "trending"}) in dialog.asked, "the search")
    dialog.page.click("#mbList .mb-row >> nth=1")
    dialog.page.wait_for_selector("#mbDetail h3:has-text('Big')")
    asked = len([1 for path, _ in dialog.asked if path == SEARCH])

    dialog.page.click("#mbTabLib")
    dialog.until(lambda: (LIBRARY, {"q": "tiny"}) in dialog.asked, "the library")
    dialog.page.keyboard.press("Escape")
    dialog.open("Hf")
    dialog.until(lambda: "Tiny" in dialog.rows(), "the same results")
    assert dialog.page.input_value("#mbSearch") == "tiny"
    assert dialog.page.is_visible("#mbDetail h3:has-text('Big')")
    assert len([1 for path, _ in dialog.asked if path == SEARCH]) == asked


def test_stopping_a_download_that_has_come_far_asks_first(dialog: Dialog) -> None:
    """Cancel sat beside Delete and threw away twenty minutes of downloading without a word."""
    far = pull("qwen3:8b", total=5 * GB, completed=3 * GB, status="Downloading…")
    dialog.says[PULLS] = {"pulls": [far]}
    stop = "/api/models/pull/cancel"
    dialog.says[stop] = {"pulls": [{**far, "state": "cancelled"}]}
    dialog.open()
    dialog.page.click("#mbDownloads [data-cancel]")
    assert "3 GB has arrived" in dialog.page.inner_text("#confirmModal")
    dialog.page.click("#confirmCancel")
    assert dialog.page.inner_text("#confirmCancel") == "Keep downloading"
    assert (stop, {"model": "qwen3:8b"}) not in dialog.asked

    dialog.page.click("#mbDownloads [data-cancel]")
    dialog.page.click("#confirmOk")
    dialog.wait_for_request(stop)
    dialog.says[PULLS] = {"pulls": []}
    dialog.page.wait_for_selector("#mbDownloads .mb-dl", state="detached")


def test_downloading_and_stopping_show_the_moment_they_are_pressed(dialog: Dialog) -> None:
    """With Cagentic busy nothing changed for seconds after Download, Cancel or the cross: people
    pressed again, or thought that it hadn't worked."""
    page = dialog.page
    dialog.open()
    card = page.locator('.mb-pick[data-row="qwen3:8b"]')
    dialog.hold(PULL)
    card.get_by_role("button", name="Download").click()
    sync_api.expect(card.get_by_role("progressbar")).to_be_visible()
    row = page.locator("#mbDownloads .mb-dl")
    sync_api.expect(row).to_contain_text("Starting download…")
    page.evaluate("mbPoll()")  # knows nothing of it yet, and must not take it away
    page.wait_for_timeout(200)
    assert row.count() == 1
    # Refused: it is as it was, and the reason is said.
    dialog.let_go(PULL, {"error": "That name can't be downloaded."})
    sync_api.expect(card.get_by_role("button", name="Download")).to_be_visible()
    sync_api.expect(page.locator("#mbToast.show")).to_have_text("That name can't be downloaded.")
    assert row.count() == 0

    running = {"pulls": [pull("qwen3:8b", total=5 * GB, completed=GB // 2)]}
    dialog.says[PULL] = dialog.says[PULLS] = running
    card.get_by_role("button", name="Download").click()
    sync_api.expect(row).to_contain_text("500 MB of 5 GB")
    cancel = "/api/models/pull/cancel"
    dialog.hold(cancel)
    row.get_by_role("button", name="Cancel").click()
    sync_api.expect(row).to_contain_text("Stopping…")
    assert row.get_by_role("button").count() == 0
    dialog.wait_held(cancel)
    dialog.let_go(cancel, 500)  # it goes on, and can be stopped again
    sync_api.expect(row.get_by_role("button", name="Cancel")).to_be_visible()
    failed = {"pulls": [pull("qwen3:8b", "error", error="The disk is full.")]}
    dialog.hold(cancel)
    row.get_by_role("button", name="Cancel").click()
    dialog.wait_held(cancel)
    dialog.says[PULLS] = failed
    dialog.let_go(cancel, failed)
    sync_api.expect(row).to_contain_text("The disk is full.")
    dismiss = "/api/models/pull/dismiss"
    dialog.hold(dismiss)
    row.get_by_role("button", name="Dismiss").click()
    sync_api.expect(row).to_have_count(0)


def test_a_cancel_that_did_not_end_it_all_says_so(dialog: Dialog) -> None:
    """A terminal went on with the same download, or the last byte had arrived a moment before. The
    page said "Stopped downloading" and kept to itself what the gateway said a second later."""
    page, name = dialog.page, "qwen3:8b"
    cancel, row = "/api/models/pull/cancel", page.locator("#mbDownloads .mb-dl")

    def stop_it(then: str) -> None:
        dialog.says[PULLS] = {"pulls": [pull(name, total=5 * GB, completed=GB // 2)]}
        page.evaluate("mbPoll()")
        sync_api.expect(row.get_by_role("button", name="Cancel")).to_be_visible()
        dialog.says[cancel] = {"pulls": [pull(name, "cancelled", status="Cancelled")]}
        dialog.says[PULLS] = {"pulls": [pull(name, "cancelled", status=then)]}
        row.get_by_role("button", name="Cancel").click()

    dialog.open()
    stop_it("Cancelled. Nothing was kept.")
    sync_api.expect(page.locator("#mbToast.show")).to_have_text("Stopped downloading Qwen3 8B.")
    page.wait_for_timeout(2500)
    assert row.count() == 0  # as it should be: nobody has to clear that away

    other = "Cancelled here. Another Cagentic, such as one in a terminal, is still downloading it."
    stop_it(other)
    sync_api.expect(row).to_contain_text(other)
    dialog.says[PULLS] = {"pulls": []}
    dialog.says["/api/models/pull/dismiss"] = {"pulls": []}
    row.get_by_role("button", name="Dismiss").click()
    sync_api.expect(row).to_have_count(0)

    late = "Cancelled too late: it is installed. Delete it under Installed."
    both = [model("llama3.2:3b"), model(name)]
    dialog.says[INSTALLED] = {"available": True, "reason": "", "models": both}
    stop_it(late)
    sync_api.expect(row).to_contain_text(late)
    sync_api.expect(row.get_by_role("button", name="Delete")).to_be_visible()

    # The window was closed after Cancel: then a message says it.
    dialog.says[INSTALLED] = {"available": True, "reason": "", "models": [model("llama3.2:3b")]}
    stop_it(other)
    page.keyboard.press("Escape")
    sync_api.expect(page.locator("#appToast.show")).to_contain_text(f"Qwen3 8B: {other}")


def test_a_download_that_waits_says_for_what_and_can_go_on_now(dialog: Dialog) -> None:
    """Without the internet the row said a speed or "waiting for the connection", its bar went on
    moving, and there was nothing to press for somebody whose cable was back in."""
    why = "The connection to the download server dropped. Trying again in 5s…"
    waits = pull("qwen3:8b", total=8 * GB, completed=2 * GB, status=why, waiting=True, stalled=9)
    dialog.says[PULLS] = {"pulls": [waits]}
    dialog.open()
    row = dialog.page.locator("#mbDownloads .mb-dl")
    sync_api.expect(row).to_contain_text(f"2 of 8 GB. {why}")
    assert row.get_by_role("button").all_inner_texts() == ["Try now", "Cancel"]
    dialog.says[PULLS] = {"pulls": [{**waits, "status": why.replace("5s", "4s")}]}
    sync_api.expect(row).to_contain_text("in 4s…")
    # Before its size is known there is nothing to show either, and nothing is moving.
    dialog.says[PULLS] = {"pulls": [{**waits, "total": 0, "completed": 0}]}
    sync_api.expect(row).not_to_contain_text("GB")
    assert "indeterminate" not in row.get_by_role("progressbar").get_attribute("class")

    dialog.says[PULLS] = {"pulls": [waits]}
    sync_api.expect(row).to_contain_text("2 of 8 GB")
    dialog.hold(PULL)
    row.get_by_role("button", name="Try now").click()
    sync_api.expect(row).to_contain_text("Trying again…")
    assert row.get_by_role("progressbar").get_attribute("aria-valuenow") == "25"
    dialog.wait_held(PULL)
    assert dialog.held[PULL][0][1]["model"] == "qwen3:8b"
    goes = {**waits, "waiting": False, "status": "Downloading…", "stalled": 0, "rate": 9_000_000}
    goes = {"pulls": [goes]}
    dialog.says[PULLS] = goes
    dialog.let_go(PULL, goes)
    sync_api.expect(row).to_contain_text("9 MB/s")
    assert row.get_by_role("button").all_inner_texts() == ["Cancel"]


def test_a_model_that_is_still_being_tried_out_can_be_used_already(dialog: Dialog) -> None:
    """It is installed then, and trying out a big one takes a minute. All its row had was Cancel, for
    which it was too late, and the file list went on saying 100%."""
    page, name = dialog.page, "hf.co/acme/Tiny-GGUF:Q4_K_M"
    busy = pull(name, status="Downloaded. Checking the files…", total=GB, completed=GB)
    dialog.says[PULLS] = {"pulls": [busy]}
    dialog.open("Hf")
    page.click('#mbList [data-row="acme/Tiny-GGUF"]')
    row, file_row = page.locator("#mbDownloads .mb-dl"), page.locator("#mbDetail .mb-quant")
    sync_api.expect(file_row.get_by_role("progressbar")).to_be_visible()
    assert row.get_by_role("button").all_inner_texts() == ["Cancel"]
    both = [model("llama3.2:3b"), model(name)]
    dialog.says[INSTALLED] = {"available": True, "reason": "", "models": both}
    tried = {**busy, "status": "Downloaded. Making sure it runs…", "usable": True}
    dialog.says[PULLS] = {"pulls": [tried]}
    sync_api.expect(row.get_by_role("button")).to_have_text(["Use"])
    sync_api.expect(file_row.get_by_role("button", name="Use")).to_be_visible()
    sync_api.expect(page.locator("#mbTabInstalled")).to_contain_text("2")
    dialog.says[USE] = lambda asked: {"model": asked["model"]}
    dialog.says[LOAD] = {"models": []}
    dialog.says[CATALOG] = {"active": name, "groups": []}  # what the page asks for after a choice
    row.get_by_role("button", name="Use Tiny").click()
    # At the click, before anything has answered.
    assert page.inner_text("#msName") == "Tiny"
    page.wait_for_selector("#modelsModal", state="hidden")


def test_a_name_that_nobody_has_leads_to_one_that_exists(dialog: Dialog) -> None:
    """ "Gemma 3 8B" sounds right and doesn't exist. Its row told people to check the name, and left
    the looking to them."""
    page = dialog.page
    why = "That model or size wasn't found. Check the name, or pick one from the list."
    lost = {"error": why, "detail": "pull model manifest: file does not exist", "can_retry": False}
    names = ["gemma3:8b", "somebody/notamodel:7b"]
    dialog.says[PULLS] = {"pulls": [pull(name, "error", **lost) for name in names]}
    dialog.open("Installed")
    row = page.locator("#mbDownloads .mb-dl")
    sync_api.expect(row).to_have_count(2)
    # Only the size is wrong: the ones there are.
    row.nth(0).get_by_role("button", name="Pick another").click()
    sync_api.expect(page.locator("#mbDetail h3")).to_have_text("Gemma 3")
    sync_api.expect(page.locator("#mbDetail .mb-quant code")).to_have_text("4B")
    # The name that just failed isn't offered for download again beside them.
    assert page.locator("#mbList .mb-direct").count() == 0
    # Not in Ollama's library at all: what Hugging Face has by that name.
    row.nth(1).get_by_role("button", name="Pick another").click()
    dialog.until(
        lambda: (SEARCH, {"q": "notamodel 7b", "sort": "trending"}) in dialog.asked, "the search"
    )
    assert page.get_attribute("#mbTabHf", "aria-selected") == "true"
    assert page.input_value("#mbSearch") == "notamodel 7b"


def test_the_pages_that_a_failed_download_speaks_of_are_a_click_away(dialog: Dialog) -> None:
    """ "If its page asks you to accept a licence, accept it": which page, and where?"""
    locked = "Hugging Face won't hand over this model: it is gated, private or no longer there. If its page asks you to accept a licence, accept it, add your Ollama key at huggingface.co/settings/keys, then try again."
    old = "This model needs a newer Ollama than the one installed. Update Ollama from ollama.com/download, then download it again."
    rows = [
        pull("hf.co/acme/Locked-GGUF:Q4_K_M", "error", error=locked, can_retry=True),
        pull("qwen3:8b", "error", error=old, can_retry=True),
    ]
    dialog.says[PULLS] = {"pulls": rows}
    dialog.open()
    row = dialog.page.locator("#mbDownloads .mb-dl")
    sync_api.expect(row).to_have_count(2)
    links = "links => links.map(a => [a.textContent, a.href, a.target])"
    assert row.nth(0).locator("a").evaluate_all(links) == [
        ["its page", "https://huggingface.co/acme/Locked-GGUF", "_blank"],
        ["huggingface.co/settings/keys", "https://huggingface.co/settings/keys", "_blank"],
    ]
    assert row.nth(1).locator("a").evaluate_all(links) == [
        ["ollama.com/download", "https://ollama.com/download", "_blank"]
    ]
    assert locked in row.nth(0).inner_text()


def test_a_download_shows_how_far_it_is_outside_the_window_too(dialog: Dialog) -> None:
    """Closing the window left nothing to see of a download that goes on for half an hour."""
    row = pull("qwen3:8b", total=8 * GB, completed=2 * GB, status="Downloading…")
    dialog.says[PULLS] = {"pulls": [{**row, "rate": 90_000_000, "eta": 67}]}
    dialog.open()
    dialog.page.wait_for_selector("#mbDownloads .mb-dl")
    assert "2 of 8 GB · 90 MB/s · about 1 min left" in dialog.page.inner_text("#mbDownloads")
    dialog.page.keyboard.press("Escape")
    assert dialog.page.inner_text("#sidebarPullBadge") == "25%"
    dialog.page.click("#modelSwitch")
    dialog.page.click("#mmPulls:has-text('Downloading Qwen3 8B · 25%')")
    dialog.page.wait_for_selector("#mbDownloads .mb-dl")


def test_the_sidebar_counts_two_downloads_instead_of_going_backwards(dialog: Dialog) -> None:
    """One percentage for both of them: 38% became 2% with the second one's first byte, and 70%
    after 83% when the smaller one was done."""
    page, badge = dialog.page, dialog.page.locator("#sidebarPullBadge")
    small = pull("qwen3:8b", total=4 * GB, completed=3 * GB)
    dialog.says[PULLS] = {"pulls": [small]}
    page.reload()
    sync_api.expect(badge).to_have_text("75%")
    dialog.says[PULLS] = {"pulls": [small, pull("gemma3:27b", total=16 * GB)]}
    sync_api.expect(badge).to_have_text("2 downloads")
    title = "Downloading 2 models \u00b7 15%"
    sync_api.expect(page.locator("#sidebarModelsBtn")).to_have_attribute("title", title)
    dialog.says[PULLS] = {"pulls": [pull("gemma3:27b", total=16 * GB, completed=4 * GB)]}
    sync_api.expect(badge).to_have_text("25%")


def test_a_model_that_is_only_tried_out_is_no_download_any_more(dialog: Dialog) -> None:
    """Magnitude tries a new model out for up to five minutes: "Downloading … 100%" all that time,
    and the next download stood at "80%" with its first byte."""
    page, trying = dialog.page, "Downloaded. Making sure it runs…"
    here = pull("gemma3:4b", total=8 * GB, completed=8 * GB, status=trying, usable=True)
    comes = pull("qwen3:8b", total=2 * GB, completed=GB // 2, status="Downloading…")
    dialog.says[PULLS] = {"pulls": [comes, here]}
    page.reload()
    page.wait_for_selector("#sidebarPullBadge:has-text('25%')")
    page.click("#modelSwitch")
    assert page.inner_text("#mmPulls") == "Downloading Qwen3 8B · 25%"
    dialog.says[PULLS] = {"pulls": [here]}
    page.wait_for_selector(f"#mmPulls:has-text('Gemma 3 4B: {trying}')")
    # "100%" stood there for the minutes this takes, and "Ready" after it: what is ready?
    assert page.inner_text("#sidebarPullBadge") == "Checking"
    dialog.says[PULLS] = {"pulls": [{**here, "state": "done", "status": "Ready to use"}]}
    page.wait_for_selector("#mmPulls:has-text('Gemma 3 4B is ready to use')")
    assert page.inner_text("#sidebarPullBadge") == "Downloaded"
    # From its first moment on, a small model is so many of its MB, not "0 GB of 523 MB".
    small = pull("qwen3:0.6b", total=523_000_000, status="Downloading…")
    dialog.says[PULLS] = {"pulls": [small]}
    page.click("#mmPulls")
    page.wait_for_selector("#mbDownloads .mb-dl-meta:has-text('0 of 523 MB')")


def test_the_menu_counts_the_downloads_that_ended(dialog: Dialog) -> None:
    """Two failed over night, and "Gemma 3 4B wasn’t downloaded" was all the menu said."""
    page, strip = dialog.page, sync_api.expect(dialog.page.locator("#mmPulls"))
    two = ["gemma3:4b", "qwen3:8b"]
    dialog.says[PULLS] = {"pulls": [pull(name, "error", error="No internet.") for name in two]}
    page.reload()
    page.click("#modelSwitch")
    strip.to_have_text("2 models weren’t downloaded")
    dialog.says[PULLS] = {"pulls": [pull(name, "done", warning="Too new.") for name in two]}
    page.evaluate("mbPoll()")
    strip.to_have_text("2 models can’t run here")
    dialog.says[PULLS] = {"pulls": [pull(name, "done") for name in two]}
    page.evaluate("mbPoll()")
    strip.to_have_text("2 models are ready to use")
    # One of them is named, and what went wrong comes before what went well.
    dialog.says[PULLS] = {"pulls": [pull(two[0], "done"), pull(two[1], "error", error="Full.")]}
    page.evaluate("mbPoll()")
    strip.to_have_text("Qwen3 8B wasn’t downloaded")
    assert page.inner_text("#sidebarPullBadge") == "Failed"


def test_no_notice_about_a_model_that_the_header_is_at_work_with(dialog: Dialog) -> None:
    """Chosen while it was tried out, the model was "ready" in a notice right beside "Loading 14s".
    And ready is what a model in memory is; this one is downloaded."""
    page, note = dialog.page, dialog.page.locator("#appToast.show")
    mine, other = "gemma3:4b", "qwen3:8b"
    dialog.says[INSTALLED] = {"available": True, "models": [model(mine), model(other)]}
    dialog.says[LOADED] = {
        **{"available": True, "ollama": "running", "big": False},
        "models": [{"name": mine, "state": "loading", "since": 14, "waits_for": ""}],
    }
    page.evaluate("mbRefreshSettings=async()=>{}")  # the gateway of these tests has another model
    dialog.choose(mine)
    page.evaluate("memPoll()")
    dialog.until(lambda: "Loading" in page.inner_text("#msState"), "the header to say so")
    dialog.says[PULLS] = {"pulls": [pull(mine), pull(other)]}
    page.evaluate("mbPoll()")
    dialog.until(lambda: page.evaluate("mb.said.length") == 2, "the downloads")
    # The page clears the row of a model that is in use, as nobody needs that one any more.
    dialog.says[PULL + "/dismiss"] = {"pulls": [pull(other)]}
    dialog.says[PULLS] = {"pulls": [pull(mine, "done"), pull(other)]}
    dialog.wait_for_request(PULL + "/dismiss")
    page.wait_for_timeout(400)
    assert note.count() == 0
    dialog.says[PULLS] = {"pulls": [pull(other, "done")]}
    sync_api.expect(note).to_contain_text("Qwen3 8B is downloaded.")
    assert note.get_by_role("button", name="Use").is_visible()


def test_the_notice_about_a_download_offers_only_what_can_be_done(dialog: Dialog) -> None:
    """ "Nomic Embed Text is downloaded. Use": the header had its name for a blink and went back, and
    nobody said that this one can't chat. A Use that was refused for any other reason was as quiet."""
    page, note = dialog.page, dialog.page.locator("#appToast.show")
    texts, chats = "nomic-embed-text", "qwen3:8b"
    dialog.choose("gemma3:4b")
    dialog.says[INSTALLED] = {
        "available": True,
        "models": [model(texts, can_chat=False), model(chats), model("gemma3:4b")],
    }
    page.evaluate("mbRefreshSettings=async()=>{}")  # the gateway of these tests has another model
    use = note.get_by_role("button", name="Use")
    for name, title in ((texts, "Nomic Embed Text"), (chats, "Qwen3 8B")):
        dialog.says[PULLS] = {"pulls": [pull(name)]}
        page.evaluate("mbPoll()")
        dialog.until(lambda: page.evaluate("mb.said.length") == 1, "the download")
        page.wait_for_timeout(100)
        dialog.says[PULLS] = {"pulls": [pull(name, "done")]}
        sync_api.expect(note).to_contain_text(title + " is downloaded.")
        assert use.is_visible() == (name == chats)

    dialog.says[USE] = 400
    use.click()
    sync_api.expect(note).to_contain_text("the server said no")


def test_a_download_that_cagentic_was_closed_on_is_told_when_it_opens(dialog: Dialog) -> None:
    """Somebody lets it run over night, and Windows restarts for an update. The only word about it
    was in the Models window, which nobody opens to look for one."""
    page = dialog.page
    why = "It didn't finish, because Cagentic was closed. What had arrived was removed."
    row = pull("gemma3:4b", "error", error=why, interrupted=True, can_retry=True)
    dialog.says[PULLS] = {"pulls": [row]}
    page.reload()
    note = page.locator("#appToast.show")
    sync_api.expect(note).to_contain_text(
        "Gemma 3 4B didn’t finish downloading, because Cagentic was closed."
    )
    # The window has a row for it with the same button, so one of the two is enough there.
    page.click("#sidebarModelsBtn")
    assert note.count() == 0
    sync_api.expect(page.locator("#mbDownloads")).to_contain_text("Cagentic was closed")
    page.click("#modelsClose")
    page.evaluate("localStorage.removeItem('cagentic_told_interrupted')")
    page.reload()
    page.evaluate("memPaint()")  # which takes a notice about a load away when the load is over
    sync_api.expect(note).to_contain_text("because Cagentic was closed.")
    # It is still to be seen when the message has gone, until it is dismissed or tried again.
    assert page.inner_text("#sidebarPullBadge") == "Failed"
    assert "Gemma 3 4B" in page.get_attribute("#sidebarModelsBtn", "title")
    dialog.says[PULL] = {"pulls": [pull("gemma3:4b")]}
    note.get_by_role("button", name="Try again").click()
    dialog.wait_for_request(PULL)
    assert next(asked for path, asked in dialog.asked if path == PULL)["model"] == "gemma3:4b"
    # Once for each start of the app: a page that is loaded again doesn't begin with it again.
    page.reload()
    page.wait_for_selector("#sidebarPullBadge:has-text('Failed')")
    page.wait_for_timeout(300)  # the files are asked for once more, and the page closes after this
    assert note.count() == 0

    # More than one: to the window, where each has its button.
    dialog.says[PULLS] = {"pulls": [row, {**row, "model": "qwen3:8b"}]}
    page.evaluate("localStorage.removeItem('cagentic_told_interrupted')")
    page.reload()
    sync_api.expect(note).to_contain_text("2 downloads didn’t finish, because Cagentic was closed.")
    note.get_by_role("button", name="Show").click()
    sync_api.expect(
        page.locator("#mbDownloads").get_by_role("button", name="Try again")
    ).to_have_count(2)


def test_the_keyboard_stays_where_it_was_when_a_list_is_drawn_again(dialog: Dialog) -> None:
    """Any news about any download redraws the open tab, and whoever used it by keyboard was sent
    back to the top of the page."""
    dialog.open("Installed")
    dialog.page.focus("#mbList [data-dots]")
    dialog.says[PULLS] = {"pulls": [pull("gemma3:4b")]}
    dialog.page.wait_for_selector("#mbDownloads .mb-dl", timeout=8000)
    assert dialog.page.evaluate("document.activeElement.hasAttribute('data-dots')")
    # The three dots are a switch: the second press closes what the first one opened.
    dialog.page.keyboard.press("Enter")
    dialog.page.wait_for_selector("#ctxMenu:not(.hidden)")
    dialog.page.keyboard.press("Escape")
    dialog.page.wait_for_selector("#ctxMenu", state="hidden")
    assert dialog.page.is_visible("#mbPanel")


def test_the_keyboard_is_never_on_nothing_after_a_button_that_goes_away(dialog: Dialog) -> None:
    """A bar took the place of the Download that was pressed, and the memory buttons were hidden for
    a moment whenever the list was drawn again. The next Tab began at the top of the page."""
    page = dialog.page
    size = "hf.co/acme/Tiny-GGUF:Q4_K_M"
    at = "(document.activeElement.closest('[data-row]')||document.activeElement).dataset.row"
    dialog.open("Hf")
    page.click("#mbList .mb-row:has-text('Tiny')")
    page.focus("#mbQuants [data-pull]")
    dialog.says[PULL] = dialog.says[PULLS] = {"pulls": [pull(size, total=GB, completed=GB // 2)]}
    page.keyboard.press("Enter")
    sync_api.expect(page.locator("#mbQuants [role=progressbar]")).to_be_visible()
    assert page.evaluate(at) == size
    dialog.says[INSTALLED] = {"available": True, "models": [model(size)]}
    dialog.says[PULLS] = {"pulls": [pull(size, "done")]}
    sync_api.expect(page.locator("#mbQuants [data-use]")).to_be_focused(timeout=8000)

    # A row that is a button itself keeps the focus too, and its place in the order of Tab.
    page.focus("#mbList .mb-row:has-text('Tiny')")
    page.evaluate("mbRenderHfList()")
    sync_api.expect(page.locator("#mbList .mb-row:has-text('Tiny')")).to_be_focused()
    assert page.evaluate("document.activeElement.tabIndex") == 0

    row = {"name": "llama3.2:3b", "state": "loaded", "size": 2 * GB, "error": ""}
    dialog.says[LOADED] = {"available": True, "ollama": "running", "big": False, "models": [row]}
    dialog.says[INSTALLED] = {"available": True, "models": [model("llama3.2:3b")]}
    page.evaluate("mbSelectTab('installed'); mbRefreshInstalled(); memPoll()")
    unload = page.locator('#mbList [data-mem="llama3.2:3b"]')
    sync_api.expect(unload).to_have_text("Unload")
    unload.focus()
    page.evaluate("mbRenderInstalled()")
    sync_api.expect(unload).to_be_focused()


def test_a_model_that_arrives_pushes_no_row_from_under_the_pointer(dialog: Dialog) -> None:
    """The newest is on top, so a download that ended moved every row down by one, and the click meant
    for the first one's button pressed that of the new one."""
    here = [model("llama3.2:3b"), model("gemma3:4b")]
    dialog.says[INSTALLED] = {"available": True, "models": here}
    dialog.open("Installed")
    page = dialog.page
    sync_api.expect(page.locator("#mbList .mb-row")).to_have_count(2)
    page.hover("#mbList .mb-row-title >> nth=0")
    dialog.says[INSTALLED] = {"available": True, "models": [model("qwen3:8b"), *here]}
    page.evaluate("mbRefreshInstalled()")
    sync_api.expect(page.locator("#mbList .mb-row")).to_have_count(3)
    assert dialog.rows() == ["Llama 3.2 3B", "Gemma 3 4B", "Qwen3 8B"]
    # What is sorted or looked for on purpose isn't held back by that.
    page.evaluate("mb.order='name'; mbShowInstalled()")
    assert dialog.rows() == ["Gemma 3 4B", "Llama 3.2 3B", "Qwen3 8B"]
    page.mouse.move(2, 2)
    page.evaluate("mb.order=''; mbShowInstalled()")
    assert dialog.rows() == ["Qwen3 8B", "Llama 3.2 3B", "Gemma 3 4B"]


def test_the_installed_models_are_reached_with_the_keys(dialog: Dialog) -> None:
    """Arrow down did nothing there: the first button of the list is a hidden one, and the rows aren't
    buttons themselves."""
    here = [model(f"qwen3:{n}b") for n in range(1, 21)]
    dialog.says[INSTALLED] = {"available": True, "models": here}
    dialog.open("Installed")
    page = dialog.page
    sync_api.expect(page.locator("#mbList .mb-row")).to_have_count(20)
    row = "document.activeElement.closest('[data-row]')?.dataset.row"

    def at(key: str) -> str:
        page.keyboard.press(key)
        return page.evaluate(row)

    page.focus("#mbSearch")
    assert at("ArrowDown") == "qwen3:1b"
    assert at("ArrowDown") == "qwen3:2b"
    assert at("PageDown") == "qwen3:9b"
    assert at("End") == "qwen3:20b"
    assert at("PageDown") == "qwen3:20b"
    assert at("Home") == "qwen3:1b"
    page.keyboard.press("ArrowUp")
    sync_api.expect(page.locator("#mbSearch")).to_be_focused()


def test_an_installed_model_says_exactly_which_file_it_is(dialog: Dialog) -> None:
    """ "Muse Glimmer 1.5 30B, 16.4 GB" was all there was to see: which quantization it is, whose
    upload and how long a context it takes stood nowhere (Mete, Jan 2027, on a phone)."""
    name = "hf.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:IQ3_S"
    more = {"quant": "IQ3_S", "longest": 262144, "context": 65536, "pictures": 38 * GB // 10}
    glimmer = model(name, 164 * GB // 10, params="30B", digest="0123456789ab", **more)
    dialog.says[INSTALLED] = {
        "available": True,
        "models": [glimmer, model("llama3.2:3b", quant="")],
    }
    page, expect = dialog.page, sync_api.expect
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate("openModels('installed')")
    row = page.locator("#mbList .mb-row").first
    expect(row.locator(".mb-row-quant")).to_have_text("IQ3_S")
    unfold = row.locator(".mb-unfold")
    unfold.click()
    about = row.locator(".mb-about")
    said = "256K tokens at most, set to 64K"
    for text in (name, "3.8 GB of it for seeing pictures", said, "0123456789ab", "30B"):
        expect(about).to_contain_text(text)
    link = about.locator("a")
    page_of_it = "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
    expect(link).to_have_attribute("href", page_of_it)
    assert page.evaluate("$('#mbList').scrollWidth <= $('#mbList').clientWidth")
    # The list is drawn again whenever something changes, and that closed nothing.
    page.evaluate("mbRerender()")
    expect(about).to_be_visible()
    unfold.click()
    expect(about).to_have_count(0)
    # Where nobody says it, that is what it says.
    page.locator("#mbList .mb-unfold").last.click()
    expect(page.locator("#mbList .mb-about")).to_contain_text("The file doesn’t say")


def test_the_sizes_that_do_not_suit_this_computer_are_folded_away(dialog: Dialog) -> None:
    """A repository opened on two dozen names like Q5_K_S, the worst of them on top."""
    labels = ["Q2_K", "Q3_K_M", "Q4_K_S", "Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
    dialog.says[FILES] = lambda q: {
        "quants": [file(q["repo"], label) for label in labels],
        "recommended": f"hf.co/{q['repo']}:Q4_K_M",
    }
    dialog.open("Hf")
    dialog.page.click("#mbList .mb-row")
    dialog.page.wait_for_selector("#mbQuants .mb-quant.lead")
    seen = "#mbQuants .mb-quant:visible code"
    assert dialog.page.locator(seen).all_inner_texts() == ["Q4_K_M"]
    dialog.page.click("#mbQuants [data-fold]:has-text('6 other sizes')")
    assert len(dialog.page.locator(seen).all_inner_texts()) == 7


# -- before there is a model ------------------------------------------------------------


def _without_a_model(dialog: Dialog, shows: str = "#firstModel [data-pull]") -> None:
    """The first screen of somebody who has no model yet."""

    def bootstrap(route: Any) -> None:
        body, now = route.fetch().json(), dialog.says[CATALOG]["active"]
        body["settings"].update(model=now, models=[now] if now else [])
        body["current"].update(model=now, messages=[])
        route.fulfill(json={**body, "model": now})

    def settings(route: Any) -> None:
        now = dialog.says[CATALOG]["active"]
        route.fulfill(json={**route.fetch().json(), "model": now, "models": [now] if now else []})

    dialog.says[CATALOG] = {"active": "", "groups": [], "local_available": True, "effort": ""}
    dialog.page.route("**/api/bootstrap", bootstrap)
    dialog.page.route("**/api/settings", settings)
    dialog.says[INSTALLED] = {"available": True, "reason": "", "models": []}
    dialog.says[RECOMMENDED]["picks"] = [
        {"model": "qwen3:30b", "role": "best", "caps": [], "fit": "good", "size": 19 * GB},
        {"model": "qwen3:4b", "role": "fast", "caps": [], "fit": "good", "size": 3 * GB},
    ]
    dialog.page.reload()
    dialog.page.wait_for_selector(shows)


def test_a_first_model_is_one_click_away_and_the_first_message_can_wait_for_it(
    dialog: Dialog,
) -> None:
    """The first screen sent people without a model to a window with four tabs, and the box they
    were to write in did nothing until the download was over and the model chosen by hand."""
    _without_a_model(dialog)
    page = dialog.page
    assert "Qwen3 30B" in page.inner_text("#firstModel")
    assert "Start with a smaller one" in page.inner_text("#starterPromptList")

    row = pull("qwen3:30b", total=19 * GB, completed=2 * GB, status="Downloading…")
    dialog.says[PULL] = dialog.says[PULLS] = {"pulls": [row]}
    dialog.hold(PULL)
    page.click("#firstModel [data-pull]")
    page.wait_for_selector("#firstModel .mb-bar")
    # The next thing to do is to write, so that is where the keyboard is, before the gateway has said
    # a word. It was on Cancel until then, and the first space bar stopped the download.
    page.keyboard.type("Hello there")
    page.keyboard.press("Enter")
    assert "Sent when Qwen3 30B is ready" in page.inner_text("#queueBox")
    # "Write your first message now" had been done, and the header said "Choose a model".
    assert "Nothing more to do" in page.inner_text(".j-empty-sub")
    dialog.wait_held(PULL)
    dialog.let_go(PULL)
    header = ["Qwen3 30B", "Downloading 10%"]
    dialog.until(lambda: page.inner_text("#modelSwitch").split("\n") == header, "the header")
    asked = {"model": "qwen3:30b", "label": "Qwen3 30B", "anyway": False, "setup": False}
    assert [a for a in dialog.asked if a[0].startswith(PULL) and a[0] != PULLS] == [(PULL, asked)]

    sent: list[str] = []

    def chat(route: Any) -> None:
        sent.append(route.request.post_data_json["message"])
        route.fulfill(
            body='data: {"kind":"done"}\n\n', headers={"content-type": "text/event-stream"}
        )

    page.route("**/api/chat", chat)
    dialog.says[USE] = lambda asked: {"model": asked["model"]}
    dialog.says[LOAD] = {"models": []}
    dialog.says[CATALOG] = {**dialog.says[CATALOG], "active": "qwen3:30b"}
    dialog.says[INSTALLED] = {"available": True, "reason": "", "models": [model("qwen3:30b")]}
    dialog.hold(INSTALLED)
    dialog.says[PULLS] = {"pulls": [{**row, "state": "done", "status": "Ready"}]}
    # Until it was chosen, the header asked to "Choose a model" once more.
    dialog.wait_held(INSTALLED)
    header = ["Qwen3 30B", "Almost ready"]
    dialog.until(lambda: page.inner_text("#modelSwitch").split("\n") == header, "the header")
    dialog.let_go(INSTALLED)
    dialog.until(lambda: sent == ["Hello there"], "the message that waited")
    assert page.inner_text("#msName") == "Qwen3 30B"
    # "Qwen3 30B is ready." stood over the chat while the line below it said that it was loading.
    page.wait_for_timeout(300)  # the files are asked for once more, and the page closes after this
    assert page.query_selector("#appToast.show") is None


def test_a_window_that_comes_to_the_front_shows_a_download_started_in_another(
    dialog: Dialog,
) -> None:
    """It knew of the download only once its Models window was opened."""
    page = dialog.page
    row = pull("qwen3:30b", total=19 * GB, completed=2 * GB, status="Downloading…")
    dialog.says[PULLS] = {"pulls": [row]}
    page.wait_for_timeout(400)
    assert page.inner_text("#sidebarPullBadge") == ""
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    dialog.until(lambda: page.inner_text("#sidebarPullBadge") == "10%", "how far it is")


def test_a_message_without_a_model_waits_where_it_can_be_seen(dialog: Dialog) -> None:
    """Enter only moved the focus to the Download button. Nothing said why nothing was sent."""
    _without_a_model(dialog)
    page = dialog.page
    page.click("#input")
    page.keyboard.type("Hello there")
    page.keyboard.press("Enter")
    assert page.inner_text("#queueBox").split() == "Sent when you have a model Hello there".split()
    assert page.evaluate("document.activeElement.closest('#firstModel') !== null")
    assert page.input_value("#input") == ""


def test_of_two_first_downloads_the_sooner_one_is_waited_for(dialog: Dialog) -> None:
    """An hour is long, and the smaller model that had been on offer went away with the click on the
    big one. Whoever found it again saw only the download asked for last, and read that the message
    goes out when that one is ready. It goes out with the first of them."""
    big = pull("qwen3:30b", total=19 * GB, completed=GB, status="Downloading…")
    dialog.says[PULLS] = {"pulls": [big]}
    _without_a_model(dialog, "#firstModel .mb-dl")
    page = dialog.page
    page.fill("#input", "Hello there")
    page.keyboard.press("Enter")
    sync_api.expect(page.locator("#queueHead")).to_have_text("Sent when Qwen3 30B is ready")
    small = pull("qwen3:4b", total=3 * GB, completed=GB // 2, status="Downloading…")
    both = {"pulls": [big, small]}
    dialog.says[PULL] = dialog.says[PULLS] = both
    page.click("#starterPromptList .qcard:has-text('Start with a smaller one')")
    names = page.locator("#firstModel .mb-dl-name")
    sync_api.expect(names).to_have_text(["Qwen3 30B", "Qwen3 4B"])
    assert [asked["model"] for path, asked in dialog.asked if path == PULL] == ["qwen3:4b"]
    sync_api.expect(page.locator("#queueHead")).to_have_text("Sent when Qwen3 4B is ready")
    assert page.inner_text(".j-empty-title") == "Your models are on their way"
    assert "Qwen3 4B answers as soon as" in page.inner_text(".j-empty-sub")
    assert "smaller" not in page.inner_text("#starterPromptList")
    boxes = [row.bounding_box() for row in page.locator("#firstModel .mb-dl").all()]
    assert boxes[1]["y"] > boxes[0]["y"] + boxes[0]["height"]  # two cards, not one on the other
    # One that fails beside the other says so here too: only the one still running was shown.
    failed = pull("qwen3:4b", state="error", error="The disk is full.", status="Failed")
    dialog.says[PULL] = dialog.says[PULLS] = {"pulls": [big, failed]}
    sync_api.expect(page.locator("#firstModel")).to_contain_text("The disk is full.")
    sync_api.expect(names).to_have_text(["Qwen3 30B", "Qwen3 4B"])
    assert page.inner_text(".j-empty-title") == "Your model is on its way"
    sync_api.expect(page.locator("#queueHead")).to_have_text("Sent when Qwen3 30B is ready")


def test_a_double_click_is_one_click(dialog: Dialog) -> None:
    """Many people double-click everything. Cancel had taken the place of Download by the second click,
    so the first model never began to arrive."""
    _without_a_model(dialog)
    page = dialog.page
    row = pull("qwen3:30b", total=19 * GB, completed=GB // 2, status="Downloading…")
    dialog.says[PULL] = {"pulls": [row]}
    dialog.says["/api/models/pull/cancel"] = {"pulls": []}

    def pressed() -> list[str]:
        page.wait_for_timeout(200)
        return [path.rpartition("/")[2] for path, _ in dialog.asked if path.startswith(PULL + "/")]

    dialog.says[PULLS] = {"pulls": [row]}
    page.locator("#firstModel [data-pull]").click(click_count=3)  # nor does a third press
    page.wait_for_selector("#firstModel [data-cancel]")
    assert pressed() == []
    page.keyboard.type("Hi there")  # and the second one didn't take the keyboard to Cancel either
    assert pressed() == []
    assert page.input_value("#input") == "Hi there"
    # The same with a download that failed, where Cancel comes in the place of "Try again".
    dialog.says[PULLS] = {"pulls": [{**row, "state": "error", "can_retry": True}]}
    again = page.locator("#firstModel").get_by_role("button", name="Try again")
    again.focus()
    dialog.says[PULLS] = {"pulls": [row]}
    page.keyboard.press("Enter")
    page.keyboard.press("Enter")
    page.wait_for_selector("#firstModel [data-cancel]")
    assert pressed() == []

    # Two clicks with a moment between them are two.
    cancel = page.locator("#firstModel [data-cancel]")
    cancel.click()
    dialog.until(lambda: pressed() == ["cancel"], "the download that was cancelled")
    # A menu doesn't open and close, and a window that opened over the button keeps the keyboard.
    page.locator("#modelSwitch").dblclick()
    page.wait_for_timeout(100)
    assert page.locator("#modelMenu").is_visible()
    page.locator("#sidebarModelsBtn").dblclick()
    page.wait_for_timeout(100)
    assert page.locator("#modelsModal").is_visible()
    assert page.evaluate("document.activeElement.closest('#modelsModal') !== null")


def _where(spot: Any) -> dict:
    """Its place on the screen. A list that is being drawn again has none for a moment."""
    for _ in range(100):
        if box := spot.bounding_box():
            return box
        spot.page.wait_for_timeout(20)
    raise AssertionError(f"nowhere on the screen: {spot}")


def _press(page: Any, spot: dict, times: int = 1) -> None:
    """A real mouse on *spot*, pressing the same place *times* times, whatever is there by then."""
    x, y = spot["x"] + spot["width"] / 2, spot["y"] + spot["height"] / 2
    page.mouse.move(x, y)
    for n in range(1, times + 1):
        page.mouse.down(click_count=n)
        page.mouse.up(click_count=n)
        page.wait_for_timeout(60)


def test_a_double_click_on_delete_does_not_answer_the_question_too(dialog: Dialog) -> None:
    """In a tall, narrow window the question's Delete comes up under the menu's. Both say "Delete",
    so the second click counted, and a model of 36 GB was gone without anybody having been asked."""
    page = dialog.page
    dialog.open("Installed")
    page.click("#mbList [data-dots]")
    page.click("#ctxMenu [data-do=delete]")
    yes = _where(page.locator("#confirmOk"))
    page.click("#confirmCancel")
    page.click("#mbList [data-dots]")
    item = page.locator("#ctxMenu [data-do=delete]")
    at = _where(item)
    page.evaluate(
        """([x, y]) => { const m = document.querySelector('#ctxMenu');
          m.style.left = m.offsetLeft + x + 'px'; m.style.top = m.offsetTop + y + 'px'; }""",
        [yes["x"] - at["x"], yes["y"] - at["y"]],
    )
    _press(page, {**_where(item), "width": yes["width"]}, 2)
    assert page.locator("#confirmModal").is_visible()
    assert not [path for path, _ in dialog.asked if path.endswith("/delete")]


def test_a_double_click_puts_one_download_away_and_not_the_next(dialog: Dialog) -> None:
    """The rows move up when one is gone, so the second click hit the cross of the next one."""
    rows = [pull(n, "error", error="It didn’t arrive.") for n in ("qwen3:4b", "qwen3:8b", "a:1b")]
    dialog.says[PULLS] = {"pulls": rows}

    def dismiss(asked: dict) -> dict:
        dialog.says[PULLS] = {
            "pulls": [r for r in dialog.says[PULLS]["pulls"] if r["model"] != asked["model"]]
        }
        return dialog.says[PULLS]

    dialog.says[PULL + "/dismiss"] = dismiss
    dialog.open()
    cross = dialog.page.locator("#mbDownloads [data-dismiss]").nth(1)
    _press(dialog.page, _where(cross), 2)
    dialog.page.wait_for_timeout(200)
    assert [r["model"] for r in dialog.says[PULLS]["pulls"]] == ["qwen3:4b", "a:1b"]


def test_a_press_counts_when_the_list_is_drawn_again_under_it(dialog: Dialog) -> None:
    """A poll drew the list between press and release: the browser drops such a click, and the one
    pressed right after it was taken for the second half of a double click."""
    page = dialog.page
    dialog.says["/api/model"] = {"model": "llama3.2:3b"}
    dialog.says[LOAD] = {"models": []}
    dialog.open("Installed")
    use = _where(page.locator("#mbList [data-use]"))
    page.mouse.move(use["x"] + use["width"] / 2, use["y"] + use["height"] / 2)
    page.mouse.down()
    page.evaluate("mbRenderInstalled()")
    page.mouse.up()
    dialog.wait_for_request("/api/model")
    # A press that slides off its button is still none, and neither is one whose row is gone.
    dialog.says["/api/model"] = 500
    dialog.open("Installed")
    page.evaluate("mbRefreshInstalled()")
    dialog.hold(INSTALLED)  # a list that came now would bring the row back
    del dialog.asked[:]
    dots = _where(page.locator("#mbList [data-dots]"))
    page.mouse.move(dots["x"] + 5, dots["y"] + 5)
    page.mouse.down()
    page.evaluate("mb.installed=[]; mbRenderInstalled()")
    page.mouse.up()
    page.wait_for_timeout(100)
    assert not page.locator("#ctxMenu").is_visible()


def test_the_tabs_stand_still_when_the_window_opens(dialog: Dialog) -> None:
    """The number beside "Installed" came a moment after the window and pushed the tabs aside, under
    a pointer that was on its way to one of them. The menu's list knows it from the start."""
    page = dialog.page
    here = [model(f"m{i}:8b") for i in range(12)]
    dialog.says[INSTALLED] = {"available": True, "models": here}
    dialog.says[CATALOG] = {"active": "", "groups": [], "installed": 12}
    page.evaluate("loadModelCatalog()")
    dialog.wait_for_request(CATALOG)
    dialog.hold(INSTALLED)
    dialog.open()
    left = "document.querySelector('#mbTabRec').offsetLeft"
    before = page.evaluate(left)
    dialog.wait_held(INSTALLED)
    dialog.let_go(INSTALLED)
    dialog.until(lambda: page.evaluate("mb.known"), "the installed models")
    assert page.inner_text("#mbInstalledCount") == "12"
    assert page.evaluate(left) == before


def test_the_window_opens_with_the_keyboard_in_its_search_after_the_first_tab_too(
    dialog: Dialog,
) -> None:
    """The first tab has no search box, and the window took the keyboard to it before it had changed
    the tab: what was typed after the menu's "Search for … to download" went nowhere."""
    page = dialog.page
    dialog.open("Rec")
    page.keyboard.press("Escape")
    page.click("#modelSwitch")
    page.keyboard.type("gemma")
    page.click("[data-mm-find]")
    dialog.until(lambda: dialog.rows() == ["Gemma 3"], "the library")
    page.keyboard.type(" 3")
    assert page.input_value("#mbSearch") == "gemma 3"


def test_what_is_typed_in_the_window_looks_for_a_model(dialog: Dialog) -> None:
    """It went nowhere after a click on anything but the search box, and a space in it pressed the
    button that had the keyboard: the three dots, and then the first thing in their menu."""
    page = dialog.page
    dialog.open("Installed")
    page.click("#mbList [data-dots]")
    page.keyboard.press("Escape")
    page.keyboard.type("llama 3")
    assert page.input_value("#mbSearch") == "llama 3"
    assert not page.locator("#ctxMenu").is_visible()
    # A model that was opened covers no letters either: they are the next search.
    page.click("#mbTabLib")
    page.click("#mbList .mb-row")
    page.keyboard.type("gem")
    dialog.until(lambda: dialog.rows() == ["Gemma 3"], "the search for what was typed")


def test_a_switch_pressed_twice_is_switched_once(dialog: Dialog) -> None:
    """On and off again within a double click: it looked as if the switch didn't work."""
    page = dialog.page
    page.evaluate("openSettings('general')")
    switch = page.locator("#prefStarters")
    was = switch.is_checked()
    _press(page, _where(page.locator("label:has(#prefStarters)")), 2)
    assert switch.is_checked() is not was
    # What is folded away opens, and doesn't close again.
    page.evaluate("openSettings('tuning')")
    _press(page, _where(page.locator("#tnMore > summary")), 2)
    assert page.evaluate("document.querySelector('#tnMore').open")


def test_a_first_download_that_failed_says_why_and_can_be_tried_again(dialog: Dialog) -> None:
    _without_a_model(dialog)
    page = dialog.page
    row = pull("qwen3:30b", "error", error="The disk is full. Free about 15 GB, then try again.")
    dialog.says[PULL] = dialog.says[PULLS] = {"pulls": [row]}
    page.click("#firstModel [data-pull]")
    page.wait_for_selector("#firstModel .mb-dl-error")
    assert "The disk is full" in page.inner_text("#firstModel")
    assert "Start with a smaller one" in page.inner_text("#starterPromptList")
    assert page.is_visible("#firstModel [data-pull]:has-text('Try again')")
    # "Couldn't download Qwen3 30B. Show why" stood in red right above the reason, and led away from it.
    notice = page.locator("#appToast.show")
    assert notice.count() == 0
    assert (
        page.text_content("#responseStatus") == "Couldn’t download Qwen3 30B."
    )  # for a screen reader
    # Behind a window nobody sees that row.
    dialog.says[PULL] = dialog.says[PULLS] = {"pulls": [{**row, "state": "running", "error": ""}]}
    page.click("#firstModel [data-pull]:has-text('Try again')")
    page.wait_for_selector("#firstModel .mb-bar")
    page.evaluate("openSettings('general')")
    dialog.says[PULLS] = {"pulls": [row]}
    sync_api.expect(notice).to_contain_text("Couldn’t download Qwen3 30B.")
    page.evaluate("closeSettings()")
    dialog.says["/api/models/pull/dismiss"] = dialog.says[PULLS] = {"pulls": []}
    page.click("#firstModel [data-dismiss]")
    page.wait_for_selector("#firstModel .first-card [data-pull]")


AWAY = {"available": False, "ollama": "stopped", "big": False, "models": []}


def test_the_first_screen_goes_on_when_ollama_is_there(dialog: Dialog) -> None:
    """ "Ollama isn't running" with its button stayed after the button had started it."""
    running = dialog.says[LOADED]
    dialog.says[LOADED] = {**AWAY, "problem": ""}
    _without_a_model(dialog, "#firstModel [data-ollama-start]")
    page = dialog.page
    assert "Ollama isn’t running" in page.inner_text("#firstModel")

    dialog.says[LOADED] = running
    page.route("**/api/ollama/start", lambda route: route.fulfill(json={"ok": True}))
    page.click("#firstModel [data-ollama-start]")

    page.wait_for_selector("#firstModel [data-pull]")
    assert "Qwen3 30B" in page.inner_text("#firstModel")


def test_a_cloud_key_is_enough_where_there_is_no_ollama(dialog: Dialog) -> None:
    """Right after the key was accepted, the first screen asked for Ollama once more."""
    dialog.says[LOADED] = {**AWAY, "problem": "Ollama isn't installed on this computer."}
    _without_a_model(dialog, "#firstModel [data-ollama-get]")
    page = dialog.page
    rows = [{"spec": "openai:gpt-5.5", "name": "gpt-5.5", "remote": True}]
    group = {"id": "openai", "label": "OpenAI", "models": rows}
    dialog.says[CATALOG] = {**dialog.says[CATALOG], "local_available": False, "groups": [group]}
    page.evaluate("loadModelCatalog()")
    page.wait_for_selector("#starterPromptList:has-text('1 model is ready')")
    assert page.inner_text("#firstModel") == ""


def test_a_download_without_ollama_leads_to_ollama(dialog: Dialog) -> None:
    """Somebody without Ollama pressed Download, and read "Your model is on its way" over a row that
    told them to open an Ollama they didn't have. "Try now" beside it could do nothing."""
    missing = "Ollama isn't installed on this computer."
    row = pull(
        "qwen3:30b",
        status=f"{missing} The download starts by itself once it is.",
        waiting=True,
        ollama="stopped",
        problem=missing,
    )
    dialog.says[LOADED] = {**AWAY, "problem": missing}
    dialog.says[PULLS] = {"pulls": [row]}
    _without_a_model(dialog, "#firstModel .mb-dl")
    page = dialog.page
    assert page.inner_text(".j-empty-title") == "Ollama isn’t installed yet"
    assert "it is free" in page.inner_text(".j-empty-sub")
    buttons = page.locator("#firstModel button")
    assert buttons.all_inner_texts() == ["Get Ollama", "Cancel"]
    page.route("https://ollama.com/**", lambda route: route.abort())
    with page.expect_popup():
        page.click("#firstModel [data-ollama-get]")
    # Installed, and not started yet; then it is there, and the row goes on by itself.
    isnt = "Ollama isn't running. If it doesn't start by itself, open it."
    dialog.says[PULLS] = {"pulls": [{**row, "status": isnt, "problem": ""}]}
    dialog.until(lambda: buttons.all_inner_texts() == ["Start Ollama", "Cancel"], "its start")
    going = {"status": "Downloading…", "waiting": False, "ollama": "", "problem": ""}
    dialog.says[PULLS] = {"pulls": [{**row, **going, "total": 19 * GB, "completed": GB}]}
    dialog.until(lambda: buttons.all_inner_texts() == ["Cancel"], "the download")
    assert page.inner_text(".j-empty-title") == "Your model is on its way"


@pytest.mark.parametrize(
    ("problem", "title", "button"),
    [
        ("Ollama isn't installed on this computer.", "Ollama isn’t installed yet", "Get Ollama"),
        (
            "Ollama can't be reached at http://nas:11434. Check that it is running there, then try again.",
            "Ollama can’t be reached",
            "Change the address",
        ),
        (
            "Ollama isn't running. Start its service with: sudo systemctl start ollama",
            "Ollama isn’t running",
            "",
        ),
    ],
)
def test_start_ollama_is_offered_only_where_it_can_be_started(
    dialog: Dialog, problem: str, title: str, button: str
) -> None:
    """Without Ollama on the computer the first screen had one button, "Start Ollama", and it
    answered that Ollama isn't installed."""
    dialog.says[LOADED] = {**AWAY, "problem": problem}
    _without_a_model(dialog, "#firstModel .first-card strong")
    page = dialog.page
    dialog.until(lambda: title in page.inner_text("#firstModel"), title)
    assert page.locator("#firstModel button").all_inner_texts() == ([button] if button else [])
    assert problem.split(" ")[-1] in page.inner_text("#firstModel") or "installed" in problem

    dialog.says[INSTALLED] = {"available": False, "reason": "", "models": []}
    dialog.open("Installed")
    page.wait_for_selector(f"#mbList .mb-empty:has-text('{title}')")
    assert page.locator("#mbList button").all_inner_texts() == ([button] if button else [])
    page.keyboard.press("Escape")

    page.click("#modelSwitch")
    strip = page.locator("#modelMenu [data-ollama-off]")
    dialog.until(lambda: strip.locator("button:visible").count() == bool(button), "its button")
    if button == "Change the address":
        strip.locator("button:visible").click()
        page.wait_for_selector("#setOllamaHost:focus")
    elif button:
        # For the context, not for the page: the link opens a page of its own, which went to
        # ollama.com for real.
        page.context.route(
            "https://ollama.com/**", lambda route: route.fulfill(body=f"at {route.request.url}")
        )
        with page.expect_popup() as opened:
            strip.locator("button:visible").click()
        assert "at https://ollama.com/download" in opened.value.inner_text("body")


def test_a_model_under_two_names_takes_its_room_once(dialog: Dialog) -> None:
    """ "gemma4" and "gemma4:12b" are one file. The list counted it twice, and the question before
    deleting one of them promised its 7 GB, which stay for the other."""
    both = [
        model("gemma4:latest", 7 * GB, also=["gemma4:12b"]),
        model("gemma4:12b", 7 * GB, also=["gemma4:latest"]),
    ]
    dialog.says[INSTALLED]["models"] = [*both, model("llama3.2:3b", 2 * GB)]
    dialog.open("Installed")
    page = dialog.page
    expect = sync_api.expect
    expect(page.locator(".mb-installed-summary span").first).to_contain_text("3 models · 9 GB")
    page.evaluate("mbDelete('gemma4:12b')")
    asks = page.locator("#confirmModal")
    expect(asks).to_contain_text(
        "This frees no space: Gemma 4 is the same file under another name."
    )
    expect(asks).not_to_contain_text("download it again")
    page.click("#confirmCancel")
    page.evaluate("mbDelete('llama3.2:3b')")
    expect(asks).to_contain_text("This frees 2 GB. You can download it again later.")
    page.click("#confirmCancel")
    # One that was made here with "ollama create" is nowhere to be had again.
    dialog.says[INSTALLED]["models"] = [{**model("my-pirate", 2 * GB), "again": False}]
    page.evaluate("mbRefreshInstalled()")
    page.wait_for_selector("#mbList [data-row='my-pirate']")
    page.evaluate("mbDelete('my-pirate')")
    expect(asks).to_contain_text(
        "This frees 2 GB. If it was made on this computer, it can’t be downloaded again."
    )


def test_a_model_of_ollamas_is_handed_to_magnitude_from_its_row(dialog: Dialog) -> None:
    """One file, and either program can run it. Nothing is downloaded for that."""
    path, old, new = "/api/models/engine", "hf.co/acme/Big-GGUF:Q4_K_M", "magnitude:local:big:ab12"
    dialog.says[INSTALLED]["models"] = [
        model(old, fit="slow", takes="better", shared=[]),
        model("qwen3:8b", fit="good", takes="", shared=[]),
    ]
    dialog.open("Installed")
    link = dialog.page.locator("#mbList").get_by_role("button", name="Run with Magnitude")
    assert link.count() == 1
    # Where there is no need for it, it isn't offered, in the menu neither.
    dialog.page.click('#mbList [data-dots="qwen3:8b"]')
    sync_api.expect(dialog.page.locator("#ctxMenu [data-do=delete]")).to_be_visible()
    assert dialog.page.locator("#ctxMenu [data-do=engine]").count() == 0
    dialog.page.keyboard.press("Escape")
    dialog.hold(path)
    link.click()
    row = dialog.page.locator(f'#mbList [data-row="{old}"]')
    sync_api.expect(row).to_contain_text("Switching…")
    dialog.wait_held(path)
    assert (path, {"model": old, "engine": "magnitude"}) in dialog.asked
    moved = {**dialog.says[INSTALLED], "model": new}
    moved["models"] = [
        model(new, source="found", title="Big", fit="good", takes="yes", shared=[old], also=[old]),
        model("qwen3:8b", fit="good", takes="", shared=[]),
    ]
    dialog.says[INSTALLED] = moved
    dialog.let_go(path, moved)
    sync_api.expect(dialog.page.locator("#mbToast.show")).to_contain_text("Magnitude runs")
    dialog.page.click(f'#mbList [data-dots="{new}"]')
    back = dialog.page.locator("#ctxMenu [data-do=engine]")
    sync_api.expect(back).to_have_text("Run with Ollama")
