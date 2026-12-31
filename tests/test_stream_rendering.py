"""The web transcript must only ever grow while a reply streams.

`md()` in the gateway's client is a whole-document parser, and the live turn
re-runs it on the half-arrived reply many times a second. Truncated input used
to render as a different block structure than the finished text — an open ```
fence as wrapped prose, a lone "-" as a paragraph, a table header as a
paragraph — so the answer's height fell as often as it rose while the viewport
was pinned to the bottom. That is what made the page bob.

The invariant is one-directional: at no point during a stream may the rendered
height drop. Checked against the real renderer through node, because a Python
reimplementation of it would only test itself.

Below that, what the renderer makes of the markdown local models really write, and
that nothing in a reply can become markup of the page.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from html.parser import HTMLParser
from pathlib import Path

APP_JS = Path(__file__).resolve().parent.parent / "cagentic" / "gateway_assets" / "app.js"

# Every block construct the renderer treats specially, since those are exactly
# the ones whose shape changes as the characters arrive.
SAMPLES = {
    "prose": "An ordinary paragraph that runs on for a bit and then stops.",
    "headings": "# One\n\nsome text\n\n### Three\n\nmore text",
    "bullets": "Points:\n\n- first\n- second\n- third\n\nDone.",
    "numbered": "Steps:\n\n1. first\n2. second\n3. third\n",
    "nested": "Steps:\n\n1. first\n   - sub one\n   - sub two\n2. second\n\nOk.",
    "quote": "As noted:\n\n> a quote\n> more quote\n\nEnd.",
    "fence": "Code:\n\n```python\ndef go(x):\n    return x + 1\n\ngo(41)\n```\n\nThat is it.",
    "table": "| name | value |\n|---|---|\n| a | 1 |\n| b | 2 |\n",
    "mixed": (
        "Here it is.\n\n## Summary\n\n- alpha\n- beta\n\n```js\nconst a = 1;\n```\n\n"
        "| k | v |\n|---|---|\n| x | 9 |\n\nFinished."
    ),
    "rule": "before\n\n---\n\nafter",
}

# Pulls the pure renderer out of app.js.
LOAD = r"""
const fs=require('fs');
const [APP,INPUT]=process.argv.slice(-2);
const src=fs.readFileSync(APP,'utf8');
function grab(name){
  const start=src.indexOf('function '+name+'(');
  if(start<0) throw new Error('app.js no longer defines '+name);
  let depth=0;
  for(let j=src.indexOf('{',start);j<src.length;j++){
    if(src[j]==='{')depth++;
    else if(src[j]==='}'&&!--depth) return src.slice(start,j+1);
  }
  throw new Error('unbalanced '+name);
}
const NAMES=['asText','esc','escText','safeUrl','safeImgUrl','gatedImgHTML','completeStreamingMarkdown'];
const from=src.indexOf('// ---- MARKDOWN ---'), to=src.indexOf('// strip plain text of markdown');
if(from<0||to<from) throw new Error('app.js no longer has its markdown section');
const api={};
new Function('exports','highlight',
  NAMES.map(grab).join('\n')+src.slice(from,to)+'\nexports.md=md;exports.complete=completeStreamingMarkdown;'
)(api,x=>x);
"""

# Replays each sample one character at a time, scoring a crude but
# monotone-sensitive height for every frame.
HARNESS = (
    LOAD
    + r"""

function height(html){
  let h=0;
  html.replace(/<(p|h[1-6]|li|tr|hr|blockquote|div class="codeblock")[^>]*>([\s\S]*?)(?=<\/)/g,
    (m,tag,inner)=>{
      const text=inner.replace(/<[^>]+>/g,'');
      h+=Math.max(1,Math.ceil(text.length/60))+(tag[0]==='h'?1.4:tag==='p'?0.8:0.2);
      return m;
    });
  return h;
}

const out={};
for(const [name,text] of Object.entries(JSON.parse(INPUT))){
  let prev=0, shrinks=0, worst=0;
  for(let n=1;n<=text.length;n++){
    const h=height(api.md(api.complete(text.slice(0,n),false),true));
    if(prev-h>0.05){ shrinks++; worst=Math.max(worst,prev-h); }
    prev=h;
  }
  out[name]={shrinks,worst,
             // The settled render has to match a reloaded chat exactly.
             faithful: api.md(api.complete(text,true))===api.md(text)};
}
console.log(JSON.stringify(out));
"""
)

# The finished text of each, and every frame it went through as plain text.
FRAMES = (
    LOAD
    + r"""
const text=h=>h.replace(/<div class="cb-head">.*?<\/div>/g,'').replace(/<[^>]+>/g,'');
console.log(JSON.stringify(JSON.parse(INPUT).map(t=>({
  html:api.md(t),
  frames:[...t].map((_,n)=>text(api.md(api.complete(t.slice(0,n+1),false),true))),
  firsts:new Set([...t].map((_,n)=>api.md(api.complete(t.slice(0,n+1),false),true).split('</p>')[0])).size,
}))));
"""
)


def render(*texts: str) -> list[dict]:
    proc = subprocess.run(
        ["node", "-e", FRAMES, "--", str(APP_JS), json.dumps(texts)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert proc.returncode == 0, proc.stderr
    return json.loads(proc.stdout)


class Tags(HTMLParser):
    """The tags and attributes a browser would see, and the text between them."""

    def __init__(self, html: str) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.attrs: list[tuple[str, str]] = []
        self.text = ""
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs += [(k, v or "") for k, v in attrs]

    def handle_data(self, data):
        self.text += data


@unittest.skipIf(shutil.which("node") is None, "needs node to run the real renderer")
class TestStreamingHeightIsMonotone(unittest.TestCase):
    def setUp(self) -> None:
        proc = subprocess.run(
            ["node", "-e", HARNESS, "--", str(APP_JS), json.dumps(SAMPLES)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.report = json.loads(proc.stdout)

    def test_no_sample_ever_shrinks_mid_stream(self) -> None:
        shrinking = {k: v for k, v in self.report.items() if v["shrinks"]}
        self.assertEqual(shrinking, {}, f"the transcript loses height mid-stream: {shrinking}")

    def test_the_settled_render_matches_a_reloaded_chat(self) -> None:
        unfaithful = sorted(k for k, v in self.report.items() if not v["faithful"])
        self.assertEqual(unfaithful, [])

    def test_every_sample_was_actually_exercised(self) -> None:
        # A harness that silently rendered nothing would pass the two above.
        self.assertEqual(sorted(self.report), sorted(SAMPLES))


# markdown -> what must be in the page's HTML for it
WRITTEN = {
    "1. one\n\n2. two\n\n3. three": "<ol><li>one</li><li>two</li><li>three</li></ol>",
    "1. a\n\n```sh\nls\n```\n\n2. b": '<ol start="2"><li>b</li></ol>',
    "1. a\n1. b": "<ol><li>a</li><li>b</li></ol>",
    "1. a\n   - b\n     - c\n2. d": (
        "<ol><li>a<ul><li>b<ul><li>c</li></ul></li></ul></li><li>d</li></ol>"
    ),
    "- a\n\n  more\n- b": "<ul><li><p>a</p><p>more</p></li><li>b</li></ul>",
    "- a\nAfter it.": "<ul><li>a</li></ul><p>After it.</p>",
    "- run:\n  ```py\n  if x:\n      go()\n  ```\n- b": 'data-raw="if x:\n    go()"',
    "It was in\n1984. Then": "<p>It was in<br>1984. Then</p>",
    "- [x] done": '<li class="task"><input type="checkbox" disabled checked> done</li>',
    "| a | b |\n|--|--:|\n| `x|y` | 1 \\| 2 |": (
        '<td><code>x|y</code></td><td style="text-align:right">1 | 2</td>'
    ),
    "| a | b |\n|--|--|\n| 1 | 2 | 3 |\n| 1 |": (
        "<tr><td>1</td><td>2 | 3</td></tr><tr><td>1</td><td></td></tr>"
    ),
    "Bu **ayar**ı, **重要**です, (**x**).": (
        "Bu <strong>ayar</strong>ı, <strong>重要</strong>です, (<strong>x</strong>)."
    ),
    "my_file_name.py, __init__.py, 5 * 3 * 2, f(x)*g(x)*h": (
        "<p>my_file_name.py, __init__.py, 5 * 3 * 2, f(x)*g(x)*h</p>"
    ),
    "`a*b*c` and ``x`y``": "<code>a*b*c</code> and <code>x`y</code>",
    "C:\\Users\\me\\.config\\_x and \\*so\\*": "<p>C:\\Users\\me\\.config\\_x and *so*</p>",
    "[Lira](https://a.b/Lira_(currency)).": '<a href="https://a.b/Lira_(currency)"',
    "(see https://a.b/c_d_e).": ">https://a.b/c_d_e</a>).</p>",
    "[https://a.b](https://a.b)": '<p><a href="https://a.b" target="_blank" rel="noopener noreferrer">https://a.b</a></p>',
    "~~~js\nlet a\n~~~\nb": 'data-raw="let a"',
    "```C++\nint a;\n```": '<span class="cb-lang">c++</span>',
    "```markdown\n# T\n```sh\nls\n```\nend\n```\nb": 'data-raw="# T\n```sh\nls\n```\nend"',
    "Here:```py\nx=1```\nb": '<p>Here:</p><div class="codeblock" data-raw="x=1">',
    "```py\nx=1\n": 'data-raw="x=1"',
    "\\[ \\frac{a+b}{2} \\times x^{2} \\]": '<div class="tex">(a+b)/2 × x<sup>2</sup></div>',
    r"\(\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i\)": (
        "x̄ = 1/n ∑<sub>i=1</sub><sup>n</sup> x<sub>i</sub>"
    ),
    r"\(P(A \mid B) = \frac{P(A \cap B)}{P(B)}\)": "P(A | B) = P(A ∩ B)/P(B)<",
    r"\(\binom{n}{k} = \frac{n!}{k!(n-k)!}\)": ">C(n, k) = n!/(k!(n-k)!)<",
    r"\(\mathbf{x}\cdot\mathbf{y} = 2\times\frac{a^2}{b}\)": ">x·y = 2×a<sup>2</sup>/b<",
    r"\(\|v\| \\ 5\%\ \&\ |x|\)": ">‖v‖ <br> 5% &amp; |x|<",
    r"\(a \equiv b \pmod{7}, 1, \dots, \sqrt{x^2} \lt 90\degree\)": (
        ">a ≡ b (mod 7), 1, …, √(x<sup>2</sup>) &lt; 90°<"
    ),
    "It is $5 or $10, and $x_1$.": 'It is $5 or $10, and <span class="tex">x<sub>1</sub></span>.',
    # Where Markdown writes down what a number stands for, a person reads a source.
    'So [1].\n\n[1]: https://a.b/lion "How a lion [roars]"\n[2]: https://www.a.b/x/': (
        '[1]</a> <a href="https://a.b/lion" title="https://a.b/lion" target="_blank" '
        'rel="noopener noreferrer">How a lion roars</a><br>'
    ),
    "It rained [^1].\n\n[^1]: Measured in *May*.": (
        "<p>It rained [1].</p><p>[1] Measured in <em>May</em>.</p>"
    ),
    "Use [^a] or [x]: y": "<p>Use [^a] or [x]: y</p>",
    "[1]: https://www.a.b/x/": ">a.b/x</a></p>",
    "> [!NOTE]\n> Save it first.": (
        "<blockquote><p><strong>Note</strong></p><p>Save it first.</p></blockquote>"
    ),
    "> [!warning] No way back\n> - a": "<p><strong>No way back</strong></p><ul><li>a</li></ul>",
}

# An answer with its sources below it -> the numbers in it that lead there, and to which one.
_BOTH = "\n\nSources:\n[1] https://a.b/lion\n[2] Lira, https://a.b/Lira_(currency)."
SOURCED = {
    "It rains [1], says one [2]." + _BOTH: "1 2",
    "It rains [1][2]." + _BOTH: "1 2",
    "It rains [1, 2]." + _BOTH: "1 2",
    "It rains.【1†L3-L9】 And【2】." + _BOTH: "1 2",
    "It rains [1][1].\n\n[1]: https://a.b/lion 'The lion'": "1",
    "It rains [^1].\n\n[^1]: The lion, https://a.b/lion": "1",
    "It rains, says [the **lion**][1].\n\n[1]: <https://a.b/lion>": "the <strong>lion</strong>",
    "It rains [1].\n\n1. [The lion](https://a.b/lion)\n2. [Lira](https://a.b/x)": "1",
    "It rains [2].\n\n**Quellen**\n\n1. Lira: https://a.b/x\n2. The lion (https://a.b/lion)": "2",
    "| a |\n|--|\n| rain [1] |" + _BOTH: "1",
    # Nothing to lead to, or no source at all.
    "It rains [1].": "",
    "Take a[1], `b[1]` and [3]." + _BOTH: "1",
    "See step [1].\n\n1. Open [the page](https://a.b/lion) and sign in.\n2. Done.": "the page",
    "```\n[1]: https://a.b/lion\n```\n\nIt rains [1].": "",
    # Brackets that belong to a link are not one more.
    "It rains [[1]](https://a.b/x).\n\n[1]: https://a.b/lion": "",
}

HOSTILE = [
    "<script>alert(1)</script> <img src=x onerror=alert(1)>",
    '| <script> |\n|--|\n| "><img src=x onerror=alert(1)> |',
    "- <script>\n\n# <script>\n\n> <script>",
    '```"><script>\nx</code><script>\n```',
    "`<script>` $<script>^2$ \\(<script>\\) \\[<script>\\]",
    "[x](javascript:alert(1)) ![x](javascript:alert(1)) <javascript:alert(1)>",
    '[x](https://a.b/"onmouseover="alert(1))',
    # Markup must not land inside another link's address and close it.
    "[x](https://a.b/$y^2$) ![$y^2$](https://a.b/`c`)",
    "[x](https://a.b/[y](https://c.d/onmouseover=alert(1)//))",
    "[x](https://a.b/<https://c.d/onmouseover=alert(1)//>)",
    "\x010\x01 `a` \x021\x02",
    # Nor inside the address that a number stands for.
    '[x][1] [1]\n\n[1]: https://a.b/"onmouseover="alert(1)',
    "[<script>][1] 【1†<script>】 [1]\n\n[1]: javascript:alert(1)",
    "[<script>][1] 【1†<script>】 [1]\n\n[1]: https://a.b/<script>",
]


@unittest.skipIf(shutil.which("node") is None, "needs node to run the real renderer")
class TestWhatModelsWrite(unittest.TestCase):
    def test_it_is_drawn_as_it_was_meant(self) -> None:
        for (text, expected), got in zip(WRITTEN.items(), render(*WRITTEN)):
            with self.subTest(text):
                self.assertIn(expected, got["html"])

    def test_a_number_leads_to_the_source_it_stands_for(self) -> None:
        """ "A storm is coming [1]", with the addresses below: the numbers led nowhere."""
        link = re.compile(r'<a href="([^"]*)" title="([^"]*)"[^>]*>(.*?)</a>')
        for (text, expected), got in zip(SOURCED.items(), render(*SOURCED)):
            with self.subTest(text):
                answer = re.split(r"Sources:|<p>(?=(?:<a [^>]*>)?\[1\])", got["html"])[0]
                found = [
                    (to, said.strip("[]"))
                    for to, title, said in link.findall(answer)
                    if to == title and to != "https://a.b/x" and said != "The lion"
                ]
                self.assertEqual(" ".join(said for _, said in found), expected)
                for to, said in found:
                    lira = said == "2" and "Lira," in text
                    self.assertEqual(
                        to, "https://a.b/Lira_(currency)" if lira else "https://a.b/lion"
                    )

    def test_a_number_is_not_drawn_anew_for_every_letter_of_its_address(self) -> None:
        """What is drawn anew loses the reader's selection, and with it all that comes after."""
        said = "It rains [1]."
        got = render(said + "\n\nSources:\n\n[1] https://a.b/lion")[0]
        self.assertIn(">[1]</a>.</p>", got["html"])
        self.assertLessEqual(got["firsts"], len(said))

    def test_nothing_in_a_reply_becomes_markup_of_the_page(self) -> None:
        for text, got in zip(HOSTILE, render(*HOSTILE)):
            page = Tags(got["html"])
            with self.subTest(text):
                self.assertNotIn("script", page.tags)
                for name, value in page.attrs:
                    self.assertFalse(name.startswith("on"), name)
                    self.assertRegex(name, r"^[a-z][a-z-]*$")
                    if name in ("href", "src", "data-src"):
                        self.assertRegex(value, r"^(#|https://|$)")

    def test_no_marker_shows_while_it_is_being_written(self) -> None:
        """ "**impor" was plain text with two stars until the closing pair came, then turned bold:
        every phrase in a reply jumped once."""
        texts = [
            "This is **very important** and *slightly so*, `code_here()`.",
            "See [the docs](https://a.b/c_d) and ![pic](https://a.b/c.png).",
            "Here:\n\n```python\nx = 1\n```\n\nEnd.",
            "- **One**: a\n- **Two**: b\n  - `x`: c",
            "Then \\(x^2\\) and\n\n\\[ a = \\frac{1}{2} \\]\n\ndone",
            "| a | b |\n|---|---|\n| **x** | `y` |\n\nend",
        ]
        for text, got in zip(texts, render(*texts)):
            for frame in got["frames"]:
                with self.subTest(text, frame=frame):
                    self.assertNotRegex(frame, r"[*`|\[\]\\]|---|http")

    def test_what_has_arrived_is_never_taken_back(self) -> None:
        """Each frame is the beginning of the finished text: nothing is added to close a marker
        that is only code."""
        texts = [
            "Run `echo $$` for the pid, `\\[` too, and a * b.",
            "```py\nre.match(r'\\[x', s)  # $$\n```\nThat is all.",
            "Set **a_b** to `x`, see [it](https://a.b/c), then *go*.",
        ]
        for text, got in zip(texts, render(*texts)):
            for frame in got["frames"]:
                with self.subTest(text, frame=frame):
                    self.assertTrue(got["frames"][-1].startswith(frame.strip()))
