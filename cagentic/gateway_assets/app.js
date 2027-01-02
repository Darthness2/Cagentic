
// Cagentic
// On a Mac the page gets the web engine of the system, and the app opens from macOS 11 on. So what
// Safari has had only since 2022 is added here, and no expression in this file may look behind
// itself: before macOS 13.3 not one line of the script would run (test_web_design.py).
for(const kind of [Array,String]) if(!kind.prototype.at) kind.prototype.at=function(i){ return this[i<0?this.length+i:i]; };
if(!Object.hasOwn) Object.hasOwn=(thing,key)=>Object.prototype.hasOwnProperty.call(thing,key);
const $ = s => document.querySelector(s);
const log = $('#log'), input = $('#input'), sendBtn = $('#send');
// Used with a finger: no mouse that can rest on something, and a keyboard that covers half the page.
const TOUCHED = matchMedia('(hover: none) and (pointer: coarse)').matches;
// There the keyboard comes when somebody taps the box, and not because a reply ended or a menu closed.
if(TOUCHED) input.focus = opts => { if(opts&&opts.keyboard) HTMLElement.prototype.focus.call(input,opts); };
// The same for the search boxes of the pages about models: each of those took its box as it opened, and
// the keyboard covered the models. The page itself has the focus then, which also ends a keyboard that
// was up for a message. Whoever is in there already stays where they are, the one who is writing too.
if(TOUCHED) for(const [field,page] of [[$('#mmSearch'),$('#modelMenu')],[$('#mbSearch'),$('#modelsModal')]]){
  page.tabIndex=-1;
  field.focus = opts => {
    if(opts&&opts.keyboard) HTMLElement.prototype.focus.call(field,opts);
    else if(!page.contains(document.activeElement)) page.focus({preventScroll:true,focusVisible:false});
  };
}
// A phone goes on "hovering" over what was tapped last, so a copy button stayed lit for the rest of the
// chat. No rule for a mouse means anything there.
if(TOUCHED) (function unhover(rules){
  for(const rule of rules){
    if(rule.selectorText&&rule.selectorText.includes(':hover')) rule.selectorText=rule.selectorText.replace(/:hover/g,':not(*)');
    else if(rule.cssRules&&!rule.selectorText) unhover(rule.cssRules);
  }
})([...document.styleSheets].flatMap(sheet=>[...sheet.cssRules]));
const _nativeFetch = window.fetch.bind(window);
// A phone that came in over Tailscale, and not the window or a browser on the computer itself.
const IS_REMOTE = !['localhost','127.0.0.1','[::1]'].includes(location.hostname);
const _gatewayToken = document.querySelector('meta[name="cagentic-token"]')?.content || '';
window.fetch = (resource, options={}) => {
  const target = typeof resource === 'string' ? resource : (resource&&resource.url)||'';
  if(target.startsWith('/api/')){
    const headers = new Headers(options.headers || (resource&&resource.headers) || {});
    headers.set('X-Cagentic-Token', _gatewayToken);
    options={...options,headers};
    return _nativeFetch(resource,options).then(r=>{ if(r.status===403) refused(); return r; });
  }
  return _nativeFetch(resource,options);
};
// A phone can lose the cookie that opens this page. What is kept here gets it back without a code (pair.js).
if(IS_REMOTE) try{ localStorage.setItem('cagentic_device',_gatewayToken); }catch(e){}
// The page's token is made anew each time the app starts. A page left open over a restart was
// refused everything it asked, as "failed (403)", with no word on what to do.
let _saidRestarted=null, _saidGone=null;
// Some things may only be done on the computer itself, and a phone that tries one is refused as well. So
// one refusal doesn't mean there that the phone was removed: what every key may ask is asked first.
async function refused(){
  if(IS_REMOTE){
    const again=await _nativeFetch('/api/devices',{headers:{'X-Cagentic-Token':_gatewayToken}}).catch(()=>null);
    if(!again||again.status!==403) return;
  }
  sayRestarted();
}
function sayRestarted(){
  if(_saidRestarted?.isConnected) return;   // a chat that is cleared or left takes the note along
  _saidGone?.remove();   // it answers again
  setConnectionState('restarted');
  // A phone keeps its key over a restart, so there it is another reason: it was removed in Settings.
  _saidRestarted=addNote(IS_REMOTE?'This device isn\u2019t paired with your computer any more. Reload to pair it again.':'Cagentic was restarted. Reload this page to go on. What you typed is kept.',{bad:true,actions:[{label:'Reload',run:()=>location.reload()}]});
}
let state = {
  chats: [], currentId: null, settings: {}, busy: false, bootReady: false, creatingChat: false,
  voiceOut: false, voiceName: '',
  projects: [], activeProjectId: null,
  userName: '',
  _openProjects: new Set(), _openUnaffiliated: true, _openProjectsRoot: true, startedIn: '',
};

// ---- KEYS ---------------------------------------------------------------------
// One way to write a shortcut, wherever it stands: "Ctrl Shift O", and "⌘ ⇧ O" on a Mac. The
// sidebar said "Ctrl Shift O", its tooltip "Ctrl+Shift+O", and a menu on a Mac had a third order.
// The device this page is on, for its keys. What the computer is that answers says `theComputer`.
const IS_MAC=/Mac|iPhone|iPad/.test(navigator.platform||navigator.userAgent||'');
const KEY_NAMES=IS_MAC?{Mod:'\u2318',Shift:'\u21e7',Alt:'\u2325',Ctrl:'\u2303'}:{Mod:'Ctrl'};
function keyList(combo){ return combo.split(' ').map(k=>KEY_NAMES[k]||k); }
function keyText(combo){ return keyList(combo).join(' '); }
function keyCaps(combo){ return '<span class="st-combo">'+keyList(combo).map(k=>'<kbd>'+esc(k)+'</kbd>').join('')+'</span>'; }
function sendKey(){ return keyText(prefs.sendKey==='mod'?'Mod Enter':'Enter'); }
// What a button does and the keys for it: "Hide the sidebar (Ctrl B)".
function keyTitle(el,what){ el.title=what+' ('+keyText(el.dataset.keys)+')'; }
document.querySelectorAll('[data-keys]').forEach(el=>{ if(el.title) keyTitle(el,el.title); else el.textContent=keyText(el.dataset.keys); });

// Chinese, Japanese and Korean are written with a key or two per letter, and Enter, Esc and the arrows
// pick from what is offered: none of that is for the page. In the search Enter opened a result in the
// middle of a word. Safari, and so the Mac app, tells such an Enter only by its code, 229, and there
// it sent the message.
window.addEventListener('keydown',e=>{ if(e.isComposing||e.keyCode===229) e.stopImmediatePropagation(); },true);
// Cmd on a Mac and Ctrl elsewhere, never the other one: on a Mac Ctrl+K, Ctrl+F and Ctrl+B edit the
// line you are writing, and they opened the search or hid the sidebar in the middle of it.
function withMod(e){ return IS_MAC?e.metaKey&&!e.ctrlKey:e.ctrlKey&&!e.metaKey; }
// The letter of a shortcut. With a Russian, Greek or Arabic keyboard Ctrl+K arrives as "\u043b",
// and not one of them did anything.
function shortcutKey(e){
  const letter=e.key||'';   // a browser that fills in a form sends keys without one
  const place=!e.altKey&&/[^\0-\u024f]/.test(letter)&&/^(?:Key([A-Z])|(Comma))$/.exec(e.code||'');
  return (place?place[1]||',':letter).toLowerCase();
}

// ---- PREFERENCES (this device) ------------------------------------------------
// How the app looks and feels on this screen: text size, width, density, the
// send key. Kept in localStorage rather than the gateway's config because a
// paired phone and the desktop window share one gateway and should not have to
// share a text size. Applied as data attributes on <html>, which app.css reads.
const PREF_DEFAULTS={textSize:'default',width:'default',density:'comfortable',codeWrap:false,
  showStats:true,reduceMotion:false,sendKey:'enter',starters:true,voiceRate:'1',chatVoice:'Ada'};
// The browser keeps localStorage per port. After the port was changed in Settings, or on a day another
// program had it, the app came up with the default theme, text size, send key and voice. A cookie is
// the same on every port, so these are kept in one as well. It holds the last choice made on any port,
// so it goes first.
const LOOK_KEYS=['cagentic_prefs','cagentic_theme','cagentic_sidebar_collapsed','cagentic_voice','cagentic_voiceout'];
try{
  const kept=/(?:^|; )cagentic_look=([^;]*)/.exec(document.cookie), look=kept?JSON.parse(decodeURIComponent(kept[1])):{};
  for(const key of LOOK_KEYS) if(typeof look[key]==='string') localStorage.setItem(key,look[key]);
}catch(e){}
function keepLook(key,value){
  try{
    localStorage.setItem(key,value);
    const look={}; for(const k of LOOK_KEYS){ const v=localStorage.getItem(k); if(v!==null) look[k]=v; }
    document.cookie='cagentic_look='+encodeURIComponent(JSON.stringify(look))+'; path=/; max-age=34560000; SameSite=Strict';
  }catch(e){}
}
let prefs={...PREF_DEFAULTS};
function readPrefs(){
  try{
    const saved=JSON.parse(localStorage.getItem('cagentic_prefs')||'{}');
    for(const k of Object.keys(PREF_DEFAULTS)) if(typeof saved[k]===typeof PREF_DEFAULTS[k]) prefs[k]=saved[k];
  }catch(e){}
}
readPrefs();
// A second tab kept the looks it had come up with, and its next change put them back for both.
window.addEventListener('storage',e=>{
  if(e.key==='cagentic_prefs'){ readPrefs(); applyPrefs(); syncHint(); }
  else if(e.key==='cagentic_theme'&&THEMES.includes(e.newValue)) applyTheme(e.newValue);
});
function applyPrefs(){
  const d=document.documentElement.dataset;
  d.text=prefs.textSize; d.width=prefs.width; d.density=prefs.density;
  d.codewrap=prefs.codeWrap?'on':'off'; d.stats=prefs.showStats?'on':'off';
  d.motion=prefs.reduceMotion?'reduce':'auto'; d.starters=prefs.starters?'on':'off';
}
function setPref(key,value){
  if(!(key in PREF_DEFAULTS)) return;
  prefs[key]=value;
  keepLook('cagentic_prefs',JSON.stringify(prefs));
  applyPrefs(); syncHint(); fitCards(true);
}
applyPrefs();

// ---- CLOCK / ORB (retired) --------------------------------------------------
// A wall clock and a 220-particle canvas orb were the two loudest pieces of
// HUD decoration: neither told the user anything about their conversation, and
// together they took roughly 40% of the viewport before a single message. The
// orb's animation loop also ran continuously, which is a real cost on a
// laptop. The greeting that replaced them lives in renderEmptyState().
function setOrbLabel(){ /* no-op: the orb label is gone */ }


// ---- HELPERS ----------------------------------------------------------------
// Takes anything: a model that wrote {"columns":["Shop",2026]} ended the reply with "Cagentic isn't
// responding", and the chat could never be opened again.
function esc(s){ return (s||s===0?asText(s):'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }
/* Mirrors fmt.fmt_tokens / fmt.fmt_cost so the two front ends read the same. */
function fmtTokens(n){
  n=Number(n)||0;
  if(Math.abs(n)<1000) return String(n);
  if(Math.abs(n)<1e6) return (n/1000).toFixed(1).replace(/\.0$/,'')+'k';
  return (n/1e6).toFixed(1).replace(/\.0$/,'')+'M';
}
function fmtCost(v){
  v=Number(v)||0;
  if(v===0) return '$0.00';
  /* Cached traffic makes sub-cent turns the common case; '$0.00' would hide them. */
  if(v<0.01) return '$'+v.toFixed(4);
  return '$'+v.toFixed(2);
}
// Allow only http(s) (and data:image for <img>) URLs into href/src attributes;
// anything else (javascript:, data:text/html, etc.) is dropped to '#'.
function safeUrl(u){ u=(u||'').trim(); return /^https?:\/\//i.test(u)?u:'#'; }
// What is said for a value, whatever a model put there: a year, a list, a whole record.
function asText(v){ return v&&typeof v==='object'?Object.values(v).filter(x=>x!==null&&typeof x!=='object').join(' \u00b7 '):String(v??''); }
// "$1,200", "42%", "241,30 €" and "3.5M" are numbers to the model that wrote them: a chart of them was
// drawn full of "NaN", and a price with a decimal comma came out a hundred times too high. Without
// `other`, what is no number is an error. Nothing at all is not 0, and a date is no number.
const _FACTOR=[[/^(?:[kK]\b|\s?(?:[Tt]sd|[Tt]housand|bin)\b)/,1e3],[/^(?:M\b|\s?(?:[Mm]io|[Mm]ln|[Mm]n|[Mm]illion(?:s|en)?|[Mm]ilyon)\b)/,1e6],[/^(?:B\b|\s?(?:[Mm]rd|[Bb]n|[Bb]illions?|[Mm]illiarden?|[Mm]ilyar)\b)/,1e9],[/^(?:T\b|\s?[Tt]rillions?\b)/,1e12]];
function asNumber(v,other){
  let n=typeof v==='number'?v:NaN;
  if(typeof v==='string'&&(v=v.trim())){
    n=Number(v);
    const m=isFinite(n)?null:/^([+\u2212\u2013-]?)\s*(?:[A-Z]{0,3}[$\u20ac\u00a3\u00a5\u20ba\u20b9\u20bd\u20a9\u20bf~\u2248<>\u2264\u2265]|(?:[A-Z]{3}|TL|kr|Rs\.?)(?=\s?\d))?\s*([+\u2212\u2013-]?)(\d{1,3}(?:[ \u00a0\u202f'\u2019]\d{3})+(?:[.,]\d+)?(?!\d)|\d[\d.,]*|[.,]\d+)(.*)$/.exec(v);
    if(m){
      let digits=m[3].replace(/[ \u00a0\u202f'\u2019]|[.,]$/g,''); const rest=m[4];
      const comma=digits.lastIndexOf(','), dot=digits.lastIndexOf('.');
      if(comma>=0&&dot>=0) digits=comma>dot?digits.replace(/\./g,'').replace(',','.'):digits.replace(/,/g,'');
      else if(comma>=0) digits=/^[1-9]\d{0,2}(?:,\d{2,3})*,\d{3}$/.test(digits)?digits.replace(/,/g,''):digits.replace(',','.');
      // "1.200 €": with the sign behind it, the dot is the one of a thousand.
      else if(/^[1-9]\d{0,2}(?:\.\d{3}){2,}$/.test(digits)||(/^[1-9]\d{0,2}\.\d{3}$/.test(digits)&&/^\s?(?:\u20ac|\u20ba|TL|EUR|TRY|kr)/.test(rest))) digits=digits.replace(/\./g,'');
      const minutes=/^(?::|\s?h(?:ours?|rs?)?\s?)(\d\d?)(?!\d)/.exec(rest);
      n=/^\s?[-\u2013\/.]\s?\d/.test(rest)?NaN:(Number(digits)+(minutes?minutes[1]/60:0))*((_FACTOR.find(([word])=>word.test(rest))||[])[1]||1)*(m[1]||m[2]?(/[+]/.test(m[1]+m[2])?1:-1):1);
    }
  }
  if(typeof n==='number'&&isFinite(n)) return n;
  if(other===undefined) throw new Error('not a number: '+asText(v));
  return other;
}
// A colour or a kind that a model names goes into a style or a class. Anything else in its place can
// load an address, which carries off what the model has read, or draw over the app.
function safeColor(c,other){ c=String(c||'').trim(); return /^(?:#[\da-f]{3,8}|[a-z]+|var\(--[\w-]+\)|(?:rgb|hsl)a?\((?:[\d\s.,%/-]|deg)+\))$/i.test(c)&&CSS.supports('color',c)?c:other; }
function safeWord(w){ return String(w||'').toLowerCase().replace(/[^\w-]/g,''); }
function safeImgUrl(u){ u=(u||'').trim(); return (/^https?:\/\//i.test(u)||/^data:image\//i.test(u))?u:''; }
// A remote image in a reply loads only when the person asks for it. Loading it
// is a request to whatever host the model named, and a model that has read an
// attacker's page can be told to put what it saw into that address — the
// fetch would leak it with nobody asked (Dec 2026 checklist audit, gap 1).
// data: images never leave the computer, so they still show at once.
// `alt` arrives already escaped.
function gatedImgHTML(url, alt, cls){
  const safe=safeImgUrl(url);
  if(!safe) return alt;
  if(/^data:image\//i.test(safe)) return '<img class="'+cls+'" src="'+esc(safe)+'" alt="'+alt+'" loading="lazy">';
  let host='';
  try{ host=new URL(safe).hostname; }catch(_){ return alt; }
  return '<button type="button" class="img-gate" data-src="'+esc(safe)+'" data-cls="'+esc(cls)+'" data-alt="'+alt+'">'+
    '<svg class="ico sm" aria-hidden="true"><use href="#i-image"/></svg>'+
    '<span>Show image from <strong>'+esc(host)+'</strong></span></button>';
}
document.addEventListener('click',e=>{
  const gate=e.target.closest&&e.target.closest('.img-gate');
  if(!gate) return;
  const img=document.createElement('img');
  img.className=gate.dataset.cls||'md-img';
  img.alt=gate.dataset.alt||'';
  // An inline onerror= would be dead under the page's CSP (script-src 'self').
  img.addEventListener('error',()=>{ img.replaceWith(document.createTextNode(img.alt||'Picture not available')); });
  img.src=gate.dataset.src;
  gate.replaceWith(img);
});
// ---- SYNTAX HIGHLIGHTING ----------------------------------------------------
// Self-contained on purpose: the gateway ships its own assets with no build
// step and a strict same-origin posture, so pulling in highlight.js from a CDN
// isn't an option. This is a small tokenizer — good enough to make code
// scannable, deliberately not a parser.
const HL_ALIASES={js:'js',jsx:'js',javascript:'js',ts:'js',tsx:'js',typescript:'js',json:'json',
  py:'py',python:'py',rb:'py',sh:'sh',bash:'sh',zsh:'sh',shell:'sh',console:'sh',
  html:'xml',xml:'xml',svg:'xml',css:'css',scss:'css',go:'js',rust:'js',rs:'js',
  java:'js',c:'js',cpp:'js','c++':'js',cs:'js',php:'js',sql:'sql',yaml:'yaml',yml:'yaml',
  toml:'yaml',ini:'yaml',diff:'diff',patch:'diff',md:'',markdown:'',text:'',txt:''};
const HL_KEYWORDS={
  js:/\b(const|let|var|function|return|if|else|for|while|class|extends|new|import|from|export|default|async|await|try|catch|finally|throw|typeof|instanceof|null|undefined|true|false|this|super|switch|case|break|continue|delete|in|of|yield|static|public|private|struct|impl|fn|pub|use|mut|match|package|type|interface|func|defer|go|nil|void|int|string|bool|float|double|final|abstract)\b/g,
  py:/\b(def|class|return|if|elif|else|for|while|import|from|as|with|try|except|finally|raise|lambda|yield|pass|break|continue|and|or|not|in|is|None|True|False|self|async|await|global|nonlocal|assert|del)\b/g,
  sh:/\b(if|then|else|elif|fi|for|while|do|done|case|esac|function|return|export|local|echo|cd|set|source|sudo|exit)\b/g,
  sql:/\b(SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|DROP|ALTER|JOIN|LEFT|RIGHT|INNER|OUTER|ON|GROUP|BY|ORDER|HAVING|LIMIT|AS|AND|OR|NOT|NULL|DISTINCT|UNION|INDEX|PRIMARY|KEY|FOREIGN|REFERENCES)\b/gi,
};
// 0x8769, 1_000, 2.5e-3 and 10n are numbers too. The minus in "a -1" is not part of one.
const _HL_NUMBER=/\b(?:0[xX][\da-fA-F_]+|0[bB][01_]+|0[oO][0-7_]+|\d[\d_]*(?:\.\d+)?(?:[eE][+-]?\d+)?)[a-zA-Z]{0,3}\b/g;
// Ordered: whichever pattern matches earliest wins, so a keyword inside a
// string is never highlighted as a keyword.
function _hlRules(lang){
  const r=[];
  if(lang==='diff') return [[/^[+][^+\n].*$/gm,'ha'],[/^[-][^-\n].*$/gm,'hr'],[/^@@.*$/gm,'hm'],[/^[+-]{3}.*$/gm,'hc']];
  if(lang==='xml'){ return [[/&lt;!--[\s\S]*?--&gt;/g,'hc'],[/&lt;\/?[\w:-]+/g,'hk'],[/[\w:-]+=/g,'hf'],[/"[^"\n]*"/g,'hs']]; }
  if(lang==='css'){ return [[/\/\*[\s\S]*?\*\//g,'hc'],[/[.#]?[\w-]+(?=\s*\{)/g,'hk'],[/[\w-]+(?=\s*:)/g,'hf'],[/:[^;{}]+/g,'hs']]; }
  if(lang==='json'||lang==='yaml'){
    r.push([/"(?:[^"\\]|\\.)*?"|'(?:[^'\\]|\\.)*?'/g,'hs']);
    if(lang==='yaml') r.push([/#.*$/gm,'hc'],[/^\s*[\w.-]+(?=\s*:)/gm,'hf']);
    else r.push([/"[\w .-]+"(?=\s*:)/g,'hf']);
    r.push([/\b-?\d+(?:\.\d+)?\b/g,'hn'],[/\b(true|false|null|yes|no)\b/gi,'hk']);
    return r;
  }
  // Comments and strings first — they swallow anything inside them.
  r.push([/\/\*[\s\S]*?\*\/|(?:^|\s)(?:\/\/|#).*$/gm,'hc']);
  r.push([/"(?:[^"\\\n]|\\.)*?"|'(?:[^'\\\n]|\\.)*?'|`(?:[^`\\]|\\.)*?`/g,'hs']);
  if(HL_KEYWORDS[lang]) r.push([HL_KEYWORDS[lang],'hk']);
  r.push([_HL_NUMBER,'hn']);
  r.push([/\b([A-Za-z_$][\w$]*)(?=\s*\()/g,'hf']);
  return r;
}
// Operates on ALREADY-ESCAPED text and only ever inserts <span class="h*">,
// so it cannot introduce markup the escaper removed.
function escText(s){
  return (s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
function highlight(escaped, lang){
  const kind=HL_ALIASES[(lang||'').toLowerCase()];
  if(kind===undefined||kind==='') return escaped;
  const rules=_hlRules(kind);
  const spans=[];
  for(const [rx,cls] of rules){
    rx.lastIndex=0; let m;
    while((m=rx.exec(escaped))!==null){
      if(m[0]==='') { rx.lastIndex++; continue; }
      // Keep the match offset honest when the pattern used a lookbehind-ish
      // leading space (the comment rule does).
      let start=m.index, text=m[0];
      const lead=text.match(/^\s+/);
      if(lead && cls==='hc'){ start+=lead[0].length; text=text.slice(lead[0].length); }
      spans.push({start,end:start+text.length,cls});
    }
  }
  spans.sort((a,b)=>a.start-b.start||b.end-a.end);
  let out='',at=0;
  for(const sp of spans){
    if(sp.start<at) continue;            // already inside an earlier match
    if(sp.start>=escaped.length) break;
    out+=escaped.slice(at,sp.start)+'<span class="'+sp.cls+'">'+escaped.slice(sp.start,sp.end)+'</span>';
    at=sp.end;
  }
  return out+escaped.slice(at);
}

// ---- MARKDOWN ---------------------------------------------------------------
function _codeBlockHTML(lang, code){
  const clean=code.replace(/\n$/,'');
  // Without a language there is nothing to say above the code ("text" says nothing either), so
  // Copy stands beside it instead of in an empty bar.
  const label=/^(?:te?xt|plain(?:text)?|none)$/i.test(lang||'')?'':esc((lang||'').toLowerCase());
  // data-raw carries the *unhighlighted* source so COPY yields real code, not
  // markup, no matter what the highlighter did to it.
  return '<div class="codeblock'+(label?'':' bare')+'" data-raw="'+esc(clean)+'">'+
    '<div class="cb-head">'+(label?'<span class="cb-lang">'+label+'</span>':'')+
    '<button class="cb-copy" title="Copy code">'
      +'<svg class="ico sm" aria-hidden="true"><use href="#i-copy"/></svg><span>Copy</span></button></div>'+
    '<pre><code>'+highlight(escText(clean),lang)+'</code></pre></div>';
}
// "21,400 €" broke in front of its sign at the edge of a cell. What stands in `code` is copied as it is.
const _amounts=t=>String(t).replace(/`[^`]*`|(\d) (?=[$\u20ac\u00a3\u00a5\u20ba\u20b9%\u00b0]|\d{3}(?!\d)|\p{L}{1,3}(?:\/\p{L})?(?!\p{L}))|([$\u20ac\u00a3\u00a5\u20ba\u20b9]) (?=\d)/gu,(m,a,b)=>a||b?(a||b)+'\u00a0':m);
function _tableHTML(rows, aligns){
  const cell=(text,i,tag)=>{
    const a=aligns[i]?' style="text-align:'+aligns[i]+'"':'';
    return '<'+tag+a+'>'+_inline(_amounts(text||''))+'</'+tag+'>';
  };
  // Every row gets the header's columns: a model that drops or adds a "|" must not shift the rest
  // or lose what it wrote.
  const last=aligns.length-1, line=(r,tag)=>'<tr>'+aligns.map((_,i)=>cell(i===last?r.slice(i).join(' | '):r[i],i,tag)).join('')+'</tr>';
  return '<div class="md-table-wrap"><table class="md-table"><thead>'+line(rows[0],'th')+
    '</thead><tbody>'+rows.slice(1).map(r=>line(r,'td')).join('')+'</tbody></table></div>';
}
// A "|" that is escaped or inside `code` belongs to the cell.
function _splitRow(line){
  const cells=line.trim().replace(/^\|/,'').match(/(?:\\\||`[^`]*`|[^|])*(?:\||$)/g)||[];
  if(cells.length&&cells[cells.length-1]==='') cells.pop();
  return cells.map(c=>c.replace(/\|$/,'').replace(/\\\|/g,'|').trim());
}
const _TABLE_RULE=/^\s*\|?\s*:?-+:?\s*(?:\|\s*:?-+:?\s*)*\|?\s*$/;
// Maths as text: no local model leaves LaTeX out, and "\frac{a}{b} \times 100" was shown as typed.
// Not typesetting. Takes escaped text, gives escaped text with <sup> and <sub>.
const _TEX={alpha:'α',beta:'β',gamma:'γ',delta:'δ',epsilon:'ε',varepsilon:'ε',zeta:'ζ',eta:'η',theta:'θ',iota:'ι',kappa:'κ',lambda:'λ',mu:'μ',nu:'ν',xi:'ξ',pi:'π',rho:'ρ',sigma:'σ',tau:'τ',phi:'φ',varphi:'φ',chi:'χ',psi:'ψ',omega:'ω',
  Gamma:'Γ',Delta:'Δ',Theta:'Θ',Lambda:'Λ',Xi:'Ξ',Pi:'Π',Sigma:'Σ',Phi:'Φ',Psi:'Ψ',Omega:'Ω',
  times:'×',cdot:'·',div:'÷',pm:'±',mp:'∓',ast:'∗',circ:'∘',bullet:'•',le:'≤',leq:'≤',ge:'≥',geq:'≥',ne:'≠',neq:'≠',approx:'≈',equiv:'≡',sim:'∼',cong:'≅',propto:'∝',ll:'≪',gg:'≫',infty:'∞',
  partial:'∂',nabla:'∇',sum:'∑',prod:'∏',int:'∫',oint:'∮',sqrt:'√',to:'→',rightarrow:'→',leftarrow:'←',leftrightarrow:'↔',Rightarrow:'⇒',Leftarrow:'⇐',Leftrightarrow:'⇔',implies:'⇒',iff:'⇔',mapsto:'↦',
  in:'∈',notin:'∉',subset:'⊂',subseteq:'⊆',supset:'⊃',supseteq:'⊇',cup:'∪',cap:'∩',setminus:'∖',emptyset:'∅',varnothing:'∅',forall:'∀',exists:'∃',neg:'¬',land:'∧',wedge:'∧',lor:'∨',vee:'∨',oplus:'⊕',otimes:'⊗',perp:'⊥',parallel:'∥',mid:'|',angle:'∠',
  ldots:'…',dots:'…',cdots:'⋯',vdots:'⋮',prime:'′',hbar:'ℏ',ell:'ℓ',langle:'⟨',rangle:'⟩',lfloor:'⌊',rfloor:'⌋',lceil:'⌈',rceil:'⌉',therefore:'∴',because:'∵',quad:'  ',qquad:'    ',
  lt:'&lt;',gt:'&gt;',vert:'|',lvert:'|',rvert:'|',Vert:'‖',lVert:'‖',rVert:'‖',nmid:'∤',triangle:'△',degree:'°',checkmark:'✓',star:'⋆',uparrow:'↑',downarrow:'↓',longrightarrow:'→',Longrightarrow:'⇒',hline:'',
  left:'',right:'',big:'',Big:'',bigg:'',Bigg:'',bigl:'',bigr:'',displaystyle:'',textstyle:'',limits:'',nolimits:''};
const _TEX_SETS={R:'ℝ',N:'ℕ',Z:'ℤ',Q:'ℚ',C:'ℂ',P:'ℙ',E:'𝔼'};
// Over a letter they mean something: x̄ is the mean of x. The app's font has no place for them on a
// Greek one, and no arrow at all.
const _TEX_OVER={hat:'\u0302',widehat:'\u0302',bar:'\u0304',overline:'\u0304',tilde:'\u0303',widetilde:'\u0303',dot:'\u0307',ddot:'\u0308',vec:''};
function _tex(s){
  // Braces around what is put in, or \cdot\mathbf{x} becomes \cdotx, which is nothing.
  const arg='\\{((?:[^{}]|\\{(?:[^{}]|\\{[^{}]*\\})*\\})*)\\}', part=x=>/^(?:[\w.α-ωΑ-Ω√]*(?:<su[bp]>[^<]*<\/su[bp]>)*!?|[A-Za-zα-ωΑ-Ω]?\([^()]*\))$/.test(x)?x:'('+x+')';
  const swap=(rx,fn)=>{ for(let i=0,was='';i<8&&was!==s;i++){ was=s; s=s.replace(rx,fn); } };
  s=s.replace(/\\(?:begin|end)\{[^}]*\}(?:\{[lcr|\s]*\})?/g,'').replace(/\\([{}])/g,(m,c)=>c==='{'?'\x02':'\x03').replace(/\\+(&amp;|\|)/g,(m,c)=>m[1]==='\\'?m:c==='|'?'‖':'\x04');
  swap(new RegExp('\\\\('+Object.keys(_TEX_OVER).join('|')+')(?![A-Za-z])\\s*(?:'+arg+'|([A-Za-z])(?![A-Za-z0-9]))','g'),(m,k,a,b)=>{ const x=_tex(a||b||''); return '{'+x+(/^[A-Za-z]$/.test(x)?_TEX_OVER[k]:'')+'}'; });
  swap(new RegExp('\\\\(?:text|textbf|textit|mathrm|mathbf|mathit|mathsf|mathcal|operatorname|boxed|mathscr|mathfrak|textrm|texttt|boldsymbol|bm|ce|cancel|underline|underbrace|overbrace|overrightarrow)\\*?'+arg,'g'),'{$1}');
  s=s.replace(/\\mathbb\{(\w)\}/g,(m,c)=>_TEX_SETS[c]||c);
  s=s.replace(new RegExp('\\\\[dt]?binom\\s*'+arg+'\\s*'+arg,'g'),'C($1, $2)').replace(new RegExp('\\s*\\\\pmod\\s*'+arg,'g'),' (mod $1)').replace(new RegExp('\\s*\\\\tag\\*?\\s*'+arg,'g'),'   ($1)');
  s=s.replace(/\\([dt]?frac)\s*(\d)\s*(\d)/g,'\\$1{$2}{$3}').replace(new RegExp('([\\^_])\\s*(\\\\[dt]?frac\\s*'+arg+'\\s*'+arg+')','g'),'$1{$2}');
  swap(new RegExp('\\\\[dt]?frac\\s*'+arg+'\\s*'+arg,'g'),(m,a,b,at,all)=>'{'+part(_tex(a))+'/'+part(_tex(b))+(/^[\w\\(]/.test(all.slice(at+m.length))?' ':'')+'}');
  swap(new RegExp('\\\\sqrt\\s*(?:\\[([^\\]]*)\\])?\\s*'+arg,'g'),(m,n,x)=>{ const of=_tex(x); return (n?'<sup>'+n+'</sup>':'')+'√'+(/</.test(of)?'('+of+')':part(of)); });
  s=s.replace(/\\\\(?:\[[^\]]*\])?/g,'<br>').replace(/\\[,;:! ]/g,' ').replace(/&amp;/g,' ').replace(/~/g,' ');
  s=s.replace(/\\([A-Za-z]+)/g,(m,name)=>_TEX[name]!==undefined?_TEX[name]:name).replace(/\\([%$#_])/g,'$1');
  swap(new RegExp('([\\^_])(?:'+arg+'|(&\\w+;|[^\\s{}<]))','g'),(m,k,a,b)=>{ const t=k==='^'?'sup':'sub'; return '<'+t+'>'+(a!==undefined?a:b)+'</'+t+'>'; });
  return s.replace(/[{}]/g,'').replace(/\x02/g,'{').replace(/\x03/g,'}').replace(/\x04/g,'&amp;').replace(/^(?:\s|<br>)+|(?:\s|<br>)+$/g,'');
}
// The full stop, quote or bracket after an address is the sentence's, not the address's: [address, rest].
function _urlEnd(u){
  let end=''; for(let t;(t=/(?:[.,;:!?*_~'"\]]|&quot;|&#39;|&gt;|&lt;.*|\))$/.exec(u))&&!(t[0]===')'&&u.split('(').length>=u.split(')').length);){ end=t[0]+end; u=u.slice(0,-t[0].length); }
  return [u,end];
}
// What a number in an answer stands for: "a storm is coming [1]", and below it "[1]: https://…",
// "[1] Lake News, https://…" or "1. [Lake News](https://…)". Such numbers led nowhere.
let _refs=new Map();
function _refsIn(lines){
  const said=new Map(), listed=new Map();
  for(let i=0;i<lines.length;i++){
    if(_FENCE.test(lines[i])){ i=_fenceEnd(lines,i); continue; }
    const m=/^[\s>]*(?:[-*+•]\s+)?(?:\*\*)?(?:\[\^?([^\[\]\s]{1,20})\](?:\*\*)?:?|(\d{1,3})[.)])\s+(\S.*)$/.exec(lines[i]); if(!m) continue;
    const at=/\]\(\s*<?(https?:\/\/(?:[^()\s<>]|\([^()\s]*\))+)|<?(https?:\/\/[^\s<>]+)/i.exec(m[3]);
    // A footnote that is only words leads nowhere, and is a footnote all the same.
    if(!at){ if(/^\s*\[\^[^\]]+\]:/.test(lines[i])&&!said.has(m[1].toLowerCase())) said.set(m[1].toLowerCase(),''); continue; }
    const url=at[1]||_urlEnd(at[2])[0];
    // A step of a recipe that holds a link is no source: that is a link, or a title and one.
    if(m[1]){ if(!said.has(m[1].toLowerCase())) said.set(m[1].toLowerCase(),url); }
    else if(/^(?:\*\*|["\u201c])?(?:\[|<?https?:)/i.test(m[3])||/^[)>\s.*]*$/.test(m[3].slice(at.index+at[0].length))) listed.set(m[2],url);
  }
  return new Map([...listed,...said]);
}
// Its own line below the answer. Markdown's way to write it down, `[1]: https://… "Lake News"`,
// stood there as it was; it reads as "[1] Lake News", with the link on the words.
function _sourceLine(line){
  const m=/^\[\^?([^\[\]\s]{1,20})\]:\s+(\S.*)$/.exec(line); if(!m||!_refs.has(m[1].toLowerCase())) return line;
  const at=/^<?(https?:\/\/(?:[^()\s<>]|\([^()\s]*\))+)>?(?:\s+(?:"(.+)"|'(.+)'|\((.+)\)))?$/i.exec(m[2]);
  const said=at&&((at[2]||at[3]||at[4]||'').replace(/[\[\]]/g,'').trim()||at[1].replace(/^https?:\/\/(?:www\.)?/i,'').replace(/\/$/,''));
  return '['+m[1]+'] '+(at?'['+(said.length>80?said.slice(0,79)+'\u2026':said)+']('+at[1]+')':m[2]);
}
// Inline formatting only. Takes escaped text. What must not be read as markup again (code, maths,
// addresses) is set aside first: `a*b*c` used to lose its stars and go italic inside the code.
// Models write H<sub>2</sub>O and <kbd>Ctrl</kbd>, for which Markdown has no sign of its own. Only
// these, in pairs and without attributes; everything else stays the text it is.
function _fewTags(s){
  for(let i=0,was='';i<3&&was!==s;i++){ was=s; s=s.replace(/&lt;(sub|sup|kbd|b|i|u|em|strong|mark|small)&gt;((?:(?!&lt;\1&gt;)[\s\S])*?)&lt;\/\1&gt;/gi,(m,t,inner)=>'<'+t.toLowerCase()+'>'+inner+'</'+t.toLowerCase()+'>'); }
  return s;
}
function _inline(s){
  const held=[], hold=h=>'\x01'+(held.push(h)-1)+'\x01';
  // Inside an attribute only text may stand: markup in there would close it.
  const plainly=t=>t.replace(/\x01(\d+)\x01/g,(m,n)=>held[+n].replace(/<[^>]*>/g,''));
  s=s.replace(/(`+)(?!`)([\s\S]*?[^`])\1(?!`)/g,(m,t,c)=>hold('<code>'+c.replace(/^ (.*\S.*) $/,'$1')+'</code>'));
  // C:\Users\me\.config is a path, not escapes.
  s=s.replace(/(?:\b[A-Za-z]:|%\w+%|(^|[\s(])(?:~|\.{1,2})|\\\\[\w.$-]+)\\(?:(?!&(?:quot|lt|gt|#39);)[^\s|*?\x01])*/g,(m,before='')=>before+hold(m.slice(before.length)));
  s=s.replace(/\\\(([\s\S]+?)\\\)|\\\[([\s\S]+?)\\\]|\$\$([\s\S]+?)\$\$/g,(m,a,b,c)=>hold('<span class="tex">'+_tex(a||b||c)+'</span>'));
  // One dollar is mostly money. Maths has something a price does not.
  s=s.replace(/(^|[^\w$\\])\$(?=\S)([^$\n]*?[^\s$\\])\$(?![\w$])/g,(m,p,t)=>/[\\^_=]|^[A-Za-z]$|^[A-Za-z]\W/.test(t)?p+hold('<span class="tex">'+_tex(t)+'</span>'):m);
  s=s.replace(/\\([\\`*_{}\[\]()#+\-.!|~$])/g,(m,c)=>hold(c));
  s=s.replace(/&amp;(nbsp|lt|gt|amp|quot|#\d{1,6}|#x[\da-f]{1,6});/gi,'&$1;').replace(/&lt;br\s*\/?&gt;/gi,'<br>');
  s=_fewTags(s);
  // An address may hold a pair of brackets: …/wiki/Lira_(currency)
  const to='\\(\\s*((?:[^()\\s]|\\([^()\\s]*\\))+)(?:\\s+(?:&quot;|&#39;)[\\s\\S]*?(?:&quot;|&#39;))?\\s*\\)';
  // Where it leads is said on it when its words don't: the app's window has no line at the bottom for that.
  const link=(u,t)=>{ const to=esc(safeUrl(plainly(u).replace(/&amp;/g,'&'))); return hold('<a href="'+to+'"'+(plainly(t)===to?'':' title="'+to+'"')+' target="_blank" rel="noopener noreferrer">')+t.replace(/https?:\/\/[^\s<\x01]+|[\[\]]/g,m=>hold(m))+hold('</a>'); };
  // Images before links — otherwise the link rule eats the ](…) and leaves a
  // stray "!". safeImgUrl drops anything that isn't http(s) or a data:image.
  s=s.replace(new RegExp('!\\[([^\\]]*)\\]'+to,'g'),(m,alt,u)=>hold(gatedImgHTML(plainly(u).replace(/&amp;/g,'&'),plainly(alt),'md-img')));
  // A link to a file on this computer can't be opened from the page, so its name and place are shown.
  s=s.replace(new RegExp('\\[((?:[^\\[\\]]|\\[[^\\[\\]]*\\])+)\\]'+to,'g'),(m,t,u)=>/^https?:/i.test(u)?link(u,t):(t===u||held[+t.slice(1,-1)]==='<code>'+u+'</code>'?t:t+' ('+hold(u.replace(/^mailto:/i,''))+')'));
  s=s.replace(/&lt;(https?:\/\/[^\s<]+?)&gt;/g,(m,u)=>link(u,hold(u)));
  if(_refs.size){
    const to=n=>_refs.get(n.toLowerCase()), num=n=>to(n)?link(to(n),n):n;
    // [Lake News][1]. But [1][2] are two numbers, and [1][1] is one said twice.
    s=s.replace(/\[([^\[\]]+)\]\[\^?([^\[\]\s\x01]+)\]/g,(m,t,n)=>!to(n)||(t!==n&&to(t))?m:t===n?link(to(n),'['+n+']'):link(to(n),t));
    s=s.replace(/\[(\d+(?:\s*[,;\u2013-]\s*\d+)+)\]/g,(m,all)=>all.match(/\d+/g).every(to)?hold('[')+all.replace(/\d+/g,num)+hold(']'):m);
    s=s.replace(/(?:\[\^?([^\[\]\s\x01]+)\]|\u3010(\d+)(?:\u2020[^\u3010\u3011]*)?\u3011)(?!:)/g,(m,a,b)=>to(a||b)?link(to(a||b),'['+(a||b)+']'):_refs.has((a||b).toLowerCase())?'['+(a||b)+']':m);
  }
  s=s.replace(/(^|[^\w\/"=])(https?:\/\/[^\s<\x01]+)/g,(m,p,u)=>{ const [at,end]=_urlEnd(u); return p+link(at,hold(at))+end; });
  // A marker opens before a letter and closes after one, so 5 * 3 * 2 keeps its stars, and any
  // script may follow it directly: **kelime**si, **重要**です.
  s=s.replace(/\*\*\*(?=\S)([\s\S]*?\S)\*\*\*/g,'<strong><em>$1</em></strong>');
  s=s.replace(/\*\*(?=[^\s*])([\s\S]*?\S)\*\*/g,'<strong>$1</strong>');
  s=s.replace(/(^|[^\p{L}\p{N}_])__(?=\S)([^_]*[^\s_]\s[^_]*[^\s_]|[^_]*[^\p{L}\p{N}_\s])__(?![\p{L}\p{N}_])/gu,'$1<strong>$2</strong>');
  s=s.replace(/(^|[^\p{L}\p{N}_*\\)\]])\*(?=[^\s*])([^*\n]*?[^\s*])\*(?![\p{N}_*])/gu,'$1<em>$2</em>');
  s=s.replace(/(^|[^\p{L}\p{N}_])_(?=[^\s_])([^_\n]*?[^\s_])_(?![\p{L}\p{N}_])/gu,'$1<em>$2</em>');
  s=s.replace(/~~(?=\S)([\s\S]*?\S)~~/g,'<del>$1</del>');
  for(let i=0;i<4&&s.includes('\x01');i++) s=s.replace(/\x01(\d+)\x01/g,(m,n)=>held[+n]);
  return s;
}
// Each block is one element, so a reply that grows is repainted from the block that changed.
// `live`: the last line is still being written, and with it an address on it.
function mdBlocks(src,live){
  const lines=_lines(src); _refs=_refsIn(live?lines.slice(0,-1):lines);
  try{ return _mdBlocks(lines); } finally{ _refs=new Map(); }
}
function md(src,live){ return mdBlocks(src,live).join(''); }
const _FENCE=/^(\s*)(`{3,}|~{3,})\s*([^\s`]*)[^`]*$/, _ITEM=/^(\s*)([-*+•]|\d{1,9}[.)])(?:\s+(.*)|)$/;
const _RULE=/^([-*_])(?:\s*\1){2,}$/;
// Where the code opened on line i ends: at its closing fence, or with the text. A Markdown file
// shown as code holds fences of its own.
function _fenceEnd(lines,i){
  const f=_FENCE.exec(lines[i]), nested=/^(?:md|markdown)$/i.test(f[3]); let open=1;
  while(++i<lines.length){
    const g=_FENCE.exec(lines[i]); if(!g||g[2][0]!==f[2][0]||g[2].length<f[2].length) continue;
    if(!g[3]&&!--open) break;
    if(g[3]&&nested) open++;
  }
  return i;
}
// Small models open a fence at the end of a sentence and close it at the end of the last line of
// code. Each gets a line of its own here.
function _lines(src){
  const all=String(src||'').replace(/\r\n?/g,'\n').replace(/[\x00-\x03]/g,'').split('\n'), out=[]; let code='';
  all.forEach(line=>{
    const f=_FENCE.exec(line), glued=f?null:(code?/^([^`]*[^\s`])\s*(`{3,})\s*$/:/^([^`]*(?::\s*|[^\s`]\s*(?=`{3,}\w)))(`{3,}[\w+#.-]*)\s*$/).exec(line);
    if(f) code=!code?f[2]:!f[3]&&f[2].startsWith(code)?'':code;
    else if(glued&&(!code||glued[2].startsWith(code))){ code=code?'':'```'; out.push(glued[1],glued[2]); return; }
    out.push(line);
  });
  return out;
}
const _indent=line=>/^\s*/.exec(line)[0].replace(/\t/g,'    ').length;
// Line-oriented rather than one big regex chain, which is what makes nested lists, code in lists,
// tables and blockquotes tractable at all. Quotes and list items come back in here with their own
// lines, their margin taken off.
function _mdBlocks(lines) {
  const out=[];
  let para=[];
  const flushPara=()=>{ if(para.length){ out.push('<p>'+_inline(esc(para.join('\n')).replace(/\n/g,'<br>'))+'</p>'); para=[]; } };
  for(let i=0;i<lines.length;i++){
    const line=lines[i], bare=line.trim();
    if(!bare){ flushPara(); continue; }

    // Code: up to a closing fence of the same kind, at least as long, or the end of the text.
    const f=_FENCE.exec(line);
    // The opening line alone is no code yet, and its language may still be coming in: drawn now,
    // the box would first stand there empty and then change its shape.
    if(f&&i===lines.length-1) continue;
    if(f){
      const end=_fenceEnd(lines,i), body=lines.slice(i+1,end).map(l=>l.slice(Math.min(f[1].length,/^\s*/.exec(l)[0].length)));
      i=end; flushPara(); out.push(_codeBlockHTML(f[3],body.join('\n'))); continue;
    }
    // Maths on lines of its own.
    const m=/^(\\\[|\$\$)(.*)$/.exec(bare);
    if(m){
      const end=m[1]==='$$'?'$$':'\\]', body=[m[2]]; let j=i;
      while(!body[body.length-1].trimEnd().endsWith(end)&&j+1<lines.length&&lines[j+1].trim()) body.push(lines[++j]);
      const text=body.join('\n').trimEnd();
      if(text.endsWith(end)){ i=j; flushPara(); out.push('<div class="tex">'+_tex(esc(text.slice(0,-2)))+'</div>'); continue; }
    }
    // Table: a header row followed by a |---|---| delimiter with as many columns.
    if(bare.includes('|')&&i+1<lines.length&&_TABLE_RULE.test(lines[i+1])&&_splitRow(lines[i+1]).length===_splitRow(bare).length){
      const aligns=_splitRow(lines[i+1]).map(c=>c.endsWith(':')?(c.startsWith(':')?'center':'right'):'');
      const rows=[_splitRow(esc(bare))]; i+=2;
      while(i<lines.length&&lines[i].trim()&&lines[i].includes('|')) rows.push(_splitRow(esc(lines[i++])));
      i--; flushPara(); out.push(_tableHTML(rows,aligns)); continue;
    }
    // Headings — real levels, not everything flattened to h3.
    const h=/^(#{1,6})\s+(.+?)(?:\s+#+)?$/.exec(bare);
    if(h){ flushPara(); const lv=h[1].length; out.push('<h'+lv+'>'+_inline(esc(h[2]))+'</h'+lv+'>'); continue; }
    if(_RULE.test(bare)){ flushPara(); out.push('<hr>'); continue; }
    // Blockquote — consecutive "> " lines become one quote.
    if(bare[0]==='>'){
      const body=[];
      while(i<lines.length&&/^\s*>/.test(lines[i])) body.push(lines[i++].replace(/^\s*>\s?/,''));
      // "[!NOTE]", as GitHub has it: what the quote is, or its title behind that.
      const c=/^\[!(note|tip|important|warning|caution)\]\s*(.*)$/i.exec(body[0]);
      if(c) body.splice(0,1,'**'+(c[2]||c[1][0].toUpperCase()+c[1].slice(1).toLowerCase())+'**','');
      i--; flushPara(); out.push('<blockquote>'+_mdBlocks(body).join('')+'</blockquote>'); continue;
    }
    // A number starts a list anywhere but in the middle of a sentence: "in\n1984. Then".
    const li=_ITEM.exec(line);
    if(li&&(li[3]||i+1===lines.length||!para.length)&&!(para.length&&/\d/.test(li[2])&&parseInt(li[2])!==1)){
      flushPara(); const next=_listAt(lines,i); out.push(next.html); i=next.end-1; continue;
    }
    para.push(_refs.size?_sourceLine(bare):bare);
  }
  flushPara();
  return out;
}
// One list, from its first item to the line where it ends. Blank lines between items do not end
// it: "1. … 2. … 3. …" written with room between them came out as 1. 1. 1.
function _listAt(lines, start){
  const base=_indent(lines[start]), ordered=/^\s*\d/.test(lines[start]), items=[];
  const sibling=line=>{ const m=_ITEM.exec(line||''); return m&&_indent(line)<=base+1&&/\d/.test(m[2])===ordered&&!_RULE.test(line.trim())?m:null; };
  const text=j=>{ while(j<lines.length&&!lines[j].trim()) j++; return j; };
  let i=start;
  for(let m;(m=sibling(lines[i]));){
    // What belongs to the item: everything further in than its marker, and a sentence that goes on
    // below it. Code inside runs to its own end, whatever its margin.
    const body=[m[3]||''];
    for(i++;i<lines.length;i++){
      const line=lines[i], f=_FENCE.test(line);
      if(!line.trim()){ if(_indent(lines[text(i)]||'')<=base+1) break; }
      else if(_indent(line)<=base+1&&(_ITEM.test(line)||!/^\s*\p{Ll}/u.test(line))) break;
      if(f){ const end=_fenceEnd(lines,i); body.push(...lines.slice(i,end+1)); i=end; }
      else body.push(line);
    }
    items.push({value:ordered?parseInt(m[2]):0,html:_itemHTML(body)});
    if(sibling(lines[text(i)])) i=text(i);
  }
  // The numbers are the model's. A list that goes on after a code block starts where it left off,
  // and only one that writes "1." every time is counted for it.
  const from=items[0].value, all1=items.every(it=>it.value===1), tag=ordered?'ol':'ul';
  const html='<'+tag+(ordered&&from!==1?' start="'+from+'"':'')+'>'+items.map((it,n)=>
    '<li'+(ordered&&!all1&&it.value!==from+n?' value="'+it.value+'"':'')+(it.html.startsWith('<input')?' class="task"':'')+'>'+it.html+'</li>').join('')+'</'+tag+'>';
  return {html,end:i};
}
function _itemHTML(body){
  const margin=Math.min(...body.slice(1).filter(l=>l.trim()).map(l=>/^\s*/.exec(l)[0].length));
  const lines=body.map((l,n)=>n&&isFinite(margin)?l.slice(Math.min(margin,/^\s*/.exec(l)[0].length)):l);
  const task=/^\[([ xX])\]\s+/.exec(lines[0]); if(task) lines[0]=lines[0].slice(task[0].length);
  const blocks=_mdBlocks(lines), one=blocks.length?/^<p>([\s\S]*)<\/p>$/.exec(blocks[0]):null;
  // The first line sits beside its marker, without the space of a paragraph.
  if(one) blocks[0]=blocks.length>1&&blocks[1].startsWith('<p>')?blocks[0]:one[1];
  return (task?'<input type="checkbox" disabled'+(task[1]===' '?'':' checked')+'> ':'')+blocks.join('');
}
// strip plain text of markdown/HUD for speech. A table was read with every bar and dash of it, the
// number of a source as part of the sentence ("rose 1 by 3%"), an address sign by sign, and a list
// in one breath: the end of a line is a pause.
function plain(text){
  return shownText(text).replace(/```[\s\S]*?(?:```|$)/g,'\ncode block\n')
    .replace(/^ {0,3}\[[^\]\n]+\]:\s+\S.*$/gm,'').replace(/\[(?:\d+|\^[^\]\n]+)\](?:\([^)\n]*\))?/g,'')
    .replace(/!?\[([^\]]*)\]\([^)]+\)/g,'$1').replace(/<(?=https?:)([^\s>]+)>/g,'$1').replace(/https?:\/\/(?:www\.)?([^\s\/?#)]+)[^\s)]*?(?=[.,;:!?]*(?:[\s)]|$))/g,'$1')
    .replace(/^[ \t|:-]*-[ \t|:-]*$/gm,'').replace(/^[ \t]*\|.*$/gm,row=>row.split('|').map(c=>c.trim()).filter(Boolean).join(', '))
    .replace(/^\s*(?:#{1,6}|>|[-*+\u2022])\s+(?:\[[ xX]\]\s+)?/gm,'').replace(/\*+(?=\S)|[`_]/g,'').replace(/(\S)\*+/g,'$1')
    .split('\n').map(l=>l.replace(/\s+/g,' ').replace(/ (?=[.,;:!?])/g,'').trim()).filter(Boolean).map(l=>/[.,;:!?\u2026]["')\u201d]?$/.test(l)?l:l+'.').join(' ');
}
/* What is in view. A question goes to the top of the window when it is sent, with the space below it
   free for the answer, and nothing moves until the answer has filled that. From there the view
   follows its end, until the person moves up, by however little, and again once they are back at the
   end. The end was the only fixed point: a reply of three lines pushed everything above it up in
   five steps, and "Near the bottom" used to count as following, so a touchpad, which scrolls a few
   pixels at a time, was undone by the next piece of text. */
const END_SLACK=48;     // px from the end, on the way down, that counts as being back
const TOP_GAP=24;       // above a question that was just sent
const END_GAP=56;       // below the last line of the chat
let _stick=true, _lastTop=0, _asked=null, _askedTop=0;
const _glide={to:null,at:0,frame:0};
function topOf(el){ return el.offsetTop-log.offsetTop; }
// The end of what was written. Below a short answer there is still the free space.
function chatEnd(){
  const last=log.querySelector('.j-thread')?.lastElementChild;
  return last?Math.min(log.scrollHeight,topOf(last)+last.offsetHeight+END_GAP):log.scrollHeight;
}
function gapBelow(){ return chatEnd()-log.scrollTop-log.clientHeight; }
// Free space under the last question, as much as brings it to the top. A long one may lose its
// beginning: four tenths of the window are for the answer.
function fitRoom(){
  const thread=log.querySelector('.j-thread'); if(!thread) return;
  const asked=_asked&&_asked.isConnected, was=_askedTop, there=asked&&_stick&&Math.abs(_lastTop-was)<2, look=getComputedStyle(log);
  _askedTop=asked?Math.max(0,topOf(_asked)-TOP_GAP,topOf(_asked)+_asked.offsetHeight-Math.round(log.clientHeight*.6)):0;
  const room=asked?Math.max(0,_askedTop+log.clientHeight-parseFloat(look.paddingTop)-parseFloat(look.paddingBottom))+'px':'';
  if(thread.style.minHeight!==room) thread.style.minHeight=room;
  // Something above it changed its height: a wider window, or old messages that were taken off. Or
  // the message box gave a line back, and there was too little room for a moment.
  if(there&&_glide.to===null&&Math.abs(log.scrollTop-_askedTop)>=.5){ log.scrollTop=_askedTop; _lastTop=log.scrollTop; }
}
// The browser takes the view up by itself when the chat gets shorter (a card closes) or its window
// taller (the message box is empty again). It says so a frame later, when there may be more below
// already, and that counted as the person moving up: after a question of three lines the reply was
// written out of sight.
function moved(){ if(log.scrollTop<_lastTop) _lastTop=log.scrollTop; }
// A box is measured by making it small first, and the view gets back what it lost by that.
function keepView(measure){
  const top=log.scrollTop; measure(); fitRoom();
  if(log.scrollTop<top) log.scrollTop=top;
}
// While the mouse button is down in the chat, or something in it is selected, it keeps still: the
// sentence somebody was marking ran away under the pointer.
let _pressed=false, _held=false;
function holding(){
  const s=getSelection();
  return _pressed||!!(s&&!s.isCollapsed&&s.anchorNode&&log.contains(s.anchorNode));
}
function letGo(){ if(_held&&!holding()){ _held=false; scrollDown(); } }
log.addEventListener('pointerdown',e=>{ if(e.button===0&&e.clientX<log.getBoundingClientRect().left+log.clientWidth) _pressed=true; });
for(const type of ['pointerup','pointercancel','blur']) window.addEventListener(type,()=>{ if(_pressed){ _pressed=false; letGo(); } });
document.addEventListener('selectionchange',letGo);
// Down, never up, and in one short movement. More text on the way only sets its end further down.
function moveTo(top,soft){
  top=Math.min(top,log.scrollHeight-log.clientHeight);
  if(!soft||document.hidden||!motionOK()){
    _glide.to=null; if(top-log.scrollTop>=.5) log.scrollTop=top;
    _lastTop=log.scrollTop; return;
  }
  if(top-log.scrollTop<.5&&_glide.to===null) return;
  _glide.to=Math.max(top,_glide.to||0);
  if(!_glide.frame){ _glide.at=performance.now(); _glide.frame=requestAnimationFrame(glide); }
}
function glide(now){
  _glide.frame=0; if(_glide.to===null) return;
  if(!_stick||holding()){ _glide.to=null; _held=_stick; syncJump(); return; }
  const to=Math.min(_glide.to,log.scrollHeight-log.clientHeight), left=to-log.scrollTop, ms=Math.min(50,Math.max(0,now-_glide.at));
  _glide.at=now;
  if(left<=1){ log.scrollTop=to; _glide.to=null; }
  else{ log.scrollTop+=Math.max(1,left*(1-Math.exp(-ms/75))); _glide.frame=requestAnimationFrame(glide); }
  _lastTop=log.scrollTop; syncJump();
}
log.addEventListener('scroll',()=>{
  const top=log.scrollTop;
  // The page itself only moves the view down, or up with content that went away, and then the
  // end is still on screen. A display scaled to 125% leaves up to a pixel of gap there.
  if(top<_lastTop){ if(log.scrollHeight-top-log.clientHeight>1.5) _stick=false; }
  else if(top>_lastTop&&gapBelow()<=END_SLACK) _stick=true;
  _lastTop=top; syncJump();
});
// Before the scroll it causes: text arriving in between would take the step back.
function goUp(top){ if(log.scrollTop>0) _stick=false; log.scrollTo({top}); syncJump(); }
log.addEventListener('wheel',e=>{
  if(e.deltaY>=0||log.scrollTop<=0) return;
  // Over a code block or a list that scrolls by itself, the chat does not move.
  for(let n=e.target;n&&n!==log;n=n.parentElement) if(n.scrollTop>0&&/auto|scroll/.test(getComputedStyle(n).overflowY)) return;
  _stick=false; syncJump();
},{passive:true});
// The same for the keys: the browser begins slowly, and Home was back at the end with the next words.
log.addEventListener('keydown',e=>{
  if(e.defaultPrevented||e.altKey||e.ctrlKey||e.metaKey||inUse(e.target,e.key===' '?CONTROLS:FIELDS)) return;
  if(e.key==='End'){ e.preventDefault(); scrollDown(true); }
  else if((['ArrowUp','PageUp','Home'].includes(e.key)||(e.key===' '&&e.shiftKey))&&log.scrollTop>0){ _stick=false; syncJump(); }
});
// Opening the thoughts or the tools of a reply is reading, not following: the end must not come
// up from below and push them out of view.
log.addEventListener('click',e=>{
  const summary=e.target.closest&&e.target.closest('summary'); if(!summary) return;
  if(!summary.parentElement.open) _stick=false;
  else setTimeout(()=>{ if(gapBelow()<=END_SLACK) _stick=true; syncJump(); });
},true);
function syncJump(){
  // The line under the header. Not every way back to the top is a scroll: emptied for a new chat, the
  // log was at its top and the line stayed across the first screen.
  $('#app').classList.toggle('scrolled',log.scrollTop>0);
  const btn=$('#jumpBtn'); if(!btn) return;
  // The first screen has no end to jump to; the button lay across its greeting.
  const away=(!_stick||_held)&&!$('#app').classList.contains('empty-chat')&&gapBelow()>END_SLACK, card=away&&openCard();
  btn.classList.toggle('hidden',!away);
  // The reply waits for an answer nobody can see from here.
  const text=card?(card.classList.contains('ask-box')?'Question for you':'Approval needed'):'Latest', label=btn.querySelector('span');
  if(label&&label.textContent!==text){ label.textContent=text; btn.classList.toggle('calls',!!card); btn.setAttribute('aria-label',card?text+', jump to it':'Jump to latest message'); }
}
let _drawing=false;      // a saved chat is being put together: measured once, at its end
// To the end of what was written: at once when asked to (true), else only if the view follows it.
function scrollDown(force){
  if(force===true){ _stick=true; dropSelection(); }
  if(_drawing) return;
  fitRoom(); moved();
  if(_stick){ if(holding()) _held=true; else moveTo(chatEnd()-log.clientHeight,force!==true); }
  syncJump();
}
// To the question that was just sent. One that waited and goes out by itself doesn't take along
// somebody who is reading further up.
function showAsked(row,waited){
  _asked=row; if(_drawing) return;
  if(!waited){ _stick=true; dropSelection(); }
  fitRoom(); moved(); if(_stick) moveTo(_askedTop,true);
  syncJump();
}
function dropSelection(){
  const s=getSelection(); _held=_pressed=false;
  if(s&&!s.isCollapsed&&s.anchorNode&&log.contains(s.anchorNode)) s.removeAllRanges();
}
// What grows after it was drawn (an image, the line under a reply, the message box taking room
// from the chat, a smaller window) used to leave the end of the reply below the edge.
const _sizes=new ResizeObserver(()=>{ fitCards(); scrollDown(); });
_sizes.observe(log);
// A chart measures its words, and until the page's font is there those of another one.
document.fonts.ready.then(()=>fitCards(true));
// Long sessions otherwise grow an unbounded DOM: a few hundred tool rows and
// code blocks visibly degrade scrolling. Trim from the top, which is the part
// already scrolled past, and leave a button there that brings it back.
const MAX_THREAD_NODES=320;
const TRIM_TO=240;
function trimThread(){
  const thread=log.querySelector('.j-thread');
  // Never while a saved chat is drawn, nor once somebody has asked for the whole one, nor away from
  // under somebody who is reading further up.
  if(_drawing||!_stick||!thread||thread._whole||thread.children.length<=MAX_THREAD_NODES) return;
  let note=thread.querySelector('.thread-trimmed');
  if(!note){
    note=document.createElement('div'); note.className='thread-trimmed'; note._rows=[];
    note.innerHTML='<button type="button" class="j-link">Show earlier messages</button>';
    note.firstChild.onclick=showEarlier;
  }
  // Down to a question: an answer alone at the top is half a conversation.
  const rows=[...thread.children].filter(el=>el!==note); let gone=rows.length-TRIM_TO;
  while(gone<rows.length-1&&!rows[gone].matches('.msg-row.user')) gone++;
  changeAbove(()=>{ rows.slice(0,gone).forEach(el=>{ el.remove(); note._rows.push(el); }); thread.prepend(note); });
}
function showEarlier(){
  const thread=log.querySelector('.j-thread'), note=thread&&thread.querySelector('.thread-trimmed'); if(!note) return;
  thread._whole=true; changeAbove(()=>{ note.replaceWith(...note._rows); fitCards(); });
}
// Rows come or go above what is in view. That stays where it is, and what the view is on its way to
// moves along. The position was read after the rows had gone, when the browser had already moved it,
// and the chat raced past from thousands of pixels above at every message sent.
function changeAbove(change){
  const last=getThread().lastElementChild, top=log.scrollTop, was=topOf(last);
  change();
  const by=topOf(last)-was; _askedTop+=by; if(_glide.to!==null) _glide.to+=by;
  fitRoom(); log.scrollTop=top+by; _lastTop=log.scrollTop; syncJump();
}
function getThread(){ let t=log.querySelector('.j-thread'); if(!t){t=document.createElement('div');t.className='j-thread';log.appendChild(t);_sizes.disconnect();_sizes.observe(log);_sizes.observe(t);} return t; }
function setEmptyMode(empty){
  const app=$('#app'), starter=$('#starterPrompts'), list=$('#starterPromptList');
  if(app) app.classList.toggle('empty-chat',empty);
  if(starter) starter.classList.toggle('hidden',!empty);
  if(!empty&&list) list.innerHTML='';
}
function clearLog(){ log.innerHTML=''; _stick=true; _asked=_glide.to=null; beside.told.clear(); setEmptyMode(false); }
// How full the model's context window is: a small ring under the composer that opens a
// breakdown. It stays for as long as the chat is open. It used to exist only while a reply
// streamed, then turned into two unlabelled numbers and vanished, so the one moment you
// would check it (before typing the next message) was the moment it was gone.
let _ctxUsage=null, _ctxSeq=0;
const CTX_PARTS=[['instructions','Instructions'],['tools','Tool definitions'],['results','Files and tool results'],['conversation','Conversation']];
// A local model's window is a power of two and Settings calls 131,072 "128K"; dividing by
// 1,000 here would call the same setting 131.1k. The parts use the same unit, so they add up.
function ctxTokens(n,limit){
  if(limit%1024) return fmtTokens(n);
  return n<1024?String(n):(n/1024).toFixed(1).replace(/\.0$/,'')+'K';
}
function ctxPercent(n,limit){
  const pct=n/limit*100;
  return n>0&&pct<1?'<1%':Math.min(100,Math.round(pct))+'%';
}
function hideContextMeter(){
  _ctxUsage=null; _ctxSeq++; closeContextPanel();
  $('#tokenStats').classList.add('hidden');
}
function showContextMeter(d){
  const used=+d.used||0, limit=+d.limit||0;
  if(!limit||!used){ hideContextMeter(); return; }
  // Any refresh still on its way is older than this reading.
  _ctxSeq++; _ctxUsage=d;
  const el=$('#tokenStats'), share=Math.min(1,used/limit), pct=ctxPercent(used,limit);
  // Only coloured once it matters; a permanently amber meter stops meaning anything.
  const level=share>=0.9?'hot':share>=0.75?'warn':'';
  $('#ctxFill').style.width=share*100+'%';
  $('#ctxText').textContent='Context '+pct;
  // Only a phone goes by this: a meter under half full is in the chat's menu there. Everywhere else
  // the number always shows; it used to wait for the pointer, and a bare bar says nothing.
  el.classList.toggle('quiet',share<0.5);
  for(const node of [el,$('#ctxPanel')]){
    node.classList.toggle('ctx-warn',level==='warn'); node.classList.toggle('ctx-hot',level==='hot');
  }
  el.setAttribute('aria-label','Context '+pct+' full. Show what is using it');
  el.classList.remove('hidden');
  renderContextPanel();
}
function renderContextPanel(){
  const d=_ctxUsage; if(!d) return;
  const parts=d.parts||{}, rows=CTX_PARTS.filter(([key])=>+parts[key]>0);
  $('#ctxTotal').textContent=ctxTokens(d.used,d.limit)+' of '+ctxTokens(d.limit,d.limit)+' tokens';
  // Past the limit the parts still have to fit the bar, so they share it by size.
  const whole=Math.max(d.limit,d.used);
  $('#ctxBar').innerHTML=rows.map(([key])=>'<span class="ctx-seg '+key+'" style="width:'+(parts[key]/whole*100).toFixed(2)+'%"></span>').join('');
  // Which of a project's files the model goes by: nothing said so, or that a long one was cut.
  const files=(d.files||[]).length?'<small>With '+esc(d.files.join(', '))+'</small>':'';
  $('#ctxRows').innerHTML=rows.map(([key,label])=>
    '<li><span class="ctx-dot '+key+'" aria-hidden="true"></span><span>'+label+(key==='instructions'?files:'')+'</span><span class="ctx-num">'+ctxTokens(parts[key],d.limit)+'</span></li>').join('')
    +'<li><span class="ctx-dot" aria-hidden="true"></span><span>Free</span><span class="ctx-num">'+ctxTokens(Math.max(0,d.limit-d.used),d.limit)+'</span></li>';
  const fixed=(+parts.instructions||0)+(+parts.tools||0);
  // Shortening only touches the chat, so when the fixed part is the problem say that instead.
  // LM Studio and its like load a model with a length that is set there, 4,096 if nobody did.
  const there=atHome(state.settings.model)&&' in the program that runs it';
  $('#ctxNote').textContent=d.fewer_tools
    ?'This model reads only '+ctxTokens(d.limit,d.limit)+' tokens at once, so Cagentic gives it '+(parts.tools?'fewer':'no')+' tools. '+(there?'To bring them back, load it with a longer context length'+there+', or choose another model.':(d.adjustable?'A longer context length or another model':'Another model')+' brings them back.')
    :fixed>=d.limit*0.5
    ?'Instructions and tools fill most of this model\u2019s context before you type. '+(there?'A longer context length'+there+', or fewer tools,':d.adjustable?'A longer context or fewer tools':'Turning off tools you don\u2019t need')+' leaves more room for the chat.'
    :(d.shorten_at?'At about '+ctxPercent(d.shorten_at,d.limit):'When the chat gets long')+', the model gets a summary of the oldest messages. You still see all of them.';
  $('#ctxLength').hidden=!d.adjustable;
}
// Asks for the meter of the open chat: after a reply, on opening a chat, and after anything
// that changes the size of the window or what is in it.
async function refreshContextMeter(){
  if(!state.settings.model||!getThread().querySelector('.msg-row')){ hideContextMeter(); return; }
  const seq=++_ctxSeq;
  let d;
  try{ d=await api(forChat('/api/context')); }catch(e){ return; }
  if(seq===_ctxSeq&&d.id===state.currentId) showContextMeter(d);
}
function closeContextPanel(restoreFocus=false){
  const panel=$('#ctxPanel'), wasOpen=!panel.classList.contains('hidden');
  panel.classList.add('hidden'); $('#tokenStats').setAttribute('aria-expanded','false');
  if(wasOpen&&restoreFocus) refocus($('#tokenStats'));
}
function toggleContextPanel(){
  const opening=$('#ctxPanel').classList.contains('hidden');
  closeModelMenu(); closeHeaderMenu(); hideCtx();
  if(!opening){ closeContextPanel(); return; }
  renderContextPanel();
  $('#ctxPanel').classList.remove('hidden'); $('#tokenStats').setAttribute('aria-expanded','true');
  $('#ctxPanel').focus();
}

function avatarHTML(){
  return '<div class="j-avatar" aria-hidden="true"><svg class="ico"><use href="#i-mark"/></svg></div>';
}
/* setOrbLabel is a no-op defined near the top of the file; compactOrb went
   with the orb it collapsed. Both are kept callable so the call sites that
   only ever drove decoration don't need touching. */
function compactOrb(){ /* no-op: the orb is gone */ }

// Dialog focus belongs inside the dialog until it closes. The gateway has no
// framework, so this small shared helper provides initial focus, trapping and
// return-to-opener behavior for every modal instead of duplicating it six times.
const _dialogReturnFocus=new WeakMap();
// The last open dialog is the top one: the confirm can stack over the model browser.
function _visibleDialog(){ const open=document.querySelectorAll('.modal:not(.hidden)'); return open[open.length-1]||null; }
function _focusableIn(el){
  // tabIndex: the tabs and radio buttons that are not chosen are reached with the arrow keys.
  // Counting them as "first" and "last" let Shift+Tab walk out of the dialog.
  // What a closed <details> hides has a place on the page all the same. Taken for the last one, it let
  // Tab walk out behind "Advanced" at the end of a settings page.
  return [...el.querySelectorAll('button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, a[href], [tabindex]')]
    .filter(node=>node.tabIndex>=0&&!node.hidden&&node.getClientRects().length&&!node.closest('details:not([open])>:not(summary)'));
}
// The ring is for finding your way with the keys. To the browser Esc is one of them, so "Models",
// opened with a click, had a thick ring around it once its window was closed again.
let _withKeys=false;
document.addEventListener('pointerdown',()=>{ _withKeys=false; if(TOUCHED) document.documentElement.classList.remove('keyed'); },true);
document.addEventListener('keydown',e=>{ if(e.key==='Tab'||e.key.startsWith('Arrow')){ _withKeys=true; if(TOUCHED) document.documentElement.classList.add('keyed'); } },true);
function refocus(el){ el.focus(_withKeys||el===input?{}:{focusVisible:false}); }
function openDialog(target, initialSelector, returnFocus){
  const modal=typeof target==='string'?$(target):target; if(!modal) return;
  hideCtx(); closeModelMenu(); closeHeaderMenu();
  _dialogReturnFocus.set(modal,returnFocus||document.activeElement);
  modal.classList.remove('hidden');
  syncSidebarUI(); moveToast();
  // At once, not a frame later: the first letters typed after Ctrl+K were lost, and Enter then
  // opened what the rest of the word found.
  const initial=initialSelector?modal.querySelector(initialSelector):null;
  (initial||_focusableIn(modal)[0]||modal).focus();
}
function closeDialog(target){
  const modal=typeof target==='string'?$(target):target; if(!modal) return;
  modal.classList.add('hidden');
  const opener=_dialogReturnFocus.get(modal); _dialogReturnFocus.delete(modal);
  syncSidebarUI(); moveToast();
  // The opener is often gone by now (a sidebar row that was re-rendered, a menu
  // item that closed), which used to leave focus on <body>. The composer is the
  // place a keyboard user most likely wants next. A question that was asked on top of
  // another dialog hands focus back into that one; it used to drop it behind both.
  const giveBack=later=>{
    const under=_visibleDialog(), el=document.activeElement;
    if(el&&el!==document.body&&el.isConnected&&!el.closest('.modal.hidden')) return;
    if(opener&&opener.isConnected&&opener.getClientRects().length&&(!under||under.contains(opener))) refocus(opener);
    else if(!later) return;
    else if(under) (_focusableIn(under)[0]||under).focus();
    else if(input&&!input.disabled) input.focus();
  };
  // To the opener at once: a list that is drawn anew before the next frame has to know who was in it.
  giveBack(); requestAnimationFrame(()=>giveBack(true));
}
document.addEventListener('keydown',e=>{
  if(e.key!=='Tab') return;
  const modal=_visibleDialog(); if(!modal) return;
  const items=_focusableIn(modal); if(!items.length){ e.preventDefault(); modal.focus(); return; }
  const first=items[0], last=items[items.length-1], outside=!modal.contains(document.activeElement);
  if(e.shiftKey&&(outside||document.activeElement===first)){ e.preventDefault(); last.focus(); }
  else if(!e.shiftKey&&(outside||document.activeElement===last)){ e.preventDefault(); first.focus(); }
});
// A click on the dimmed page closes a dialog. Selecting text in a field and letting go outside
// the card also ends as a "click" there, and closed the dialog in the middle of an edit, so only
// a press that began on the dimmed page counts.
let _pressedOn=null;
document.addEventListener('pointerdown',e=>{ _pressedOn=e.target; },true);
document.addEventListener('click',e=>{
  if(e.detail&&e.target!==_pressedOn&&e.target.matches&&e.target.matches('.modal')) e.stopPropagation();
},true);

// ---- WHAT A REPLY CARRIES FOR THE APP ----------------------------------------
// A card is written as a ```hud block (cagentic/gateway.py, _HUD_INSTRUCTIONS). A reply that was
// stopped, or a model that forgot the last fence, ends inside one.
// Models also mark the block `json`, or not at all, because that is what is in it (Muse Glimmer, Dec 2026):
// a list stood there as a line of code. What is in it says that it is a card.
const CARD_KINDS='stats|metric|list|table|image|web|alert|progress|map|bar|line|pie|actions|choices|form|checklist';
const CARD_START_RX=new RegExp('^\\s*\\{\\s*"panel"\\s*:\\s*"(?:'+CARD_KINDS+')"','i'), FENCED_RX=/(^|\n)([ \t]*)(`{3,})([^\n`]*)\n([\s\S]*?)(\n[ \t]*\3[ \t]*(?=\n|$)|$)/g;
// *arriving*: a block that may still turn out to be one isn't shown yet.
function withCards(raw,arriving){
  return String(raw||'').replace(FENCED_RX,(whole,before,indent,fence,tag,body,end)=>{
    if(fence!=='```'||!/^\s*(?:json)?\s*$/i.test(tag)) return whole;
    if(CARD_START_RX.test(body)) return before+indent+'```hud\n'+body+end;
    const so=body.replace(/\s/g,'');
    return arriving&&!end&&('{"panel":"'.startsWith(so)||/^\{"panel":"\w*$/.test(so))?before:whole;
  });
}
const HUD_RX = /```hud\s*\n?([\s\S]*?)(```|$)/g;
// What a reply carries for the app rather than for the reader: a chart's JSON, the plan, step
// markers, a tool call written out by a model without tool support. The page draws each of them
// itself. One function for the live text, the saved text and Copy: each used to strip its own
// share, so the plan was shown twice and raw JSON came back after a reload.
const DIRECTIVES_RX=/```hud\s*\n?[\s\S]*?(?:```|$)|<plan>[\s\S]*?<\/plan>|<step\s+\d+(?:\s*\/\s*\d+)?\s*>|<tool>[\s\S]*?<\/tool>/gi;
// The same while it is still being typed, from a whole opening mark down to "<pl" or "```h".
const OPEN_DIRECTIVE_RX=/(?:```hud|<plan>|<tool>|<step\s|<[\uFF5C|]tool\u2581)[\s\S]*$/i;
const STARTED_DIRECTIVE_RX=/(?:<(?:p(?:l(?:an?)?)?|t(?:o(?:ol?)?)?|s(?:t(?:ep?)?)?)?|```h(?:ud?)?)$/i;
function shownText(text,arriving){
  let t=withCards(text,arriving).replace(DIRECTIVES_RX,'');
  if(arriving) t=t.replace(OPEN_DIRECTIVE_RX,'').replace(STARTED_DIRECTIVE_RX,'').replace(/^\s*\n/,'');
  return arriving?t:t.trim();
}
// The steps of a plan that is still arriving; the gateway sends the finished list.
function planSteps(text){
  const m=/<plan>([\s\S]*?)(?:<\/plan>|$)/i.exec(text||''); if(!m) return [];
  return m[1].split('\n').map(l=>l.trim().replace(/^(?:[-*\u2022]|\d+[.)])\s*/,'')).filter(l=>l&&!/^<\/?\w*$/.test(l));
}
// JSON the way small models write it: a comma too many, a bracket too few, a comment, a name without
// quotes, Python's True. One such slip and the person got the whole block to read instead of a chart.
function looseJson(text){
  try{ return JSON.parse(text); }catch(e){}
  const word={true:'true',false:'false'}, open=[]; let out='', many=false, m;
  const part=/"((?:[^"\\]|\\[\s\S])*)"|'((?:[^'\\]|\\[\s\S])*)'|\/\/[^\n]*|\/\*[\s\S]*?\*\/|[{}[\]]|-?\d[\d.eE+-]*(?![\w%])|[^\s,:{}[\]"']+|[,:]/g;
  while((m=part.exec(text))!==null){
    const t=m[0], said=m[1]??m[2];
    if(said!==undefined) out+='"'+said.replace(/\\'/g,"'").replace(m[2]===undefined?/$^/:/"/g,'\\"').replace(/\n/g,'\\n').replace(/\t/g,'\\t')+'"';
    else if(/^\/[/*]/.test(t)) continue;
    else if(t==='{'||t==='['){ if(!open.length&&/},?$/.test(out)){ many=true; out=out.replace(/,?$/,','); } open.push(t==='{'?'}':']'); out+=t; }
    else if(t==='}'||t===']'){
      out=out.replace(/,$/,''); if(!open.includes(t)) return null;
      let end; do out+=end=open.pop(); while(end!==t);
    }
    else if(/^[,:]$/.test(t)||/^-?\d+(?:\.\d+)?$/.test(t)) out+=t;
    else out+=/^(?:none|null|nan|undefined)$/i.test(t)?'null':word[t.toLowerCase()]||JSON.stringify(t);
  }
  out=out.replace(/[,:]$/,'')+open.reverse().join('');
  try{ return JSON.parse(many?'['+out+']':out); }catch(e){ return null; }
}
// ---- REASONING --------------------------------------------------------------
/* The gateway sends a model's reasoning in its own events, never inside the
   answer (cagentic/reasoning.py says why), so this only has to draw it. Each
   reply has at most one block, at the top of its content and above the tools,
   the way the other assistants show it. Later steps of the same reply (think,
   use a tool, think again) add to that block and to its time. */
function thinkBoxOf(row){ return row.querySelector(':scope > .assistant-content > .think-box'); }
/* Thoughts somebody opened are open when they come back to the chat, also after a reload in the middle
   of the reply. Only a press counts: what the search opens, it closes again. Kept on this device, by
   the message that was answered; a helper's late report is a row of its own under the same one. */
const OPEN_THOUGHTS_KEY='cagentic_open_thoughts';
function _openThoughts(){
  try{ const kept=JSON.parse(localStorage.getItem(OPEN_THOUGHTS_KEY)||'[]'); return Array.isArray(kept)?kept:[]; }catch(e){ return []; }
}
function thoughtsOf(row){
  let at=0, el=row.previousElementSibling;
  for(;el&&!el.matches('.msg-row.user');el=el.previousElementSibling) if(el.matches('.msg-row.assistant')) at++;
  return el&&el._id?el._id+(at?'+'+at:''):'';
}
function keepThoughts(row,open){
  const key=thoughtsOf(row); if(!key) return;
  const kept=_openThoughts().filter(k=>k!==key); if(open) kept.push(key);
  try{ localStorage.setItem(OPEN_THOUGHTS_KEY,JSON.stringify(kept.slice(-300))); }catch(e){}
}
function rowThinkBox(row){
  const content=row&&row.querySelector('.assistant-content'); if(!content) return null;
  let box=thinkBoxOf(row);
  if(!box){
    box=document.createElement('details'); box.className='think-box';
    box.innerHTML='<summary><svg class="ico sm think-disclosure" aria-hidden="true"><use href="#i-chevron-right"/></svg><span class="think-label">Thought process</span></summary><div class="think-body md-small"></div>';
    box._said=''; box._ms=0; box._from=0; box._ended=0; box.open=_openThoughts().includes(thoughtsOf(row));
    // Opened while it thinks, it shows what it is at. Later it is read from the start.
    box.firstElementChild.addEventListener('click',()=>{
      keepThoughts(row,!box.open);
      if(box.open) return;
      paintThoughts(box);
      requestAnimationFrame(()=>{ const body=box.lastElementChild; body.scrollTop=box._from?body.scrollHeight:0; });
    });
    content.insertBefore(box,content.firstChild);
  }
  return box;
}
// When the event being drawn happened. A reply that is joined halfway arrives all at once, and its
// model thought for as long as it did all the same.
let _eventAt=0;
function clock(){ return _eventAt||Date.now(); }
function fmtSeconds(ms){
  const s=Math.max(1,Math.round(ms/1000));
  return s<60?s+'s':Math.floor(s/60)+'m'+(s%60?' '+(s%60)+'s':'');
}
function labelThinkBox(box){
  const running=box._from>0, ms=box._ms+(running&&box.classList.contains('live')?Date.now()-box._from:0);
  const text=running&&box.classList.contains('live')?'Thinking'+(ms>=1000?' '+fmtSeconds(ms):''):(ms>0?'Thought for '+fmtSeconds(ms):'Thought process');
  const label=box.querySelector('.think-label');
  if(label.textContent!==text) label.textContent=text;
}
/* Drawn the way an answer is. Most models think in headings, lists and bold words, and all of it
   stood there as "1.  **Analyze the Request:**", with its marks. */
function paintThoughts(box){
  clearTimeout(box._paint); box._paint=0;
  const body=box.lastElementChild, done=!box._from, follow=box.open&&body.scrollHeight-body.scrollTop-body.clientHeight<24;
  paintBlocks(body,mdBlocks(cutOff(box._said),!done));
  if(follow) body.scrollTop=body.scrollHeight;
}
function addThinking(row,text,ms){
  const box=text?rowThinkBox(row):null; if(!box) return null;
  box._said+=text; box._ms+=ms||0; labelThinkBox(box);
  // Nobody reads along in a closed one: it is drawn when it opens and when the model is done.
  if(!box._from) paintThoughts(box);
  else if(box.open&&!box._paint) box._paint=setTimeout(()=>paintThoughts(box),LIVE_PAINT_MS);
  return box;
}
function liveThinking(d){
  let text=d.text||'';
  const old=live.row&&thinkBoxOf(live.row), more=!!(old&&(old._from||old===live.paused||d.reclaim));
  // Each step's thoughts are a paragraph of their own, without the blank lines models wrap
  // them in: those were on screen while it streamed and gone in the saved chat.
  if(!more) text=text.replace(/^\s+/,'');
  if(!text) return;
  if(!more&&old&&old._said) text='\n\n'+text;
  const row=ensureLiveAssistant(), box=rowThinkBox(row);
  if(!more&&!live.stepThoughts) live.stepThoughts={length:box._said.length,ms:box._ms};
  if(d.reclaim){
    // What this step had shown as its answer was still the model thinking, and so was the
    // time it took.
    dropLiveBody();
    if(box._ended) box._ms+=clock()-box._ended;
  }
  if(d.delta&&!box._from){
    box._from=clock(); live.thinkBox=box;
    // Below it there may be steps and text by now. Then the line at the end says that it thinks.
    if(!partsBelow(box)){ box.classList.add('live'); clearThinking(); }
    else showStatus('thinking');
  }
  addThinking(row,text,d.ms); box._last=clock(); quietSoon();
}
function partsBelow(box){ return [...box.parentElement.children].slice([...box.parentElement.children].indexOf(box)+1).some(el=>!el.matches('.thinking-row,.msg-actions')); }
function finishThinking(goesOn){
  const box=live.thinkBox; live.thinkBox=null; if(!box||!box._from) return;
  const now=clock(); box._ended=callsAreSilent()&&now-box._last>QUIET_MS?box._last:now;
  box._ms+=Math.max(1,box._ended-box._from); box._from=0;
  if(!goesOn) box._said=box._said.trimEnd();
  paintThoughts(box);
  box.classList.remove('live'); labelThinkBox(box);
}
// The plan of a reply, above the text it came with. One per reply, like the gateway's: a model
// that repeats it in every step does not get a second box.
function addPlanBlock(steps,done){
  if(live.planned||!steps||!steps.length) return;
  let box=live.planBox;
  if(!box){
    box=live.planBox=document.createElement('div'); box.className='plan-box';
    box.innerHTML='<div class="ph">Plan</div><ol></ol>';
    ensureLiveAssistant();
    if(live.body) live.body.before(box); else addPart(box);
  }
  const html=steps.map(s=>'<li>'+_inline(esc(_lines(s).join(' ')))+'</li>').join('');
  if(box._html!==html) box.lastElementChild.innerHTML=box._html=html;
  live.planned=done===true;
}

// ---- CARDS IN A REPLY --------------------------------------------------------
/* What a model draws (a chart, a table, the weather) and what it asks with (buttons, a form, a list to
   tick off) stand in the reply, at the place where the model put them and as wide as its text. A chart
   used to open a panel beside the chat: every line of the text broke anew for it, and a button had to
   say which answer it came from. */

// The blocks of a reply: its text, and each card where it was written. A mark stands in for a card
// while the text is read, so that a list, and the sources at the end, go on past it. *cut*: it ended in
// the middle.
function replyBlocks(raw,arriving,cut){
  const found=[], text=withCards(raw,arriving).replace(HUD_RX,(whole,body,end)=>arriving&&!end?whole:'\n\n\uE000'+(found.push([body.trim(),!end])-1)+'\uE001\n\n');
  const said=shownText(text,arriving);
  return mdBlocks(cut?cutOff(said):completeStreamingMarkdown(said,!arriving),arriving).map(b=>{
    const m=/^<p>\uE000(\d+)\uE001<\/p>$/.exec(b), card=m&&found[m[1]];
    return card?'<div class="card-slot" data-raw="'+esc(card[0])+'"'+(card[1]?' data-half="1"':'')+'></div>':b;
  });
}
// Each is made once. When the text above one is drawn again, it goes back to its place with what was
// typed into it.
function fillCards(body){
  const made=body._cards=body._cards||new Map();
  const empty=body.querySelectorAll('.card-slot:empty');
  empty.forEach(slot=>{
    const raw=slot.dataset.raw; if(!made.has(raw)) made.set(raw,cardsOf(raw,!!slot.dataset.half));
    slot.append(...made.get(raw).filter(card=>!card.isConnected&&!drawnBefore(card)));
  });
  if(empty.length) fitCards();
}
// A model asks for one thing twice, with the tool and once more in its text.
const drawnBefore=card=>[...ensureLiveAssistant().querySelectorAll('.pn-card')].some(c=>c!==card&&c._says===card._says);
// Of a block that ends in the middle only what is whole counts: the last number may be half of one.
function cardsOf(raw,half){
  let obj=null; if(half){ try{ obj=JSON.parse(raw); }catch(e){ return []; } } else obj=looseJson(raw);
  // Two in one block, as a list or one below the other.
  const all=Array.isArray(obj)?obj:_isMap(obj)?_list(obj.panels):[], several=all.length>0&&all.every(o=>_isMap(o)&&(o.panel||o.type));
  return (several?all:[obj]).flatMap((p,i)=>{
    if(_isMap(p)&&panelKind(p)==='clear') return [];   // up to 0.7.0 this emptied the panel
    return drawnOr(null,()=>_isMap(p)&&(buildInteractive(p,several?raw+'#'+i:raw)||buildCard(p)))
      ||(half?[]:cardAsSent(_isMap(p)&&p.title,several?JSON.stringify(p,null,2):raw));
  });
}
// What can't be drawn says so, with what was sent. It was a block of code without a word, or nothing.
function drawnOr(other,build){ try{ return build()||other; }catch(e){ console.warn('A card could not be drawn:',e); return other; } }
function cardAsSent(title,raw){
  const card=cardFrame('sent',asText(title),'','<p class="pn-note">This card couldn\u2019t be drawn. Here is what the model sent.</p>'+_codeBlockHTML('json',raw));
  card._says='sent\n'+raw; return card;
}
// The same by the other way to ask, the tool show_widget.
function renderWidget(d){
  const data=_isMap(d.data)?d.data:{}, p={...data,panel:safeWord(d.type),title:d.title||data.title,heading:data.title};
  const card=drawnOr(null,()=>buildCard(p))||cardAsSent(p.title,JSON.stringify(data,null,2)); if(drawnBefore(card)) return;
  // Like the text around it, so that it is as wide as that and copied with it.
  const body=document.createElement('div'); body.className='msg-body'; body.innerHTML='<div class="card-slot"></div>'; body.firstChild.append(card);
  addPart(body).closest('.msg-row').classList.remove('tool-only'); fitCards();
}
// What the cards of a reply say, to paste: a line for each row and a tab between its cells, so that a
// table is one again in a spreadsheet.
function cardText(card){
  return [...card.querySelectorAll('.pn-body :is(tr,li,[data-r])')].map(r=>{
    const whole=[...r.childNodes].some(n=>n.nodeType===3&&n.nodeValue.trim())||!r.children.length;
    const said=[...(r.cells||(whole?[r]:r.children))].map(c=>(c.innerText||c.textContent).trim().replace(/\s*\n\s*|\u00a0/g,' '));
    return (r.cells?said:said.filter(Boolean)).join('\t');
  }).join('\n').trim();
}
// The same for a document. A chart is drawn, and other cards have no table on the page.
function cardTable(card){
  const own=card.querySelector('.pn-body > ul, .pn-scroll > table, .pn-plot:first-child + table');
  const table=own?own.cloneNode(true):document.createElement('table'); table.className='';
  if(!own) table.innerHTML=cardText(card).split('\n').map(r=>'<tr>'+r.split('\t').map(c=>'<td>'+esc(c)+'</td>').join('')+'</tr>').join('');
  return table;
}
const slotText=slot=>slot?[...slot.children].map(c=>c.matches('.pn-card')?[c.querySelector('.pn-head')?.textContent,cardText(c)].filter(Boolean).join('\n'):c.innerText.trim()).join('\n\n'):'';
// ---- INTERACTIVE WIDGETS ----------------------------------------------------
function _sendFromWidget(text){
  text=(text||'').trim();
  if(!text) return;
  if(state.busy){ enqueue({message:text,presentation:{displayText:text,attachments:[]}}); return; }
  if(log.querySelector('.j-empty')) clearLog();
  send(text);
}
function _markUsed(wrap,activeEl){
  wrap.classList.add('ix-used');
  if(activeEl) activeEl.classList.add('ix-active');
  wrap.querySelectorAll('button,input,select').forEach(el=>{ el.disabled=true; });
}
// What was ticked off in a list and which cards were closed. Both were as before as soon as the chat
// was opened again. The oldest go first.
const _KEPT_KEY='cagentic_panels';
function panelKept(raw,value){
  let kept={}, key=5381; try{ kept=JSON.parse(localStorage.getItem(_KEPT_KEY))||{}; }catch(e){}
  for(const c of raw) key=(key*33^c.codePointAt(0))>>>0;
  key=state.currentId+':'+key.toString(36);
  if(value===undefined) return kept[key];
  delete kept[key]; if(value) kept[key]=value;
  Object.keys(kept).slice(0,-300).forEach(k=>delete kept[k]);
  try{ localStorage.setItem(_KEPT_KEY,JSON.stringify(kept)); }catch(e){}
}
/* Whether a question was answered is read from what was sent after it, live and in a chat opened
   again. There, all its buttons could be pressed once more. The newest question comes first: two
   can offer the same "Yes". */
function syncAnswered(){
  const sent=[...getThread().querySelectorAll('.msg-row.user')], taken=new Set();
  [...getThread().querySelectorAll('.ix-panel')].reverse().forEach(panel=>{
    if(!panel._answered) return;
    const after=sent.filter(r=>panel.compareDocumentPosition(r)&Node.DOCUMENT_POSITION_FOLLOWING);
    let el=null; const row=after.find((r,i)=>!taken.has(r)&&(el=panel._answered(String(r._rawMessage||'').trim(),i===0)));
    if(!row&&panel._waiting) return; // pressed, and its message waits for the reply being written
    taken.add(row); panel._waiting=false;
    panel.classList.remove('ix-used'); panel.querySelectorAll('.ix-active').forEach(b=>b.classList.remove('ix-active'));
    panel.querySelectorAll('button,input,select').forEach(b=>{ b.disabled=false; });
    if(row) _markUsed(panel,el);
  });
}
let _interactiveFieldSeq=0;
const _FIELD_TYPES=/^(?:date|time|datetime-local|month|week|number|email|tel|url)$/;
function buildInteractive(p,raw){
  p=_unpacked(p); const type=panelKind(p), wrap=document.createElement('div'); wrap.className='ix-panel ix-'+type;
  const named=o=>asText(_isMap(o)?_pick(o,'label','text','title','name','value','prompt'):o);
  const put=(title,inner)=>{ wrap.innerHTML=(title?'<div class="ix-title">'+esc(title)+'</div>':'')+inner; };
  const say=(text,el)=>{ wrap._waiting=true; _markUsed(wrap,el); _sendFromWidget(text); };
  let title=asText(p.title);
  if(type==='actions'||type==='choices'){
    const given=_list(_pick(p,'buttons','options','choices','actions','items')); if(!given.length) return null;
    let lead=type==='choices'?asText(p.prompt):'';
    // "Which one?" is the question, not the start of the answer.
    if(/\?\s*$/.test(lead)){ title=title||lead; lead=''; } else if(lead&&!/\s$/.test(lead)) lead+=' ';
    const says=given.map(o=>asText(_isMap(o)&&_pick(o,'prompt','send','message')||lead+named(o)).trim());
    put(title,type==='actions'?'<div class="ix-actions-row">'+given.map(o=>'<button class="ix-btn" type="button">'+esc(named(o))+'</button>').join('')+'</div>'
      :'<div class="ix-choices-list">'+given.map(o=>'<button class="ix-choice" type="button"><span class="ix-choice-mark"><svg class="ico sm" aria-hidden="true"><use href="#i-chevron-right"/></svg></span>'+esc(named(o))+'</button>').join('')+'</div>');
    const buttons=[...wrap.querySelectorAll('button')];
    buttons.forEach((b,i)=>{ b.onclick=()=>say(says[i],b); });
    wrap._answered=text=>buttons[says.indexOf(text)];
  } else if(type==='form'){
    const fields=_list(_pick(p,'fields','inputs','items')).map((f,i)=>({...(_isMap(f)?f:{}),label:named(_isMap(f)?{...f,prompt:undefined}:f),name:asText(_isMap(f)&&f.name||(_isMap(f)?'field'+i:f))}));
    if(!fields.length) return null;
    let template=asText(p.submit||p.prompt), button=p.button; const hole=/\{\s*([^{}]+?)\s*\}/g;
    // Without a place for the answers they went out as bare words, or not at all.
    if(template.search(hole)<0){ button=button||template; template=fields.length>1?fields.map((f,i)=>(f.label||f.name)+': {'+i+'}').join('\n'):'{0}'; }
    const at=key=>{ const i=fields.findIndex(f=>[f.name,f.label].some(n=>n.toLowerCase()===key.toLowerCase())); return i<0&&/^\d+$/.test(key)?+key:i; };
    const id='ix-form-'+(++_interactiveFieldSeq)+'-';
    put(title,'<div class="ix-form-fields">'+fields.map((f,i)=>{
      const options=_list(f.options||f.choices).map(o=>asText(_isMap(o)?_pick(o,'label','value','name'):o)), about='id="'+id+i+'" class="ix-input"'+(f.label?'':' aria-label="'+esc(f.placeholder||f.name)+'"');
      return '<div class="ix-field">'+(f.label?'<label class="ix-flabel" for="'+id+i+'">'+esc(f.label)+'</label>':'')+(options.length?'<select '+about+'>'+options.map(o=>'<option'+(o===asText(f.value)?' selected':'')+'>'+esc(o)+'</option>').join('')+'</select>'
        :'<input '+about+' type="'+(_FIELD_TYPES.test(f.type)?f.type:'text')+'" placeholder="'+esc(f.placeholder||'')+'" value="'+esc(f.value||'')+'"/>')+'</div>';
    }).join('')+'</div><button class="ix-submit" type="button">'+esc(button||'Send')+'</button>');
    const inputs=[...wrap.querySelectorAll('.ix-input')], done=wrap.querySelector('.ix-submit'), asked=[...template.matchAll(hole)].map(m=>at(m[1])).filter(i=>inputs[i]);
    const submit=()=>{
      // "What's the weather in ?" was sent when nothing had been typed.
      const empty=inputs.find((el,i)=>asked.includes(i)&&!el.value.trim()&&fields[i].required!==false&&!fields[i].optional);
      if(empty){ empty.focus(); return; }
      say(template.replace(hole,(m,key)=>inputs[at(key)]?inputs[at(key)].value.trim():m),done);
    };
    done.onclick=submit;
    inputs.forEach(el=>el.addEventListener('keydown',e=>{ if(e.key==='Enter'&&!e.isComposing){ e.preventDefault(); submit(); } }));
    const words=template.split(hole).filter((_,i)=>i%2===0), form=new RegExp('^'+words.map(w=>w.trim().replace(/[.*+?^${}()|[\]\\]/g,'\\$&')).join('\\s*([\\s\\S]*?)\\s*')+'$');
    wrap._answered=(text,next)=>{
      const m=(next||words.join('').trim().length>3)&&form.exec(text); if(!m) return null;
      asked.forEach((i,k)=>{ inputs[i].value=m[k+1]; }); return done;
    };
  } else if(type==='checklist'){
    const items=_list(_pick(p,'items','steps','tasks','list','options')); if(!items.length) return null;
    const ticked=panelKept(raw)||items.map((it,i)=>_isMap(it)&&(it.done??it.checked??it.completed)===true?i:-1);
    put(title,'<div class="ix-checklist-list">'+items.map((it,i)=>{ const on=ticked.includes(i);
      return '<label class="ix-check'+(on?' checked':'')+'"><input type="checkbox"'+(on?' checked':'')+'/><span class="ix-box"></span><span class="ix-clabel">'+esc(named(it))+'</span></label>';
    }).join('')+'</div>');
    const boxes=[...wrap.querySelectorAll('input')];
    boxes.forEach(box=>box.addEventListener('change',()=>{ box.closest('.ix-check').classList.toggle('checked',box.checked); panelKept(raw,boxes.flatMap((b,i)=>b.checked?[i]:[])); }));
  } else return null;
  return wrap;
}

// ---- PANELS: WHAT A MODEL PUT IN THEM ----------------------------------------
/* What a model is told to write (cagentic/gateway.py, _HUD_INSTRUCTIONS; tools.py, _WIDGET_SHAPES)
   and what it writes are two things: a chart comes the way Chart.js takes it, the rows of a table as
   records, "75%" where 75 belongs. All of that was an empty card, or one that said 0. So each kind is
   read in the ways it is written. What stands beside a bar is the model's own text and not our
   reading of it, and nothing is on a card that the model didn't put there: it said "NYSE" and
   "● OPEN" for every share, by the length of its name and the clock of this computer. */
const _isMap=o=>!!o&&typeof o==='object'&&!Array.isArray(o);
const _list=v=>Array.isArray(v)?v:[];
const _pick=(o,...keys)=>{ if(_isMap(o)) for(const k of keys) if(o[k]!==undefined&&o[k]!==null&&o[k]!=='') return o[k]; };
const _words=v=>_inline(esc(asText(v)));
const _KINDS={column:'bar',columns:'bar',bars:'bar',barchart:'bar',columnchart:'bar',histogram:'bar',area:'line',lines:'line',linechart:'line',areachart:'line',donut:'pie',doughnut:'pie',piechart:'pie',donutchart:'pie',doughnutchart:'pie',
  kpi:'metric',gauge:'metric',number:'metric',stat:'stats',stock:'stocks',share:'stocks',shares:'stocks',agenda:'calendar',schedule:'calendar',events:'calendar',links:'web',search:'web',location:'map',notice:'alert',warning:'alert',
  buttons:'actions',options:'choices',choice:'choices',input:'form',todo:'checklist',todos:'checklist'};
function panelKind(p){
  let k=safeWord(p.panel||p.type); if(k==='chart'||k==='graph') k=safeWord(p.chart_type||p.chartType||p.kind||(p.panel&&p.type));
  k=k.replace(/_/g,''); if(Object.hasOwn(_KINDS,k)) return _KINDS[k];
  // Without a kind, what was sent says it.
  return k||(_pick(p,'labels','datasets')?'bar':_pick(p,'rows','columns')?'table':_pick(p,'buttons')?'actions':_pick(p,'options')?'choices':_pick(p,'fields')?'form':_list(p.items).length?'list':'');
}
// A number the way a person reads it. A year or a count under 10,000 stays as it is.
const _places=n=>Math.abs(n)>=1?2:Math.min(12,2-Math.floor(Math.log10(Math.abs(n)||1)));
function shownNumber(n,places=_places(n)){
  return n.toLocaleString('en-US',{maximumFractionDigits:places,useGrouping:Math.abs(n)>=1e4||!Number.isInteger(n)});
}
const shownValue=v=>typeof v==='number'?shownNumber(v):v===true?'\u2713':v===false?'\u2717':asText(v).trim();
const _short=n=>new Intl.NumberFormat('en-US',{notation:'compact',maximumFractionDigits:2}).format(n);
const _known=v=>isFinite(asNumber(v,NaN));

// The data may stand in a field of its own, the way the tool show_widget has it.
const _unpacked=p=>_isMap(p.data)?{...p.data,...p,title:p.title||p.data.title}:p;  // an empty title says nothing
// What is counted. A currency and a per cent sign stand at every number, any other unit ("kg",
// "steps") once, beside the title.
const _SIGNS={eur:'\u20ac',euro:'\u20ac',euros:'\u20ac',usd:'$',dollar:'$',dollars:'$',gbp:'\u00a3',try:'\u20ba',tl:'\u20ba',lira:'\u20ba',jpy:'\u00a5',inr:'\u20b9',percent:'%',pct:'%'}, _SIGN=/^[$\u20ac\u00a3\u00a5\u20ba\u20b9\u20a9%]$/;
const _UNIT=/^(?:[$\u20ac\u00a3\u00a5\u20ba\u20b9\u20a9%]|eur|euros?|usd|dollars?|gbp|try|tl|lira|jpy|inr|percent|pct|\u00b0\s?[cf]?|celsius|fahrenheit|[km\u00b5]?g|t|lbs?|oz|[kcm]?m|mi(?:les)?|ft|k?m\/h|mph|m\/s|k?m\u00b2|[mc]?l|h|hrs?|hours?|mins?|minutes?|s|secs?|seconds?|ms|days?|[kmgt]?i?b(?:ytes?|its?)?(?:\/s)?|m?ah|[km]?wh?|[kmg]?hz|k?cal|kj|bpm|db|hpa|mbar|ppm|px|fps|steps|points|pts|tokens?(?:\/s)?|people|users|visitors)$/i;
function _counted(p,sets){
  let title=asText(p.title), unit=asText(_pick(p,'unit','units','currency','y_unit')).trim(), strip=false;
  const sign=u=>_SIGNS[u.toLowerCase()]||u, own=sets.flatMap(s=>s.values).filter(_known), texts=own.map(v=>asText(v).trim());
  // Small models put it in brackets behind the title, or give it as the name of the only line.
  const last=/^(.*\S)\s*[([]([^()[\]]{1,14})[)\]]$/.exec(title); if(last&&(unit?sign(last[2])===sign(unit):_UNIT.test(last[2]))){ title=last[1]; unit=last[2]; }
  if(!unit&&sets.length===1&&_UNIT.test(sets[0].name)){ unit=sets[0].name; sets[0].name=''; }
  // "80.2 kg", "79.9 kg": the same word behind every number is said once as well.
  const tails=new Set(texts.map(t=>(/\d\s*([^\d\s.,][^\d]*)$/.exec(t)||[])[1]||'')), heads=new Set(texts.map(t=>(/^-?([$\u20ac\u00a3\u00a5\u20ba\u20b9])/.exec(t)||[])[1]||''));
  if(!unit&&tails.size===1&&_UNIT.test([...tails][0])){ unit=[...tails][0]; strip=!_SIGN.test(sign(unit)); }
  const before=!unit&&heads.size===1&&[...heads][0]; unit=before||sign(unit);
  const every=_SIGN.test(unit)?unit:'', bare=t=>/^-?\d+(?:\.\d+)?$/.test(t), cents=every&&every!=='%'&&texts.some(t=>bare(t)&&+t%1)?2:0;
  const dress=t=>!every?t:every==='%'?t+'%':every==='\u20ac'&&!before?t+' \u20ac':t.replace(/^-?/,m=>m+every);
  // The model's own words for a number, and separators for one that came bare.
  const said=v=>{ const t=shownValue(v), n=typeof v==='number'?v:bare(t)?+t:NaN;
    return isFinite(n)?dress(n.toLocaleString('en-US',{minimumFractionDigits:cents,maximumFractionDigits:cents||_places(n)})):strip?t.replace(/\s*[^\d\s.,][^\d]*$/,''):t; };
  const word=every||unit.length>14?'':unit.replace(/^\u00b0?\s?(c|f)(?:elsius|ahrenheit)?$/i,(m,c)=>'\u00b0'+c.toUpperCase());
  return {title,said,dress,unit:title.toLowerCase().split(/[^\p{L}\p{N}\u00b0%/]+/u).includes(word.toLowerCase())?'':word};
}
// The names and the numbers of a chart. A value that is no number ("n/a") keeps its place and its
// text, and nothing is drawn for it.
const _NAMES=['label','name','category','x','title','key','day','date','month','year'];
const _VALUES=['value','values','data','y'];
function chartData(p){
  // {"data":{"data":{...}}}
  for(let deep=0;deep<3&&_isMap(p.data)&&_pick(p.data,'labels','datasets','series','values','items','data');deep++) p={...p,data:undefined,...p.data};
  let names=_list(_pick(p,'labels','categories','x','names')), sets=null;
  for(const v of ['datasets','series','items','data','values','points','bars','slices','segments','rows','y'].map(k=>p[k])){
    if(_isMap(v)&&Object.values(v).some(_known)){ names=Object.keys(v); sets=[{values:Object.values(v)}]; }
    else if(!_list(v).length) continue;
    else if(v.every(o=>Array.isArray(_pick(o,..._VALUES,'points')))){
      sets=v.map(o=>({name:_pick(o,'label','name','title'),values:_pick(o,..._VALUES,'points'),color:o.color}));
      if(!names.length) names=_list(v[0].labels);   // [{"labels":[],"values":[]}]
    }
    else if(v.every(_isMap)){
      const first=v[0], has=Object.keys(first), one=_VALUES.find(k=>k in first);
      const name=_NAMES.find(k=>k in first)||has.find(k=>k!==one&&!_known(first[k]))||has.find(k=>k!==one&&has.length>1&&(typeof first[k]==='string'||(first[k]>=1900&&first[k]<=2100)));
      const keys=one?[one]:has.filter(k=>k!==name&&!_NAMES.includes(k)&&v.some(o=>_known(o[k])));
      if(!keys.length) continue;
      if(name) names=v.map(o=>o[name]);
      sets=keys.map(k=>({name:one?undefined:k,values:v.map(o=>o[k])}));
    }
    else if(v.every(Array.isArray)&&v[0].length>1){
      const head=_list(_pick(p,'columns','headers'));
      if(names.length===v[0].length&&_known(v[0][0])) sets=v.map(values=>({values}));
      else { names=v.map(r=>r[0]); sets=v[0].slice(1).map((_,i)=>({name:head[i+1],values:v.map(r=>r[i+1])})); }
    }
    else if(v.some(_known)) sets=[{name:p.label,values:v}];
    if(sets) break;
  }
  // Points: {"x":"Mon","y":3}
  (sets||[]).forEach(s=>{ if(!s.values.length||!s.values.every(_isMap)) return; if(!names.length) names=s.values.map(o=>_pick(o,..._NAMES)); s.values=s.values.map(o=>_pick(o,'y',..._VALUES)); });
  sets=(sets||[]).filter(s=>s.values.some(_known));
  if(!sets.length) throw new Error('no numbers in this chart');
  sets.forEach(s=>{ s.name=asText(s.name); const own=safeColor(s.color||(sets.length===1?p.color:''),''); s.css=own&&'--shade:'+own+';'; });
  const {title,unit,said,dress}=_counted(p,sets), all=Array.from({length:Math.max(names.length,...sets.map(s=>s.values.length))},(_,i)=>i);
  const long=all.map(i=>names.length?asText(names[i]):String(i+1));
  return {title,unit,dress,long,names:_shortDates(long),sets:sets.map(({name,css,values})=>({name,css,n:all.map(k=>asNumber(values[k],NaN)),text:all.map(k=>said(values[k]))}))};
}
// 2026-12-01 under a chart is twice as wide as "Dec 1" and slower to read.
function _shortDates(names){
  const days=names.map(_dayOf); if(!days.length||days.some(d=>!d)) return names;
  const years=days.some(d=>d.getFullYear()!==days[0].getFullYear());
  return days.map(d=>d.toLocaleDateString(UI_LANG,{month:'short',day:'numeric',...(years?{year:'2-digit'}:{})}));
}
// Months, days, years and ranges have an order, and time runs from left to right: they stand side by
// side. Everything else is a list of names, and reads better as rows.
let _calendar=null;
function inOrder(names){
  if(!_calendar){
    _calendar=new Set(['q','week','day','month','year','hour','kw','woche','tag','am','pm','h','uhr','sept','tues','thur','thurs']);
    const says=(lang,date,how)=>{ try{ _calendar.add(date.toLocaleDateString(lang,how).toLowerCase().replace(/\.$/,'')); }catch(e){} };
    for(const lang of new Set([...(navigator.languages||[]),'en','de','fr','es','it','nl','tr','pt','pl'])) for(const size of ['short','long']) for(let i=0;i<12;i++){
      says(lang,new Date(2024,i,1),{month:size}); if(i<7) says(lang,new Date(2024,0,i+1),{weekday:size});
    }
  }
  return names.length>1&&names.every(name=>{
    const t=name.toLowerCase().trim(), words=t.replace(/[\d.,'\u2019:/+-]+/g,' ').trim();
    return /^[<>\u2264\u2265~]?\s*\d[\d.,:/\s\u2013-]*(?:\+|h|am|pm|%)?$/.test(t)||!!words&&words.split(/\s+/).every(w=>_calendar.has(w));
  });
}

// ---- THE LOOK OF A CARD ------------------------------------------------------
/* One frame for all of them, in the black and white of the app. Four greys tell the parts of a chart
   apart (--chart-1 to --chart-4). Green and red are kept for a price that went up or down. */
const _CARD_NAMES={bar:'Chart',line:'Chart',pie:'Chart',web:'Links',image:'Picture',metric:'Number',stats:'Numbers',alert:'Notice',stocks:'Share price',crypto:'Price'};
function cardFrame(kind,title,aside,inner){
  const card=document.createElement('figure'); card.className='pn-card'; card.dataset.kind=kind;
  card.setAttribute('aria-label',title||_CARD_NAMES[kind]||kind.charAt(0).toUpperCase()+kind.slice(1));
  card.innerHTML=(title||aside?'<figcaption class="pn-head">'+esc(title)+(aside?'<span>'+esc(aside)+'</span>':'')+'</figcaption>':'')+'<div class="pn-body">'+inner+'</div>';
  return card;
}
let _plots=[];
function buildCard(p){
  p=_unpacked(p); const kind=panelKind(p); _plots=[];
  let made=cardOf(p,kind); if(!made) return null; if(typeof made==='string') made={html:made};
  const title=made.title??asText(p.title), card=cardFrame(kind,title,made.unit?(title?', ':'')+made.unit:made.aside,made.html), drawn=_plots;
  card.querySelectorAll('.pn-plot').forEach((plot,i)=>{ plot._draw=drawn[i]; });
  const said=cardText(card); card._says=kind+'\n'+title+'\n'+said;
  if(said){
    card.insertAdjacentHTML('beforeend','<button class="pn-copy" type="button" title="Copy" aria-label="Copy'+(title?': '+esc(title):'')+'"><svg class="ico sm" aria-hidden="true"><use href="#i-copy"/></svg><span class="sr-only">Copy</span></button>');
    _wireCopy(card.lastChild,()=>cardText(card),()=>cleanHTML(cardTable(card)));
  }
  return card;
}
function cardOf(p,kind){
  switch(kind){
    case 'bar': case 'line': case 'pie': return chartCard(p,kind);
    case 'table': { const {head,rows}=tableData(p); return tableOf(head,rows); }
    case 'stats': return statsCard(p);
    case 'metric': return metricCard(p);
    case 'progress': return progressCard(p);
    case 'alert': return alertCard(p);
    case 'web': return webCard(p);
    case 'map': return mapCard(p);
    case 'weather': return weatherCard(p);
    case 'stocks': case 'crypto': return marketCard(p,kind==='crypto');
    case 'sports': return sportsCard(p);
    case 'calendar': return calendarCard(p);
    case 'list': { const items=_list(_pick(p,'items','list','rows','data','values')); return items.length?'<ul class="pn-list">'+items.map(it=>'<li>'+_words(_itemText(it))+'</li>').join('')+'</ul>':''; }
    case 'image': { const src=asText(_pick(p,'url','src','image','link')), about=asText(p.caption); return src?gatedImgHTML(src,esc(p.alt||about||p.title||'Picture'),'pn-img')+(about?'<p class="pn-sub">'+esc(about)+'</p>':''):''; }
  }
}

// --- Charts ---
/* A chart is drawn for the room it has, so that its text is as large as the text around it at every
   width. All the widths first: asked for between two drawings, each lays out the whole chat anew. */
function fitCards(anew){
  if(_drawing) return;
  const plots=[...log.querySelectorAll('.pn-plot')], wide=plots.map(p=>p.clientWidth);
  plots.forEach((plot,i)=>{ if(!wide[i]||!plot._draw||(plot._wide===wide[i]&&!anew)) return; plot._wide=wide[i]; drawPlot(plot); });
}
let _pen=null, _px=12, _face='sans-serif';
function drawPlot(plot){
  const look=getComputedStyle(plot); _px=parseFloat(look.fontSize); _face=look.fontFamily;
  const {html,read}=plot._draw(plot._wide); plot.innerHTML=html; plot._read=read;
  if(!read) return;
  const area=plot.querySelector('.pn-area'); area.onpointermove=area.onpointerdown=e=>_pointAt(area,plot,e);
  area.onpointerleave=()=>{ area.querySelectorAll('.pn-tip,.pn-cross,.pn-dot').forEach(n=>n.remove()); };
}
// The numbers under the pointer. Nothing depends on that: Copy and a screen reader have them all.
function _pointAt(area,plot,e){
  const {d,xs,high,band,y}=plot._read, x=e.clientX-area.getBoundingClientRect().left;
  let i=0; xs.forEach((v,k)=>{ if(Math.abs(v-x)<Math.abs(xs[i]-x)) i=k; });
  area.onpointerleave();
  const known=d.sets.map(s=>s.n[i]).filter(isFinite), top=known.length?Math.min(...known.map(y)):high, wide=band||1;
  area.insertAdjacentHTML('afterbegin','<i class="pn-cross'+(band?' band':'')+'" style="left:'+_fix(xs[i]-wide/2)+'px;width:'+_fix(wide)+'px;height:'+_fix(high)+'px"></i>');
  area.insertAdjacentHTML('beforeend',(band?'':d.sets.map(s=>isFinite(s.n[i])?'<i class="pn-dot '+s.cls+'" style="'+s.css+'left:'+_fix(xs[i])+'px;top:'+_fix(y(s.n[i]))+'px"></i>':'').join(''))+
    '<div class="pn-tip">'+(d.names[i]?'<span>'+esc(d.names[i])+'</span>':'')+d.sets.map(s=>'<div>'+(d.sets.length>1?_mark(s)+'<span>'+esc(s.name)+'</span>':'')+'<b>'+esc(s.text[i]||'\u2013')+(d.unit&&s.text[i]?' '+esc(d.unit):'')+'</b></div>').join('')+'</div>');
  // Above the point, and beside it where there is no room above.
  const tip=area.lastChild, w=tip.offsetWidth, over=top-tip.offsetHeight-12, room=plot._wide;
  const left=over>=-8?xs[i]-w/2:xs[i]+wide/2+w+14<=room?xs[i]+wide/2+14:xs[i]-wide/2-w-14;
  tip.style.left=Math.max(0,Math.min(room-w,left))+'px'; tip.style.top=Math.max(-8,over)+'px';
}
// Digits are all as wide as a 0 there.
function _wide(text,weight=400){ _pen=_pen||document.createElement('canvas').getContext('2d'); _pen.font=weight+' '+_px+'px '+_face; return _pen.measureText(String(text).replace(/\d/g,'0')).width; }
const _widest=(texts,weight)=>Math.max(0,...texts.map(t=>_wide(t,weight)));
// Round numbers for the axis: 0, 500, 1,000 and not 0, 362.5, 725.
function _ticks(lo,hi,whole){
  if(hi===lo) hi=lo+(Math.abs(lo)||1);
  const raw=(hi-lo)/4, ten=10**Math.floor(Math.log10(raw)), out=[]; let step=[1,2,5,10].find(m=>m*ten>=raw*(1-1e-9))*ten; if(whole) step=Math.max(1,step);
  for(let v=Math.floor(lo/step+1e-9)*step;out.length<9;v+=step){ out.push(+v.toPrecision(12)); if(v>=hi-step*1e-9) break; }
  return out;
}
function _tickText(ticks){
  if(Math.max(...ticks.map(Math.abs))>=1e5) return ticks.map(_short);
  let d=0; while(d<10&&ticks.some(t=>Math.abs(+t.toFixed(d)-t)>1e-9*Math.max(1,Math.abs(t)))) d++;
  return ticks.map(t=>t.toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}));
}
const _fix=v=>+v.toFixed(1);
const _svg=(w,h,inner)=>'<div class="pn-area"><svg class="pn-svg" width="'+w+'" height="'+Math.ceil(h)+'" aria-hidden="true">'+inner+'</svg></div>';
const _text=(x,y,t,at,cls)=>'<text x="'+_fix(x)+'" y="'+_fix(y)+'" text-anchor="'+(at||'middle')+'"'+(cls?' class="'+cls+'"':'')+'>'+esc(t)+'</text>';
const _mark=s=>'<i class="'+s.cls+'" style="'+s.css+'"></i>';
// The same numbers once more as a table that is not seen: for a screen reader, and for Copy.
const _asTable=d=>'<table class="sr-only">'+(d.sets.some(s=>s.name)?'<tr><th></th>'+d.sets.map(s=>'<th>'+esc(s.name)+'</th>').join('')+'</tr>':'')+d.long.map((name,i)=>'<tr><th>'+esc(name)+'</th>'+d.sets.map(s=>'<td>'+esc(s.text[i])+'</td>').join('')+'</tr>').join('')+'</table>';
const _legend=d=>d.sets.some(s=>s.name)?'<div class="pn-legend" aria-hidden="true">'+d.sets.map(s=>'<span>'+_mark(s)+esc(s.name||'Unnamed')+'</span>').join('')+'</div>':'';
const _grid=(ticks,said,y,left,right)=>ticks.map((t,i)=>'<line x1="'+_fix(left)+'" x2="'+_fix(right)+'" y1="'+_fix(y(t))+'" y2="'+_fix(y(t))+'"'+(t===0?' class="zero"':'')+'/>'+_text(left-10,y(t)+_px*.35,said[i],'end')).join('');
const _cut=(t,most)=>{ if(_wide(t)<=most) return t; while(t&&_wide(t+'\u2026')>most) t=t.slice(0,-1); return t.trim()+'\u2026'; };
// As many of the names below a chart as fit without touching, the last one too where that works out.
function _under(names,xs,w,y){
  names=names.map(t=>_cut(t,Math.min(150,w/2-10))); const n=names.length, half=names.map(t=>_wide(t)/2), at=i=>Math.max(half[i],Math.min(w-half[i],xs[i]));
  const fits=k=>{ let end=-20; for(let i=0;i<n;i+=k){ if(at(i)-half[i]<end+10) return false; end=at(i)+half[i]; } return true; };
  let each=1; while(each<n&&!fits(each)) each++;
  for(let k=each;k<=each*2&&k<n;k++) if((n-1)%k===0){ each=k; break; }
  return names.map((t,i)=>i%each?'':_text(at(i),y,t)).join('');
}
// Side by side, for what has an order. The number stands on its column while there is room for all of
// them, and an axis says it when there isn't.
function drawColumns(d,w){
  const {names,sets}=d, many=names.length, all=sets.flatMap(s=>s.n).filter(isFinite), lo=Math.min(0,...all), hi=Math.max(0,...all);
  const said=sets.length===1&&_widest(sets[0].text,500)+8<=w/many, ticks=said?[lo,hi>lo?hi:1]:_ticks(lo,hi,all.every(Number.isInteger)), told=said?[]:_tickText(ticks).map(d.dress);
  const left=said?0:_widest(told)+10, from=ticks[0], to=ticks[ticks.length-1], high=all.some(Boolean)?160:24, top=said?_px+8:8, y=v=>top+(to-v)/(to-from)*high, end=top+high+(said&&from<0?_px+6:0);
  const band=(w-left)/many, thick=Math.max(1,Math.min(sets.length>1?28*sets.length:44,band*(sets.length>1?.76:.62))), one=Math.max(1,(thick-(sets.length-1)*2)/sets.length), xs=names.map((_,i)=>left+band*(i+.5));
  let out=said?'<line class="zero" x1="0" x2="'+w+'" y1="'+_fix(y(0))+'" y2="'+_fix(y(0))+'"/>':_grid(ticks,told,y,left,w);
  sets.forEach((s,k)=>s.n.forEach((v,i)=>{
    const x=xs[i]-thick/2+k*(one+2), a=y(0), b=isFinite(v)?y(v):a, up=b<=a?1:-1, r=Math.min(3,one/2,Math.abs(a-b));
    if(a!==b) out+='<path class="'+s.cls+'" style="'+s.css+'" d="M'+_fix(x)+' '+_fix(a)+'V'+_fix(b+up*r)+'Q'+_fix(x)+' '+_fix(b)+' '+_fix(x+r)+' '+_fix(b)+'H'+_fix(x+one-r)+'Q'+_fix(x+one)+' '+_fix(b)+' '+_fix(x+one)+' '+_fix(b+up*r)+'V'+_fix(a)+'Z"/>';
    if(said) out+=_text(xs[i],v<0?b+_px+3:b-6,s.text[i]||'\u2013','middle','v');
  }));
  return {html:(sets.length>1?_legend(d):'')+_svg(w,end+_px+11,out+_under(names,xs,w,end+_px+7)),read:said?null:{d,xs,high:top+high,band,y}};
}
// A name, its bar, and the number at the end of the bar.
function drawRows(d,w,share){
  const {names,sets}=d, all=sets.flatMap(s=>s.n).filter(isFinite), lo=Math.min(0,...all), hi=Math.max(0,...all), many=sets.length, thick=many>1?12:16;
  const named=Math.ceil(_widest(names))+1, above=named>w*.36, room=under=>8+_widest(sets.flatMap(s=>s.text.filter((_,i)=>s.n[i]<0===under)).map(t=>t||'\u2013'),500)+(share?_wide('  100%'):0);
  const left=lo<0?room(true):0, wide=Math.max(24,w-(above?0:named+16)-left-room(false)), at=v=>left+(v-lo)/((hi-lo)||1)*wide, zero=at(0);
  return {html:(many>1?_legend(d):'')+'<div class="pn-rows'+(many>1?' many':'')+'" aria-hidden="true">'+names.map((name,i)=>
    '<div'+(above?'':' style="grid-template-columns:'+named+'px 1fr"')+'><span>'+esc(name)+'</span><div class="lane" style="height:'+(many*(thick+2)-2)+'px">'+(lo<0?'<i class="zero" style="left:'+_fix(zero)+'px"></i>':'')+sets.map((s,k)=>{
      const v=s.n[i], size=v?Math.max(2,Math.abs(at(v)-zero)):0, row='top:'+k*(thick+2)+'px;height:'+thick+'px;line-height:'+thick+'px;';
      return (size>0?'<i class="'+s.cls+(v<0?' back':'')+'" style="'+s.css+row+'left:'+_fix(v<0?zero-size:zero)+'px;width:'+_fix(size)+'px"></i>':'')
        +'<b style="'+row+(v<0?'right:calc(100% - '+_fix(zero-size-8)+'px)':'left:'+_fix(zero+(size>0?size+8:lo<0?8:0))+'px')+'">'+esc(s.text[i]||'\u2013')+(share&&share[i]?' <small>'+share[i]+'</small>':'')+'</b>';
    }).join('')+'</div></div>').join('')+'</div>'};
}
// A line ends at its number, or at its name when there are several, so that nobody has to match greys.
// Its axis fits the numbers: from zero, 84.2 kg to 80.8 kg was a flat line.
function drawLines(d,w,high=160,quiet=false){
  const {names,sets}=d, many=names.length, all=sets.flatMap(s=>s.n).filter(isFinite); let lo=Math.min(...all), hi=Math.max(...all);
  if(lo>=0&&lo<=(hi-lo)*.5) lo=0; else if(hi<=0&&-hi<=(hi-lo)*.5) hi=0;
  if(lo===hi){ const more=Math.abs(lo)*.05||1; lo=lo?lo-more:lo; hi+=more; }
  const ticks=_ticks(lo,hi,all.every(Number.isInteger)), told=_tickText(ticks).map(d.dress), from=ticks[0], to=ticks[ticks.length-1], top=8, y=v=>top+(to-v)/(to-from)*high, left=_widest(told)+10;
  const ends=sets.map(s=>{ const i=s.n.map(isFinite).lastIndexOf(true); return {want:y(s.n[i]),at:y(s.n[i]),text:sets.length>1?s.name:s.text[i]}; }).sort((a,b)=>a.at-b.at);
  ends.forEach((e,i)=>{ if(i) e.at=Math.max(e.at,ends[i-1].at+_px+3); });
  let right=quiet?4:_widest(ends.map(e=>e.text),500)+10;
  // Names that would take the room from the lines, or stand away from their own, go above instead.
  const apart=sets.length>1&&(quiet||right>w*.3||ends.some(e=>e.at-e.want>_px*.7)); if(apart) right=4;
  const xs=names.map((_,i)=>many>1?left+i/(many-1)*(w-left-right):(left+w-right)/2); let out=_grid(ticks,told,y,left,w-right);
  sets.forEach(s=>{
    let path=''; s.n.forEach((v,i)=>{
      if(!isFinite(v)) return;   // a day without a number is a gap, and was a fall to zero
      const on=i>0&&isFinite(s.n[i-1]); path+=(on?'L':'M')+_fix(xs[i])+' '+_fix(y(v));
      if(!on&&!isFinite(s.n[i+1])) out+='<circle class="'+s.cls+'" style="'+s.css+'" cx="'+_fix(xs[i])+'" cy="'+_fix(y(v))+'" r="2.5"/>';
    });
    out+='<path class="line '+s.cls+'" style="'+s.css+'" d="'+path+'"/>';
  });
  if(!apart&&!quiet) ends.forEach(e=>{ out+=_text(w-right+8,e.at+_px*.35,e.text,'start','v'); });
  const named=names.some(Boolean), base=top+high;
  return {html:(apart?_legend(d):'')+_svg(w,base+(named?_px+11:4),out+(named?_under(names,xs,w,base+_px+7):'')),read:{d,xs,high:base,y}};
}
const _shades=(n,line)=>line?[1,n===2?3:2,3,4,5,6,7,8].map(i=>'l'+i):n===2?['s1','s3']:['s1','s2','s3','s4'];
function chartCard(p,kind){
  const d=chartData(p), s=d.sets[0], line=kind==='line', shades=_shades(d.sets.length,line), about={title:d.title,unit:d.unit};
  d.sets.forEach((s,i)=>{ s.cls=shades[i]; });
  // More of them than there are greys to tell apart: the numbers themselves.
  if(d.sets.length>shades.length) return {...about,html:tableOf(['',...d.sets.map(s=>s.name)],d.long.map((name,i)=>[name,...d.sets.map(s=>s.text[i])]))};
  const known=s.n.filter(isFinite), total=known.reduce((sum,v)=>sum+v,0), whole=kind==='pie'&&d.sets.length===1&&total>0&&known.every(v=>v>=0);
  // 40, 35 and 25 are per cent already, and say their share themselves.
  const inPercent=whole&&s.text.every(t=>!t||/%$/.test(t)||(Math.abs(total-100)<=1&&/^[\d.]*$/.test(t))), share=whole&&!inPercent&&s.n.map(v=>v>0&&v/total<.01?'<1%':isFinite(v)?Math.round(v/total*100)+'%':'');
  if(inPercent) s.text=s.text.map(t=>/\d$/.test(t)?t+'%':t);
  if(whole&&s.n.length<=4) return {...about,html:ringOf(d,total,share)};
  const upright=!whole&&!line&&inOrder(d.long);
  _plots.push(w=>line?drawLines(d,w):upright?drawColumns(d,w):drawRows(d,w,share));
  return {...about,html:'<div class="pn-plot'+(line||upright?'':' rows')+'"></div>'+_asTable(d)};
}
// Parts of a whole, with their names beside the ring.
function ringOf(d,total,share){
  const s=d.sets[0], shades=_shades(d.long.length), gap=s.n.filter(v=>v>0).length>1?.7:0; let at=0, ring='';
  s.n.forEach((v,i)=>{ const part=v>0?v/total*100:0; if(part) ring+='<circle class="'+shades[i]+'" cx="60" cy="60" r="50" pathLength="100" stroke-dasharray="'+Math.max(.4,part-gap).toFixed(2)+' 100" stroke-dashoffset="'+(-at-gap/2).toFixed(2)+'"/>'; at+=part; });
  return '<div class="pn-ring"><svg viewBox="0 0 120 120" aria-hidden="true"><g transform="rotate(-90 60 60)">'+ring+'</g></svg><div class="pn-parts">'+d.long.map((name,i)=>
    '<div data-r><i class="'+shades[i]+'"></i><span>'+esc(name)+'</span><b>'+esc(s.text[i]||'\u2013')+'</b><small>'+(share?share[i]:'')+'</small></div>').join('')+'</div></div>';
}

// --- Everything that is no chart ---
// What a list of figures is given as: records, {"Files":12}, or lines like "Files: 12".
function _entries(p,...keys){
  const v=_pick(p,...keys);
  if(_isMap(v)) return Object.entries(v).map(([label,value])=>({label,value}));
  return _list(v).map(it=>{ if(_isMap(it)) return it; const m=/^([^:]{1,60}):\s+(.+)$/.exec(asText(it)); return m?{label:m[1],value:m[2]}:{label:asText(it),value:''}; });
}
function _itemText(it){
  if(!_isMap(it)) return asText(it);
  const main=_pick(it,'text','label','title','name','item','task','content'), done=it.done??it.checked??it.completed;
  return (done===true?'\u2713 ':'')+[main,...Object.values(it).filter(v=>v!==main&&v!==null&&v!==''&&/^(?:string|number)$/.test(typeof v))].filter(v=>v!==undefined).join(' \u00b7 ');
}
function tableData(p){
  if(_isMap(p.data)) p={...p,...p.data};
  const cols=_list(_pick(p,'columns','headers','header','cols')), named=c=>_isMap(c)?_pick(c,'label','title','name','header','key','field'):c;
  let head=cols.map(c=>asText(named(c))), rows=_list(_pick(p,'rows','data','items','values','records'));
  if(rows.length&&rows.every(_isMap)){
    const keys=[...new Set(rows.flatMap(Object.keys))], same=(k,h)=>String(k).toLowerCase()===String(h).toLowerCase();
    const from=cols.map((c,i)=>keys.find(k=>same(k,_isMap(c)?_pick(c,'key','field','accessor','id')??named(c):c))??(cols.length===keys.length?keys[i]:undefined));
    rows=rows.map(r=>Array.isArray(r.cells)?r.cells:(cols.length?from:keys).map(k=>k===undefined?'':r[k])); if(!cols.length) head=keys;
  }
  rows=rows.map(r=>Array.isArray(r)?r:[r]);
  if(!rows.length&&!head.length) throw new Error('nothing in this table');
  const wide=Math.max(head.length,...rows.map(r=>r.length));
  return {head,rows:rows.map(r=>Array.from({length:wide},(_,i)=>shownValue(r[i])))};
}
function tableOf(head,rows){
  const wide=Array.from({length:rows[0]?rows[0].length:head.length},(_,i)=>i), right=wide.map(i=>rows.length>0&&rows.every(r=>!r[i]||(_known(r[i])&&/^\D{0,3}\d/.test(r[i])))&&rows.some(r=>r[i]));
  // A column of sentences keeps room for a few words in a line, and the table is scrolled sideways.
  const cls=i=>right[i]?' class="n"':rows.some(r=>String(r[i]).length>18)?' class="long"':'';
  return '<div class="pn-scroll"><table class="pn-table">'+(head.length?'<thead><tr>'+wide.map(i=>'<th'+cls(i)+'>'+_words(head[i])+'</th>').join('')+'</tr></thead>':'')+
    '<tbody>'+rows.map(r=>'<tr>'+r.map((c,i)=>'<td'+cls(i)+'>'+_words(_amounts(c))+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
}
// How far something is: "75%", 0.75, 3 of 4, or done.
function _progress(it){
  const parts=/^\s*([\d.,]+)\s*(?:\/|of|von)\s*([\d.,]+)/.exec(asText(_isMap(it)?_pick(it,'pct','percent','progress','value'):it));
  if(parts&&asNumber(parts[2],0)>0) return {n:asNumber(parts[1],0)/asNumber(parts[2])*100,text:parts[1]+' of '+parts[2]};
  const v=_isMap(it)?_pick(it,'pct','percent','percentage','progress','value','current','done'):it, most=asNumber(_pick(it,'max','total','goal','target','of'),NaN), n=asNumber(v,NaN);
  if(typeof v==='boolean') return {n:v?100:0,text:v?'Done':'Not yet'};
  if(!isFinite(n)) return {n:0,text:shownValue(v)||'\u2013'};
  if(typeof v==='string'&&/%/.test(v)) return {n,text:v.trim()};
  if(most>0) return {n:n/most*100,text:shownValue(v)+' of '+shownValue(_pick(it,'max','total','goal','target','of'))};
  return n>0&&n<1?{n:n*100,text:shownNumber(n*100,0)+'%'}:{n,text:shownValue(v)+'%'};
}
function progressCard(p){
  const items=_entries(p,'items','bars','goals','steps','data');
  if(!items.length&&_pick(p,'pct','percent','percentage','progress','value','current')===undefined) return '';
  return (items.length?items:[p]).map(it=>{ const s=_progress(it), label=it===p?'':asText(_pick(it,'label','name','title','task'));
    return '<div class="pn-progress"><div data-r><span>'+esc(label)+'</span><b>'+esc(s.text)+'</b></div><div class="track"><i style="width:'+_fix(Math.max(0,Math.min(100,s.n)))+'%"></i></div></div>'; }).join('');
}
// A few short numbers stand side by side, more of them or longer ones below each other.
function statsCard(p){
  const given=_entries(p,'items','stats','rows','data','entries','values'), all=(given.length?given:_entries({own:Object.fromEntries(Object.entries(p).filter(([k,v])=>!/^(?:panel|type|title)$/.test(k)&&v!==null&&typeof v!=='object'))},'own'))
    .map(it=>[asText(_pick(it,'label','name','title','key')),shownValue(_pick(it,'value','number','count','amount'))+(it.unit?' '+asText(it.unit):'')]);
  if(!all.length) return '';
  return '<div class="'+(all.length<=8&&all.every(([name,v])=>v&&v.length<=12&&name.length<=32)?'pn-tiles':'pn-stats')+'">'+all.map(([name,v])=>'<div data-r><span>'+_words(name)+'</span><b>'+_words(_amounts(v))+'</b></div>').join('')+'</div>';
}
function metricCard(p){
  const value=_pick(p,'value','number','current','score','amount'), trend=safeWord(_pick(p,'trend','direction')), most=_pick(p,'max','goal','target'), unit=asText(p.unit);
  if(value===undefined) return '';
  const way=/^(?:up|ris|incr|grow|higher|positive)/.test(trend)?'Rising':/^(?:down|fall|decr|drop|lower|negative)/.test(trend)?'Falling':/^(?:flat|stable|steady|same|unchanged|neutral)/.test(trend)?'Steady':'';
  const about=[most!==undefined?'of '+shownValue(most):'',way,_pick(p,'sub','subtitle','label','description','note')].filter(Boolean).join(' \u00b7 ');
  return '<div data-r><div class="pn-big">'+esc(shownValue(value))+(unit?'<small>'+(/^[%\u00b0]/.test(unit)?'':' ')+esc(unit)+'</small>':'')+'</div>'+(about?'<div class="pn-sub">'+_words(about)+'</div>':'')+'</div>';
}
const _webLink=(url,title,about)=>{ const to=safeUrl(asText(url)); title=asText(title);
  return '<div class="pn-link" data-r>'+(to==='#'?'<b>'+esc(title)+'</b>':'<a href="'+esc(to)+'" target="_blank" rel="noopener noreferrer">'+esc(title||to)+'</a>'+(title?'<div class="url">'+esc(to.replace(/^https?:\/\/(?:www\.)?/,'').replace(/\/$/,''))+'</div>':''))+(about?'<div class="pn-sub">'+_words(about)+'</div>':'')+'</div>'; };
function webCard(p){
  return _list(_pick(p,'results','items','links','pages')).map(r=>_isMap(r)?_webLink(_pick(r,'url','link','href'),_pick(r,'title','name','label'),_pick(r,'snippet','description','summary','text')):_webLink(r)).join('');
}
// Colour only where something needs care.
function alertCard(p){
  const care=/^(?:err|crit|dang|fail|sev|high|warn)/.test(safeWord(_pick(p,'level','severity','status','variant'))), text=_pick(p,'text','message','body','description','content');
  if(text===undefined&&!p.title) return '';
  const head=asText(p.title)||asText(p.heading);
  return {title:'',html:'<div class="pn-alert'+(care?' care':'')+'" data-r><svg class="ico" aria-hidden="true"><use href="#i-'+(care?'warning':'info')+'"/></svg><div>'+(head?'<b>'+_words(head)+'</b>':'')+(text===undefined||asText(text)===head?'':'<p>'+_words(text)+'</p>')+'</div></div>'};
}
// It was a drawing of a grid with a cross in the middle, wherever the place was.
function mapCard(p){
  const places=_list(_pick(p,'markers','places','points','locations','items')), all=(places.length?places:[p]).map(m=>{
    const lat=asNumber(_pick(m,'lat','latitude'),NaN), lon=asNumber(_pick(m,'lon','lng','long','longitude'),NaN), here=Math.abs(lat)<=90&&Math.abs(lon)<=180;
    const name=asText(_isMap(m)?_pick(m,'label','name','address','place','location','title'):m), at=here?lat+', '+lon:'';
    if(!name&&!at) return {name,html:''};
    const url='https://www.openstreetmap.org/'+(here?'?mlat='+lat+'&mlon='+lon+'#map=14/'+lat+'/'+lon:'search?query='+encodeURIComponent(name));
    return {name,html:'<div class="pn-place" data-r><div><b>'+esc(name||at)+'</b>'+(name&&at?'<span>'+esc(at)+'</span>':'')+'</div><a class="btn-ghost" href="'+esc(url)+'" target="_blank" rel="noopener noreferrer">Open the map<svg class="ico sm" aria-hidden="true"><use href="#i-external"/></svg></a></div>'};
  }), html=all.map(m=>m.html).join('');
  return html&&{title:all.length===1&&all[0].name===asText(p.title)?'':asText(p.title),html};
}
const _WEEK=['Sunday','Monday','Tuesday','Wednesday','Thursday','Friday','Saturday'];
// "2026-12-26" -> its day in this computer's calendar. As a time it would be the evening before in America.
function _dayOf(v){ const m=/^(\d{4})-(\d\d)-(\d\d)/.exec(asText(v)); if(!m) return null; const d=new Date(+m[1],m[2]-1,+m[3]); return isNaN(d)?null:d; }
const _shortDay=v=>{ const d=_dayOf(v), t=asText(v).trim(); return d?_WEEK[d.getDay()].slice(0,3):_WEEK.some(w=>w.toLowerCase()===t.toLowerCase())?t.slice(0,3):t; };
const _longDay=v=>{ const d=_dayOf(v); return d?d.toLocaleDateString(UI_LANG,{weekday:'long',day:'numeric',month:'long',...(d.getFullYear()===new Date().getFullYear()?{}:{year:'numeric'})}):asText(v); };
const _degrees=v=>{ const n=asNumber(v,NaN); return isFinite(n)?Math.round(n)+'\u00b0':''; };
// The weather, drawn. As characters some were small colour pictures and some plain letters, and on
// every system others. The words are the ones of the assistant's answer, so not always English.
const _SKY=(()=>{
  const cloud='<path d="M7.5 18.5h9.3a3.9 3.9 0 0 0 .5-7.8 5.6 5.6 0 0 0-10.8-.9 4.4 4.4 0 0 0 1 8.7z"/>', above='<path d="M7.5 14.5h9.3a3.9 3.9 0 0 0 .5-7.8 5.6 5.6 0 0 0-10.8-.9 4.4 4.4 0 0 0 1 8.7z"/>';
  return [
    [/thunder|storm|gewitter|f\u0131rt\u0131na|orage|tormenta/,above+'<path d="m12.8 15.5-2.3 3.2h3L11.3 22"/>'],
    [/snow|sleet|hail|blizzard|schnee|hagel|\bkar\b|karl\u0131|neige|nieve/,above+'<path d="M8.5 18v.01M12 17.5v.01M15.5 18v.01M10 21v.01M14 21v.01"/>'],
    [/rain|shower|drizzle|regen|schauer|ya\u011fmur|ya\u011f\u0131\u015f|pluie|lluvia|piogg/,above+'<path d="m9 17.5-1 3M13 17.5l-1 3M17 17.5l-1 3"/>'],
    [/fog|mist|haz[ey]|nebel|\bsis|brouillard|niebla/,above+'<path d="M6 18h12M8.5 21h7"/>'],
    [/part|mostly|scattered|few|broken|intervals|teil|leicht bew|heiter bis|par\u00e7al\u0131|az bulut/,'<path d="M8 4.5V3M3.9 6.4 2.8 5.3M2.5 10.5H1M12.1 6.4l1.1-1.1M5 10.6a3.4 3.4 0 0 1 5.9-3M9.5 19.5h7.7a3.3 3.3 0 0 0 .4-6.6 4.8 4.8 0 0 0-9.2-.7 3.7 3.7 0 0 0 1.1 7.3z"/>'],
    [/cloud|overcast|wolk|w\u00f6lk|bedeckt|bulut|kapal\u0131|nuag|nub/,cloud],
    [/wind|breez|gust|r\u00fczgar/,'<path d="M3 9h10.5a2.5 2.5 0 1 0-2.4-3.2M3 13h15a2.5 2.5 0 1 1-2.4 3.2M3 17h7.5a2 2 0 1 1-1.9 2.6"/>'],
    [/night|nacht|gece/,'<path d="M20 14.2A8 8 0 1 1 9.8 4 6.3 6.3 0 0 0 20 14.2z"/>'],
    [/sun|clear|fair|hot|sonn|klar|heiter|g\u00fcne\u015f|a\u00e7\u0131k|soleil|sol\b/,'<circle cx="12" cy="12" r="4"/><path d="M12 3v2M12 19v2M3 12h2M19 12h2M5.6 5.6 7 7M17 17l1.4 1.4M5.6 18.4 7 17M17 7l1.4-1.4"/>'],
  ];
})();
function _sky(s){ s=asText(s).toLowerCase(); const drawn=_SKY.find(([word])=>word.test(s)); return drawn?'<svg viewBox="0 0 24 24" aria-hidden="true">'+drawn[1]+'</svg>':''; }
const _facts=list=>list.length?'<dl class="pn-facts">'+list.map(([k,v])=>'<div data-r><dt>'+k+'</dt><dd>'+esc(v)+'</dd></div>').join('')+'</dl>':'';
function weatherCard(p){
  const now={...p,...(_isMap(p.current)?p.current:_isMap(p.now)?p.now:{})}, measured=['temp','temperature','temp_c','temp_f'].find(k=>_pick(now,k)!==undefined), temp=now[measured], sky=asText(_pick(now,'condition','conditions','description','summary','icon'));
  const days=_list(_pick(p,'forecast','daily','days')).filter(_isMap).map(d=>({day:_shortDay(_pick(d,'day','date','name')),sky:asText(_pick(d,'condition','conditions','description','icon')),
    hi:asNumber(_pick(d,'high','hi','max','temp_max','high_temp','temp','temperature'),NaN),lo:asNumber(_pick(d,'low','lo','min','temp_min','low_temp'),NaN),rain:_pick(d,'precip','precipitation','rain','pop','chance_of_rain')}));
  if(temp===undefined&&!sky&&!days.length) return '';
  const units=asText(_pick(now,'unit','units','temp_unit')), unit=(/\u00b0?\s*([CF])\b/.exec(asText(temp))||/^\W?([cf])(?![a-df-z])/i.exec(units)||/_([cf])$/.exec(measured)||[])[1]||{metric:'C',imperial:'F'}[units.toLowerCase()], percent=v=>typeof v==='number'?(v>0&&v<1?Math.round(v*100):shownNumber(v))+'%':asText(v);
  // A number without a unit stays one: 12 km/h was shown as 12 mph.
  const plain=(v,u)=>asText(v)+(typeof v==='number'&&u?' '+asText(u):'');
  const about=[['Feels like',_degrees(_pick(now,'feels','feels_like','feelslike'))],['Humidity',_pick(now,'humidity')===undefined?'':percent(now.humidity)],['Wind',_pick(now,'wind','wind_speed')===undefined?'':plain(_pick(now,'wind','wind_speed'),now.wind_unit)],
    ['Rain',_pick(now,'precip','precipitation','rain')===undefined?'':percent(_pick(now,'precip','precipitation','rain'))],['UV index',asText(_pick(now,'uv','uv_index'))],['Pressure',plain(_pick(now,'pressure'),now.pressure_unit)],['Visibility',plain(_pick(now,'visibility'),now.visibility_unit)],['Sunrise',asText(_pick(p,'sunrise'))],['Sunset',asText(_pick(p,'sunset'))]].filter(([,v])=>v);
  const all=days.flatMap(d=>[d.hi,d.lo]).filter(isFinite), least=Math.min(...all), most=Math.max(...all), at=v=>(v-least)/((most-least)||1)*100;
  const hours=_list(_pick(p,'hourly','hours')).filter(h=>_known(_pick(h,'t','temp','temperature'))), warm=hours.map(h=>_pick(h,'t','temp','temperature')), names=hours.map(h=>_clock(_pick(h,'h','hour','time')).text);
  if(hours.length>1) _plots.push(w=>drawLines({names,long:names,unit:'',dress:t=>t+'\u00b0',sets:[{name:'',cls:'l1',css:'',n:warm.map(v=>asNumber(v)),text:warm.map(_degrees)}]},w,72,true));
  return {title:asText(_pick(p,'location','city','place'))||asText(p.title),aside:p.updated?' \u00b7 '+asText(p.updated):'',html:
    (temp===undefined&&!sky?'':'<div class="pn-now"><div data-r>'+(temp===undefined?'':'<div class="pn-big">'+esc(_degrees(temp)||asText(temp))+(unit&&_degrees(temp)?esc(unit.toUpperCase()):'')+'</div>')+(sky?'<div class="pn-sub">'+esc(sky)+'</div>':'')+'</div>'+_sky(sky)+'</div>')+
    _facts(about)+(hours.length>1?'<div class="pn-plot"></div>':'')+
    (days.length?'<div class="pn-days'+(days.some(d=>d.rain!==undefined)?' wet':'')+'">'+days.map(d=>'<div data-r><span>'+esc(d.day)+'</span><span class="sky">'+_sky(d.sky)+'<span>'+esc(d.sky)+'</span></span>'+(d.rain===undefined?'':'<span class="rain">'+esc(percent(d.rain))+'</span>')+'<span class="lo">'+(isFinite(d.lo)?Math.round(d.lo)+'\u00b0':'')+'</span><span class="track">'+
      (isFinite(d.lo)&&isFinite(d.hi)?'<i style="left:'+_fix(at(d.lo))+'%;width:'+_fix(Math.max(4,at(d.hi)-at(d.lo)))+'%"></i>':'')+'</span><span class="hi">'+(isFinite(d.hi)?Math.round(d.hi)+'\u00b0':'')+'</span></div>').join('')+'</div>':'')};
}
// A price and what it did, in the words it was given in. A coin can cost 0.0000231.
const _price=v=>typeof v==='number'?(Math.abs(v)>=1?v.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}):v.toLocaleString('en-US',{maximumSignificantDigits:4})):asText(v);
function _change(it){
  let by=_pick(it,'change','change_abs','diff'), pct=_pick(it,'change_pct','change_percent','changePercent','percent_change','pct');
  if(pct===undefined&&/%/.test(asText(by))){ pct=by; by=undefined; }
  const way=Math.sign(asNumber(by??pct,0)), sign=(v,end)=>v===undefined?'':typeof v==='number'?(v>0?'+':v<0?'\u2212':'')+_price(Math.abs(v))+end:asText(v)+(end&&!/%/.test(v)?end:'');
  const text=[sign(by,''),sign(pct,'%')].filter(Boolean).join(' \u00b7 ');
  return text?'<span class="chg '+(way>0?'ok':way<0?'hot':'')+'">'+(way>0?'\u25b2 ':way<0?'\u25bc ':'')+esc(text)+'</span>':'';
}
function marketCard(p,crypto){
  const list=_list(_pick(p,'items','stocks','coins','watchlist','data')).filter(_isMap), own=_pick(p,'symbol','price','name')!==undefined;
  const chart=_isMap(p.chart)?p.chart:{values:p.chart||p.ohlc||p.history||p.prices}, values=_list(_pick(chart,'values','prices','data','points')).map(v=>asNumber(_isMap(v)?_pick(v,'close','c','y','value','price'):v,NaN)), names=_list(chart.labels).map(asText);
  const it=own?p:list.length===1?list[0]:null, rest=own?list.filter(x=>!x.symbol||x.symbol!==p.symbol):it?[]:list; if(!it&&!rest.length) return '';
  const sym=x=>asText(_pick(x,'symbol','ticker')).toUpperCase(), big=v=>typeof v==='number'?_short(v):asText(v), money=x=>{ const c=asText(x.currency||p.currency), s=_SIGNS[c.toLowerCase()]||c, t=_price(x.price??''); return typeof x.price!=='number'||!c?t:/^[$\u00a3\u00a5\u20ba\u20b9]$/.test(s)?s+t:t+' '+s; };
  const facts=[['Open',_price(p.open??'')],['High',_price(p.high??'')],['Low',_price(p.low??'')],[crypto?'Volume, 24 h':'Volume',big(p.volume??'')],['Market cap',big(p.market_cap??'')],['P/E',asText(p.pe)],['Dominance',p.dominance===undefined?'':asText(p.dominance).replace(/\s*%?$/,'%')],
    ['52 weeks',p.low_52w!==undefined&&p.high_52w!==undefined?_price(p.low_52w)+' \u2013 '+_price(p.high_52w):'']].filter(([,v])=>v);
  const drawn=values.filter(isFinite).length>1; if(drawn) _plots.push(w=>drawLines({names:values.map((_,i)=>_shortDates(names)[i]||''),unit:'',dress:t=>t,sets:[{name:'',cls:'l1',css:'',n:values,text:values.map(v=>isFinite(v)?_price(v):'')}]},w,110,true));
  const state=_isMap(p.market_state)?p.market_state.label:p.market_state, where=[it&&asText(it.name)?sym(it):'',p.exchange,state].filter(Boolean).map(asText);
  return {title:it?asText(it.name)||sym(it)||asText(p.title):asText(p.title),aside:where.length?' \u00b7 '+where.join(' \u00b7 '):'',html:
    (it?'<div data-r><div class="pn-big">'+esc(money(it))+'</div>'+_change(it)+'</div>':'')+(drawn?'<div class="pn-plot"></div>'+(chart.timeframe&&!names.length?'<div class="pn-sub">'+esc(chart.timeframe)+'</div>':''):'')+_facts(facts)+
    (rest.length?'<div class="pn-quotes">'+rest.map(x=>'<div data-r><div><b>'+esc(asText(x.name)||sym(x))+'</b>'+(x.name&&sym(x)?'<span>'+esc(sym(x))+'</span>':'')+'</div><span>'+esc(money(x))+'</span>'+(_change(x)||'<span></span>')+'</div>').join('')+'</div>':'')+
    _list(p.news).filter(_isMap).map(n=>_webLink(n.url,n.title,[n.source,n.time].filter(Boolean).map(asText).join(' \u00b7 '))).join('')};
}
function sportsCard(p){
  const games=_list(_pick(p,'games','matches','items','results','fixtures')).filter(_isMap); if(!games.length) return '';
  const league=asText(p.league), who=v=>asText(_isMap(v)?_pick(v,'name','team','title','short'):v);
  return {aside:league&&p.title&&league!==p.title?' \u00b7 '+league:'',title:asText(p.title)||league,html:games.map(g=>{
    const [a,b]=_list(g.teams).length===2?g.teams:[_pick(g,'home','home_team','team1'),_pick(g,'away','away_team','team2')], both=/^\s*(\d+)\s*[-\u2013:]\s*(\d+)/.exec(asText(_pick(g,'score','result')))||[];
    const points=[_pick(g,'home_score','score_home','score1')??(_isMap(a)?a.score:undefined)??both[1],_pick(g,'away_score','score_away','score2')??(_isMap(b)?b.score:undefined)??both[2]].map(asText);
    const said=asText(g.status).trim(), live=/^(?:live|in.?progress|\d+'|half.?time)/i.test(said), over=/^(?:final|finished|ft|full.?time|ended|complete)/i.test(said), planned=/^(?:scheduled|pre|upcoming|not.?started)?$/i.test(said);
    // When it begins is what a planned game is looked up for, and it said "scheduled".
    const at=_pick(g,'time','start','kickoff'), when=[_longDay(_dayOf(at)?at:g.date),_clock(at).text].filter(Boolean).join(', '), state=live?(/^(?:live|in.?progress)$/i.test(said)?'Live':said):over?'Final':planned?(when?'':'Planned'):said;
    const won=points.map(Number), side=(team,i,rec)=>'<div data-r class="team'+(points[0]!==''&&points[1]!==''&&won[i]<won[1-i]?' lost':'')+'"><span>'+esc(who(team))+(rec?'<small>'+esc(rec)+'</small>':'')+'</span><b>'+esc(points[i])+'</b></div>';
    return '<div class="pn-game"><div class="teams">'+side(a,0,g.home_record)+side(b,1,g.away_record)+(g.note?'<div class="pn-sub">'+_words(g.note)+'</div>':'')+'</div><div class="state" data-r>'+(state?'<b'+(live?' class="live"':'')+'>'+esc(state)+'</b>':'')+(when?'<span>'+esc(when)+'</span>':'')+'</div></div>';
  }).join('')};
}
// "9:00", "9 am" or "2026-12-25T09:00:00Z" -> minutes for the order, and what to show.
function _clock(v){
  const t=asText(v).trim(), iso=/^\d{4}-\d\d-\d\d[T ](\d\d:\d\d)/.exec(t);
  if(iso&&/(?:Z|[+-]\d\d:?\d\d)$/.test(t)){ const d=new Date(t); if(!isNaN(d)) return {at:d.getHours()*60+d.getMinutes(),text:d.toTimeString().slice(0,5)}; }
  const shown=iso?iso[1]:/^\d{4}-\d\d-\d\d$/.test(t)?'':t, m=/^(\d{1,2})(?:[:.](\d\d))?(?::\d\d)?\s*([ap])?\.?m?\.?/i.exec(shown);
  return {at:m?(+m[1]%(m[3]?12:24)+(/p/i.test(m[3]||'')?12:0))*60+ +(m[2]||0):-1,text:shown};
}
function calendarCard(p){
  const all=_list(_pick(p,'events','items','appointments','entries')).map(e=>{
    if(!_isMap(e)) return {day:asText(p.date),at:-1,when:'',title:asText(e)};
    const span=asText(_pick(e,'time','when')).split(/\s*[-\u2013\u2014]\s*(?=\d)/), a=_clock(_pick(e,'start','start_time','from')??span[0]), b=_clock(_pick(e,'end','end_time','to','until')??span[1]), day=asText(_pick(e,'date','day'))||(_dayOf(_pick(e,'start','start_time','from'))?asText(_pick(e,'start','start_time','from')).slice(0,10):'')||asText(p.date);
    const whole=e.all_day||e.allDay;
    return {day,at:whole?-1:a.at,when:whole?'All day':[a.text,b.text].filter(Boolean).join(' \u2013 '),title:asText(_pick(e,'title','name','summary','event','text')),about:[_pick(e,'location','where','place'),_pick(e,'note','notes','description')].filter(Boolean).map(asText).join(' \u00b7 ')};
  });
  const days=[...new Set(all.map(e=>e.day))].sort((a,b)=>(_dayOf(a)||0)-(_dayOf(b)||0));
  return days.map(day=>(day||p.day_name?'<div class="pn-day" data-r>'+esc(day?_longDay(day):p.day_name)+'</div>':'')+'<div class="pn-events'+(all.some(e=>e.when)?'':' untimed')+'">'+all.filter(e=>e.day===day).map((e,i)=>({e,i})).sort((x,y)=>x.e.at-y.e.at||x.i-y.i).map(({e})=>
    '<div data-r><span>'+esc(e.when)+'</span><div><b>'+esc(e.title)+'</b>'+(e.about?'<span>'+esc(e.about)+'</span>':'')+'</div></div>').join('')+'</div>').join('');
}

// ---- EMPTY STATE ------------------------------------------------------------
/* Suggestions use the same icon family as the rest of the UI and stay short
   enough to feel like directions rather than a feature catalogue. The live
   composer remains the only composer and precedes these buttons in DOM order. */
// Three things most people come for. "Review this workspace: map the codebase" was the first thing
// anybody read here, developer or not.
const QUICK=[
  {icon:'i-attach',title:'Ask about a file',sub:'Get a summary, or find something in it',run:()=>{ _fileQuestion=true; $('#fileInput').click(); }},
  {icon:'i-search',title:'Look something up',needs:'web',sub:'Search the web and sum up what it finds',run:()=>startWith('Look up ')},
  {icon:'i-edit',title:'Write something',sub:'An email, a post, a plan, a first draft',run:()=>startWith('Help me write ')},
];
// Without its tools it could only be answered with a no.
function quickNow(){ const off=((state.settings||{}).tool_groups||[]).filter(g=>!g.enabled).map(g=>g.name); return QUICK.filter(q=>!off.includes(q.needs)); }
// Without a model there is nobody to talk to, so the first screen is about getting one. The model
// that suits this computer is one click away right on it (#firstModel, above the message box), and
// these are the other ways.
const NO_MODEL=[
  {icon:'i-cube',title:'See other models',sub:'From the Ollama library and Hugging Face',run:()=>openModels('recommended')},
  {icon:'i-plus',title:'Use ChatGPT or Claude',sub:'With your own OpenAI or Anthropic key',run:()=>openSettings('models',{focus:'#setOpenaiKey'})},
];
let _fileQuestion=false;
function startWith(text){ input.value=text; autoGrow(); syncComposerState(); input.focus({keyboard:true}); input.setSelectionRange(text.length,text.length); }
// The project of the open chat. A new chat isn't in the list yet, so the gateway says where it was
// started.
function projectHere(){
  const chat=state.chats.find(c=>c.id===state.currentId), id=chat?chat.project_id:state.startedIn;
  return id&&state.projects.find(p=>p.id===id)||null;
}
// The project's instructions change the answers, and a new chat in one looked like any other.
function emptyTitle(){ const p=projectHere(); return p?'New chat in '+p.name:greeting(); }
function projectLine(p){
  const has=!!((p.system_prompt||'')+(p.context||'')).trim();
  return '<p class="j-empty-sub"><span>'+(has?'This project\u2019s instructions apply.':'This project has no instructions of its own yet.')+'</span> <button class="j-link" type="button">'+(has?'Edit':'Add some')+'</button></p>';
}
function greeting(){ const who=(state.userName||'').trim().split(/\s+/)[0]; return 'What should we work on'+(who?', '+who:'')+'?'; }
function showEmpty() {
  clearLog();
  setEmptyMode(true);
  const wrap=document.createElement('div'); wrap.className='j-empty';
  const none=!state.settings.model, project=projectHere();
  $('#app').classList.toggle('no-model',none);
  wrap.innerHTML=none
    ?'<h1 class="j-empty-title"></h1><p class="j-empty-sub"></p><div id="firstModel" class="first-model"></div>'
    :'<h1 class="j-empty-title">'+esc(emptyTitle())+'</h1>'+(project?projectLine(project):'');
  if(!none&&project) wrap.querySelector('.j-link').onclick=()=>showProjectConfig(project.id);
  log.appendChild(wrap);
  syncModelNeed(); drawFirstModel();
  $('#starterPromptsTitle').hidden=none;
  if(!none) drawCards(quickNow());
  syncJump();
}
let _cards='';
function drawCards(cards){
  const list=$('#starterPromptList'), html=cards.map((q,i)=>`<button class="qcard" type="button" style="--i:${i}">`+
      `<svg class="ico qcard-icon" aria-hidden="true"><use href="#${q.icon}"/></svg>`+
      `<span class="qcard-text"><span class="qcard-title">${esc(q.title)}</span>`+
      `<span class="qcard-sub">${esc(q.sub)}</span></span></button>`).join('');
  if(html===_cards&&list.childElementCount) return; // redrawn, it would drop the focus on one of them
  list.innerHTML=_cards=html;
  list.querySelectorAll('.qcard').forEach((c,i)=>{ c.onclick=()=>cards[i].run(); });
}
function waysToAModel(){
  const have=readyModels().length, picks=(mb.rec&&mb.rec.picks)||[], small=picks.find(p=>p.role==='fast');
  // The best one for a strong computer is a download of an hour on a slow line, so the smaller one
  // stays on offer while that runs.
  const pull=firstPull(), size=pull&&((picks.find(p=>mbKey(p.model)===mbKey(pull.model))||{}).size||pull.total); // known before the first byte
  const quick=small&&!have&&!ollamaOff()&&picks[0].size>8e9&&(!pull||!mbPull(small.model)&&(pull.state==='error'||size>small.size*2));
  return [
    ...(have?[{icon:'i-check',title:'Pick one you already have',sub:have===1?'1 model is ready':have+' models are ready',run:()=>toggleModelMenuSoon()}]:[]),
    ...(quick?[{icon:'i-arrow-down',title:'Start with a smaller one',sub:modelTitle(small.model)+', about '+fmtSize(small.size)+'. Quicker to download and to answer',run:()=>getFirst(small.model)}]:[]),
    ...NO_MODEL];
}
// The next thing to do is to write, so the message box has the focus at once. Until the gateway had
// answered it was on the Cancel button, whose space bar stopped the download at the first word.
function getFirst(model){ mbStartPull(model,modelTitle(model)); input.focus(); }
// The way to a first model, on the first screen itself: what to download, how far it is, and what
// went wrong if it did. It led to a window with four tabs, and the wait was spent looking at it.
function drawFirstModel(){
  const box=$('#firstModel'); if(!box) return;
  const pull=firstPull(), going=pull&&pull.state!=='error'&&!pull.warning, name=pull?modelTitle(pull.model):'';
  const without=going&&pull.ollama==='stopped'?ollamaAway(pull.problem):null; // nothing is on its way then
  const say=(el,text)=>{ if(el.textContent!==text) el.textContent=text; };
  say(box.parentElement.querySelector('.j-empty-title'),without?without.title:mb.pulls.filter(p=>p.state==='running').length>1?'Your models are on their way':going?'Your model is on its way':'Choose a model to start');
  say(box.parentElement.querySelector('.j-empty-sub'),without?without.text:going?(_queue.length?'Nothing more to do: '+name+' answers as soon as it’s here.'
      :'Write your first message now if you like. It is sent when '+name+' is ready.')
    :'A model is what answers you. It can run on this computer or in the cloud.');
  drawCards(waysToAModel());
  if(pull){ mbDraw(box,mb.pulls.filter(isFirstPull).map(mbDownloadRow).join('')); mbBindDownloads(box); askForPicks(); return; }
  // Models to choose from make a download the second-best idea; the list below leads with them. Those
  // of a cloud service do too where there is no Ollama: it was asked for again right after the key.
  if(readyModels().some(m=>!isCloudModel(m.spec)||ollamaOff())){ box.innerHTML=''; return; }
  if(ollamaOff()){
    const away=ollamaAway();
    mbDraw(box,'<div class="first-card" data-row="ollama"><div class="first-text"><strong>'+away.title+'</strong><span class="mb-line">'+esc(away.text)+'</span></div>'+away.button('mb-btn primary')+'</div>');
    return;
  }
  const pick=mb.rec&&(mb.rec.picks||[])[0];
  if(pick){
    mbDraw(box,'<div class="first-card" data-row="'+esc(pick.model)+'"><div class="first-text"><span class="mb-eyebrow">'+((mb.rec.hardware||{}).known?'Recommended for this computer':'Runs on almost any computer')+'</span>'+
      '<strong title="'+esc(pick.model)+'">'+esc(modelTitle(pick.model))+'</strong><span class="mb-line">'+mbLine([pick.size?'About '+fmtSize(pick.size):'','Free','Stays on this computer'])+'</span></div>'+
      mbActionButton(pick.model,{primary:true,fit:pick.fit})+'</div>');
    mbBindActions(box);
    const get=box.querySelector('[data-pull]'); if(get&&pick.fit!=='no') get.onclick=()=>getFirst(pick.model);
    return;
  }
  if(mb.rec||mb.recError){ box.innerHTML=''; return; } // nothing to suggest: the ways below remain
  box.innerHTML='<div class="first-card" aria-hidden="true"><div class="mb-skel-lines"><i></i><i></i></div></div>';
  askForPicks();
}
let _picksAsked=false;
function askForPicks(){
  if(mb.rec||mb.recError||_picksAsked) return;
  _picksAsked=true; mbFetchRecommended().catch(()=>{}).then(()=>{ _picksAsked=false; drawFirstModel(); });
}
// The rows of the first screen: what runs, and what went wrong, also while another one still runs.
function isFirstPull(p){ return p.state==='running'||p.state==='error'||!!p.warning||mb.settling.has(mbKey(p.model)); }
// Of several that run, the one with the least still to come: whichever is ready first is the one that
// answers what was written meanwhile.
function firstPull(){
  const left=p=>p.usable?0:p.total?p.total-p.completed:Infinity, running=mb.pulls.filter(p=>p.state==='running');
  return running.sort((a,b)=>left(a)-left(b)||0)[0]||mb.pulls.find(isFirstPull);
}
// "Ask Cagentic\u2026" with nobody there to ask.
function syncModelNeed(){
  input.placeholder=state.settings.model?'Ask Cagentic\u2026':!mb.pulls.some(p=>p.state==='running')?'Choose a model first':_queue.length?'Write another message\u2026':'Write your first message\u2026';
}
// The next of the waiting messages: the reply it waited for is done, or there is a model now.
function sendWaiting(){
  if(!state.settings.model||!state.bootReady||state.busy||!_queue.length) return;
  const q=unqueue(false); send(q.message,{...q.presentation,waited:true,reply:q.id});
}

// ---- RENDERING --------------------------------------------------------------
let _userMsgIdx=0;
const _ICO={
  copy:'<svg class="ico sm" aria-hidden="true"><use href="#i-copy"/></svg>',
  redo:'<svg class="ico sm" aria-hidden="true"><use href="#i-retry"/></svg>',
  edit:'<svg class="ico sm" aria-hidden="true"><use href="#i-edit"/></svg>',
};const MSG_ACTIONS_HTML=
  '<button class="msg-act-btn" type="button" data-act="copy" title="Copy message" aria-label="Copy message">'+_ICO.copy+'<span>Copy</span></button>'+
  '<button class="msg-act-btn" type="button" data-act="edit" title="Edit and resend" aria-label="Edit and resend">'+_ICO.edit+'<span>Edit</span></button>';
// The assistant's own toolbar: copy the reply, or regenerate it from the user
// turn above. Regenerate is what the REPL's /retry does, finally reachable here.
const REPLY_ACTIONS_HTML=
  '<button class="msg-act-btn" type="button" data-act="copy" title="Copy reply" aria-label="Copy reply">'+_ICO.copy+'<span>Copy</span></button>'+
  '<button class="msg-act-btn" type="button" data-act="regen" title="Regenerate this reply" aria-label="Regenerate this reply">'+_ICO.redo+'<span>Regenerate</span></button>';
function _wireCopy(btn, getText, getHTML=()=>''){
  btn.onclick=()=>{
    const label=btn.querySelector('span'), icon=btn.querySelector('use');
    copyText(getText(),getHTML()).then(()=>{
      const was=label.textContent; label.textContent='Copied'; btn.classList.add('did-copy');
      // The label is hidden on the icon-only toolbar, so the icon answers too.
      if(icon) icon.setAttribute('href','#i-check');
      setTimeout(()=>{label.textContent=was;btn.classList.remove('did-copy'); if(icon) icon.setAttribute('href','#i-copy');},1400);
    }).catch(()=>toast('Couldn’t copy this. Select the text and press '+keyText('Mod C')+'.',true));
  };
}
function wireMsgActions(row, idx, rawText, displayText){
  // The words, not the bubble: that ended in the names of the files, stuck to the last word.
  _wireCopy(row.querySelector('[data-act="copy"]'), ()=>row._displayMessage||'');
  row.querySelector('[data-act="edit"]').onclick=()=>editMsg(idx,row,displayText??rawText);
  drawVersions(row);
}
// Edit and Regenerate of an earlier message wait for the reply that is running.
function waitForReply(){
  if(state.busy) toast('Wait for the reply to finish, or stop it first.');
  return state.busy;
}
// Ask the question over *note* once more, also while its answer is still being written.
async function askAgain(note){
  if(state.busy) await abortGeneration({announce:false});
  regenerate(note.closest('.msg-row')||note);
}
// What was sent after the message goes out of sight with its old answer. A window asked about that
// first, while nothing brought it back. Now it only has to be said where it is.
function sayWhereTheRestIs(row){
  const rows=[...getThread().querySelectorAll('.msg-row.user')], later=rows.length-1-rows.indexOf(row);
  if(later>0) toast(later===1?'The message after it stays with the earlier version.':'The '+later+' messages after it stay with the earlier version.');
}
// Regenerate: find the user turn this reply answered and re-run it.
function regenerate(replyRow){
  if(waitForReply()) return;
  const thread=getThread();
  const kids=[...thread.children];
  let userRow=null;
  for(let i=kids.indexOf(replyRow)-1;i>=0;i--){
    if(kids[i].classList.contains('msg-row')&&kids[i].classList.contains('user')){ userRow=kids[i]; break; }
  }
  if(!userRow){ addNote('There is no message above this reply to answer again.',true); return; }
  const rows=[...thread.querySelectorAll('.msg-row.user')];
  const idx=rows.indexOf(userRow);
  const text=userRow._rawMessage||userRow.querySelector('.bubble').textContent||'';
  sayWhereTheRestIs(userRow); streamEdit(idx,text);
}
// Edit and Regenerate name a message by the id the gateway gave it. Its place on the page is not
// its place in the saved chat once a long chat has been trimmed here or condensed there: sending
// that replaced an older message and deleted everything after it. A turn stopped early can end
// before the page heard the id, so ids are also read back from the saved chat, newest first.
function adoptIds(cur){
  if(cur.id!==state.currentId) return;
  const rows=[...log.querySelectorAll('.msg-row.user')], saved=(cur.messages||[]).filter(m=>m.role==='user');
  while(rows.length&&saved.length){
    const row=rows.pop(), m=saved.pop();
    if(String(m.content||'').trim()!==String(row._rawMessage||'').trim()) return;
    row._id=m.id;
  }
}
const UPLOAD_MARKER='.cagentic/uploads/';
function _splitUserPayload(raw, explicitAttachments){
  const attachments=(explicitAttachments||[]).map(a=>({
    name:a.name||String(a.path||'').split('/').pop()||'Attachment',
    path:a.path||'', size:a.size||0, kind:a.kind||'file',
  }));
  let text=String(raw||'');
  if(!attachments.length){
    text=text.replace(/(^|\s)@(?:"([^"]+)"|([^\s]+))/g,(all,lead,quoted,bare)=>{
      const path=quoted||bare||'';
      if(!path.includes(UPLOAD_MARKER)) return all;
      attachments.push({name:path.split('/').pop()||'Attachment',path,size:0,kind:'file'});
      return lead.includes('\n')?lead:' ';
    });
  } else {
    text=text.replace(/(^|\s)@(?:"([^"]+)"|([^\s]+))/g,(all,lead,quoted,bare)=>{
      const path=quoted||bare||'';
      return path.includes(UPLOAD_MARKER)?(lead.includes('\n')?lead:' '):all;
    });
  }
  text=text.replace(/[ \t]+\n/g,'\n').replace(/\n{3,}/g,'\n\n').trim();
  return {text,attachments};
}
function _userAttachmentsHTML(attachments){
  if(!attachments.length) return '';
  const shows=a=>/\.(png|jpe?g|gif|webp|bmp)$/i.test(a.path);
  const line=files=>files.length?'<div>'+files.map(a=>
    '<button type="button" class="user-attachment" title="Open '+esc(a.name)+'" data-file="'+esc(a.path)+'"'+(shows(a)?' data-picture="'+esc(a.path)+'"':'')+'>'+
    '<svg class="ico sm" aria-hidden="true"><use href="#i-file"/></svg>'+
    '<span class="user-attachment-name">'+esc(a.name)+'</span></button>'
  ).join('')+'</div>':'';
  // Pictures first, and the files on a line of their own under them.
  return '<div class="user-attachments" aria-label="Attachments">'+line(attachments.filter(shows))+line(attachments.filter(a=>!shows(a)))+'</div>';
}
// A sent file opens in its own program, and a photo, sent or in a reply, large in this window.
log.addEventListener('click',e=>{
  const file=e.target.closest('.user-attachment'), photo=e.target.closest('.user-picture,.md-img');
  if(photo) showLarge(photo.querySelector('img')||photo); else if(file) showFile(file.dataset.file,'open');
});
function showLarge(img){
  const large=$('#pictureModal img'); large.src=img.src; large.alt=img.alt;
  openDialog('#pictureModal');
}
$('#pictureModal').onclick=()=>closeDialog('#pictureModal');
// A picture that was sent is shown, not named. An <img src> can't carry the page's token, so the
// bytes are fetched like everything else. One that is gone keeps its name.
const _pictures=new Map();
function showPictures(row){
  row.querySelectorAll('[data-picture]').forEach(async el=>{
    const path=el.dataset.picture;
    try{
      if(!_pictures.has(path)){
        const r=await fetch('/api/upload?path='+encodeURIComponent(path)); if(!r.ok) return;
        _pictures.set(path,URL.createObjectURL(await r.blob()));
      }
    }catch(e){ return; }
    const img=document.createElement('img'), b=document.createElement('button'); img.alt=el.textContent;
    b.type='button'; b.className='user-picture'; b.title='Show it large'; b.append(img);
    img.onload=()=>{ el.replaceWith(b); scrollDown(); };
    img.src=_pictures.get(path);
  });
}
function addUser(text,presentation={}){
  const parsed=_splitUserPayload(text,presentation.attachments);
  const displayText=presentation.displayText!==undefined?presentation.displayText:parsed.text;
  const idx=_userMsgIdx++;
  if(!_drawing) log.querySelectorAll('.allowed-note').forEach(n=>n.remove());  // looks at all of the chat
  const r=document.createElement('div'); r.className='msg-row user'; r.dataset.idx=idx;
  r._rawMessage=text; r._displayMessage=displayText; r._attachments=parsed.attachments; r._id=presentation.id||'';
  const asked=researchIn(displayText), said=asked===null?displayText:asked;
  const message=(asked===null?'':'<div class="user-tag"><svg class="ico sm" aria-hidden="true"><use href="#i-research"/></svg>Deep research</div>')+
    (said?'<div class="user-message-text" dir="auto">'+esc(said)+'</div>':'');
  r.innerHTML='<div class="bubble">'+message+_userAttachmentsHTML(parsed.attachments)+'</div><div class="msg-actions">'+MSG_ACTIONS_HTML+'</div>';
  wireMsgActions(r,idx,text,displayText); showPictures(r);
  getThread().appendChild(r); foldLong(r); trimThread(); if(!_drawing){ syncAnswered(); hush(); arrive(r,presentation.waited); } return r;
}
// Only the message you just sent moves into place. A chat you opened slid in from both sides, one
// row after the other, every time.
function arrive(row,waited){
  if(motionOK()) row.classList.add('arriving');
  row.addEventListener('animationend',e=>{ if(e.target===row) row.classList.remove('arriving'); });
  showAsked(row,waited);
}
// A pasted log or file filled several screens before the answer. It folds, and opens on request.
function foldLong(row){
  const text=row.querySelector('.user-message-text');
  // Measuring forces a layout, so only what could be long is measured.
  if(!text||(text.textContent.length<700&&text.textContent.split('\n').length<12)||text.scrollHeight<=340) return;
  const b=document.createElement('button'); b.type='button'; b.className='fold-btn';
  const set=folded=>{ text.classList.toggle('folded',folded); b.textContent=folded?'Show all':'Show less'; b.setAttribute('aria-expanded',folded?'false':'true'); };
  b.onclick=()=>set(!text.classList.contains('folded'));
  text.after(b); set(true);
}
// ---- DOM HELPERS (shared) ---------------------------------------------------
function truncateAfter(row, includeSelf){
  // Remove all DOM siblings after (and optionally including) the given row.
  const thread=getThread();
  const toRemove=[];
  let cutting=false;
  for(const ch of thread.children){
    if(ch===row){ cutting=true; if(includeSelf) toRemove.push(ch); continue; }
    if(cutting) toRemove.push(ch);
  }
  toRemove.forEach(ch=>ch.remove()); hush();
  // After what is done with them: an edit that came to nothing puts them back.
  requestAnimationFrame(syncAnswered);
  // Backend edit/delete endpoints address visible user messages by their
  // current zero-based position. Keep the next locally assigned index aligned
  // after truncating an earlier branch of the conversation.
  _userMsgIdx=thread.querySelectorAll('.msg-row.user').length;
  return toRemove;
}

// Draws the chat again from what is saved, where a failed reply says why it failed. `message` is
// for what the chat doesn't know, such as a message that was never accepted.
async function reconcileCurrent(message){
  const shown=shownChat();
  try{
    const b=await api(forChat('/api/bootstrap',shown)), current=requireCurrent(b);
    if(shown.chat!==state.currentId) return false;   // left meanwhile
    state.chats=b.chats||[]; state.projects=b.projects||[]; setComputer(b.computer);
    if(_saidGone){ _saidGone=null; setBootReady(true); }
    hush(); setCurrent(current); renderSessions(); setConnectionState('online');
    const last=(current.messages||[]).at(-1);
    if(message&&!(last&&last.ending&&last.ending.text===message)) addNote(message,true);
    return true;
  }catch(e){
    setConnectionState(_saidRestarted?'restarted':'offline'); setBootReady(false);
    // "Cagentic was restarted" and, below it, "Cagentic isn't responding".
    if(_saidRestarted) return false;
    if(!_saidGone?.isConnected) _saidGone=addNote(IS_REMOTE?'Your computer isn\u2019t answering. Check that it is awake with Cagentic open, and that Tailscale is on here.':'Cagentic isn\u2019t responding. Open the app again, then reload this page.',{bad:true,
      actions:[{label:'Reload',run:()=>location.reload()},...otherComputers().map(c=>({label:'Open '+c.name,keep:true,run:()=>goToComputer(c.url,c.name)}))]});
    if(!mem.failed) mem.failed=1;   // from now on it is asked every few seconds
    clearTimeout(mem.timer); mem.timer=setTimeout(memPoll,memEvery());
    return false;
  }
}
// The computer went to sleep in the middle of a reply, say: the browser drops its connections then, and
// the second try failed with them. The window stayed like that, with the message box off, above an app
// that was there and had finished the reply.
async function comeBack(){ if(await reconcileCurrent()&&!state.busy) unqueue(true); }
// ‹ 2/3 ›: every version of a question, or of its reply, with all that came after it (versions.py).
// Regenerate used to throw the old reply away, and the best of three is not always the last.
// row._versions says for each of the two which one this is and where its arrows lead.
function replyTo(row){
  // Not the row of what a helper brought later: after a reload the arrows stood there, and before it
  // under the reply.
  let last=null;
  for(let el=row.nextElementSibling;el&&!el.matches('.msg-row.user');el=el.nextElementSibling) if(el.matches('.msg-row.assistant')&&!(last&&el.matches('.apart'))) last=el;
  return last;
}
// Where the arrows of a reply stand: under its words, or under the line that says why it has none.
// One stopped or failed before its first word had no place for them, and who went back to it could
// not get to the better one again.
function versionsOfReply(row){
  const reply=replyTo(row); if(reply&&!reply.matches('.tool-only,.apart')) return reply;
  for(let el=row.nextElementSibling;el&&!el.matches('.msg-row.user');el=el.nextElementSibling) if(el.matches('.ending')) return el;
  return reply||row;
}
function drawVersions(row){
  if(!row.isConnected) return;
  for(let el=row;el&&(el===row||!el.matches('.msg-row.user'));el=el.nextElementSibling){
    el.classList.remove('versioned'); el.querySelectorAll('.versions').forEach(old=>old.remove());
  }
  for(const [part,el,what] of [['question',row,'version of this message'],['reply',versionsOfReply(row),'reply']]){
    const at=(row._versions||{})[part]; if(!at) continue;
    const acts=el.matches('.ending')?el:el.querySelector('.msg-actions'); el.classList.add('versioned');
    const arrow=(to,name)=>'<button class="msg-act-btn" type="button" title="'+name+' '+what+'" aria-label="'+name+' '+what+'"'+(to===null?' disabled':' data-to="'+to+'"')+'>'+
      '<svg class="ico sm" aria-hidden="true"><use href="#i-chevron-right"/></svg></button>';
    const box=document.createElement('span'); box.className='versions'; box.dataset.of=part;
    box.innerHTML=arrow(at.back,'Earlier')+'<span>'+at.n+'/'+at.of+'</span>'+arrow(at.on,'Later');
    box.onclick=e=>{ const b=e.target.closest('button'); if(b) showVersion(row,part,b); };
    acts.insertBefore(box,acts.querySelector(':scope > .done-stats'));
  }
}
function placeVersions(d){
  const row=[...getThread().querySelectorAll('.msg-row.user')].find(el=>el._id===d.id);
  if(row){ row._versions=d.versions; drawVersions(row); }
}
async function showVersion(row,part,arrow){
  if(waitForReply()) return;
  const thread=getThread(), users='.msg-row.user', trimmed=(thread.querySelector('.thread-trimmed')||{})._rows||[];
  const at=trimmed.filter(el=>el.matches(users)).length+[...thread.querySelectorAll(users)].indexOf(row);
  const y=topOf(row)-log.scrollTop, back=!arrow.previousElementSibling;
  try{ setCurrent(await api('/api/chat/version',{id:row._id,version:+arrow.dataset.to,...shownChat()})); }
  catch(e){
    // Refused because another window has changed the chat, or is writing in it.
    if(e.status) await reconcileCurrent(e.message); else toast('Couldn’t open the other version. Try again.',true);
    return;
  }
  // "The message after it stays with the earlier version" is no news once that is the one on show.
  const said=$('#appToast.show:not(.err):not(.has-action)'); if(said) said.onclick();
  // The question stays where it is, and what differs changes below it. From the end of a long reply
  // the other one is shown from its beginning.
  const now=getThread().querySelectorAll(users)[at]; if(!now) return;
  _asked=now; fitRoom(); log.scrollTop=Math.min(topOf(now)-y,_askedTop);
  _stick=gapBelow()<=END_SLACK; _lastTop=log.scrollTop; syncJump();
  const next=[...(part==='question'?now:versionsOfReply(now)).querySelectorAll('.versions[data-of="'+part+'"] button:enabled')]; if(!back) next.reverse();
  if(next[0]) next[0].focus({preventScroll:true});
}
// Stopped or failed before a word was written, an edit is undone here as it is in the gateway.
// Gives what is left to do once the turn is over, or null when the new reply stays.
function undoEmptyEdit(){
  const undo=live.undoEdit, thread=getThread(), kids=[...thread.children]; live.undoEdit=null;
  if(!undo||kids.slice(kids.indexOf(live.userRow)+1).some(hasAnswer)) return null;
  return undo();
}
const hasAnswer=el=>!!el.querySelector('.tool-row')||[...el.querySelectorAll('.msg-body')].some(b=>b.textContent.trim());
// Resolves to false when the gateway refused and nothing was changed. `edit` is the editor the new
// text came from: `cancel` puts the old text back, `reopen` offers the new one again.
async function streamEdit(idx,text,edit){
  const target=[...getThread().querySelectorAll('.msg-row.user')][idx], shown=shownChat();
  const ctrl=beginReply(target), mine=live; input.focus({preventScroll:true});
  try{
    if(target&&!target._id) adoptIds(requireCurrent(await api(forChat('/api/bootstrap',shown))));
    const chosen=await choiceTaken(), response=chosen&&await fetch('/api/chat/edit',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({id:(target&&target._id)||'',index:idx,message:text,reply:mine.id,...shown}),signal:ctrl.signal});
    mine.sending=false;
    const taken=chosen&&response.ok&&response.body, no=taken||!chosen?{}:await response.json().catch(()=>({}));
    const why=taken||!chosen?'':String(no.error||'')||'This message can\u2019t be sent again.';
    if(live!==mine){   // stopped, or the chat was left, while it was on its way
      if(taken) goOnAlone(ctrl); else if(edit) await notSent(shown,text,{},why);
      return;
    }
    if(!taken){   // refused, so the chat is as it was, or as another window has left it (409)
      clearThinking(); finishTurn(false,false);
      if(no.code==='gone'&&await startOver(edit?text:'')) return;
      if(chosen&&response.status===409) await reconcileCurrent(why); else if(chosen&&response.status!==403) addNote(why,true);
      return false;
    }
    if(target){
      // The indicator was appended after the turn being regenerated, so the
      // history truncation removes it along with the stale reply. Reattach the
      // same live node (and its running timer) before consuming the new stream.
      const thinking=live.thinking, was=target._id, gone=truncateAfter(target,false).filter(el=>el!==thinking);
      if(thinking&&!thinking.isConnected) getThread().appendChild(thinking);
      showAsked(target);
      live.undoEdit=()=>{
        truncateAfter(target,false); getThread().append(...gone); _userMsgIdx=getThread().querySelectorAll('.msg-row.user').length;
        target._id=was; if(edit) edit.cancel();
        return {reopen:edit?edit.reopen:()=>{},answer:gone.some(hasAnswer),ending:gone.at(-1)?.ending?gone.at(-1):null};
      };
    }
    setConnectionState('online'); live.began=Date.now();
    const outcome=await followReply(response,ctrl);
    if(live!==mine) return;
    clearThinking();
    const undone=outcome.ok?null:undoEmptyEdit();
    if(state.busy) finishTurn(outcome.ok,!undone&&!outcome.refused);
    if(undone){
      // Where the old one had failed too, one line says why, the newest, with what to do about it.
      if(undone.ending&&outcome.errorText){ undone.ending.remove(); addEnding({how:'failed',text:outcome.errorText,code:outcome.code}); }
      else addNote('There is no new reply, so the old one is back. '+outcome.errorText,true);
      undone.reopen(); return;
    }
    if(outcome.refused) await reconcileCurrent(outcome.errorText);
  }catch(e){
    if(live!==mine&&mine.sending&&edit) await notSent(shown,text,{},e.message||'');
    else await replyLost(ctrl,mine);
  }
}

async function editMsg(idx,row,origText){
  const from=document.activeElement===input?input:null;   // with the arrow up, and Esc goes back there
  // On the question being answered the pencil means one thing: stop, I want to ask it differently.
  if(state.busy&&row===[...getThread().querySelectorAll('.msg-row.user')].at(-1)) await abortGeneration();
  if(waitForReply()||!row.isConnected||row.classList.contains('editing')) return;
  row.classList.add('editing');
  const bubble=row.querySelector('.bubble');
  const actions=row.querySelector('.msg-actions');
  const originalBubble=bubble.innerHTML;
  const originalRaw=row._rawMessage||origText, originalVersions=row._versions;
  const originalAttachments=[...(row._attachments||_splitUserPayload(originalRaw).attachments)];
  let files=originalAttachments;
  const ta=document.createElement('textarea'); ta.className='edit-area'; ta.dir='auto'; ta.value=origText;
  // The files that go along, each with a way to leave it out. They went along unseen.
  const chips=document.createElement('div'); chips.className='attach-bar';
  const showFiles=()=>chips.replaceChildren(...files.map(a=>attachChip(a,()=>{ files=files.filter(f=>f!==a); showFiles(); ta.focus(); })));
  showFiles(); bubble.replaceChildren(ta,chips);
  ta.style.height=Math.min(ta.scrollHeight,200)+'px';
  ta.addEventListener('input',()=>keepView(()=>{ ta.style.height='auto'; ta.style.height=Math.min(ta.scrollHeight,200)+'px'; }));
  ta.focus(); ta.setSelectionRange(ta.value.length,ta.value.length);
  // The label says what the button does (it sends), and the pair is the app's
  // usual solid + ghost, not a green and a red outline.
  actions.innerHTML='<button class="msg-act-btn edit-cancel" type="button" title="Cancel (Esc)"><span>Cancel</span></button>'+
    '<button class="msg-act-btn edit-save" type="button" title="Send ('+sendKey()+')"><span>Send</span></button>';
  const save=()=>{
    if(!ta.value.trim()&&!files.length){cancel();return;}
    if(!waitForReply()){ sayWhereTheRestIs(row); resend(); }
  };
  const resend=async()=>{
    const newText=ta.value.trim();
    row.classList.remove('editing');
    const newRaw=withMentions(newText,files.filter(a=>a.path));
    row._rawMessage=newRaw; row._displayMessage=newText; row._attachments=files; row._versions=null;
    bubble.innerHTML=(newText?'<div class="user-message-text" dir="auto">'+esc(newText)+'</div>':'')+_userAttachmentsHTML(files);
    actions.innerHTML=MSG_ACTIONS_HTML; wireMsgActions(row,idx,newRaw,newText); showPictures(row);
    const reopen=()=>{
      row.querySelector('[data-act="edit"]').click();
      const again=row.querySelector('.edit-area'); if(again){ again.value=newText; again.dispatchEvent(new Event('input')); }
    };
    // Refused: the message keeps its old text, and the new text is not lost.
    if(await streamEdit(idx,newRaw,{cancel,reopen})===false){ cancel(); restoreComposerDraft(newRaw,{displayText:newText,attachments:files}); input.focus(); }
  };
  const cancel=()=>{
    row.classList.remove('editing');
    bubble.innerHTML=originalBubble;
    row._rawMessage=originalRaw; row._displayMessage=origText; row._attachments=originalAttachments; row._versions=originalVersions;
    actions.innerHTML=MSG_ACTIONS_HTML;
    wireMsgActions(row,idx,originalRaw,origText);
    (from||actions.querySelector('[data-act="edit"]')).focus();
  };
  // The second half of a double click on the pencil lands on whatever is there by now. It sent
  // the message again before there was a chance to change it, or took the cursor out of the text.
  addEventListener('mousedown',e=>{ if(e.detail>1) e.preventDefault(); },{once:true,capture:true});
  actions.querySelector('.edit-save').onclick=e=>{ if(e.detail<2) save(); };
  actions.querySelector('.edit-cancel').onclick=e=>{ if(e.detail<2) cancel(); };
  ta.addEventListener('keydown',e=>{
    if(sendsMessage(e)){e.preventDefault();save();}
    // Only the editor closes: the same Esc went on and stopped the reply being written.
    if(e.key==='Escape'&&!e.isComposing){e.preventDefault();e.stopPropagation();cancel();}
  });
}
/* A reply is one row, whatever it took: the mark, then the reasoning and the tools folded at the
   top, then what happened in the order it happened (text, plan, notes, a question), the numbers
   and the buttons. Live and saved replies are both drawn by handle(), event by event. The page
   had a second renderer for saved chats that made a row out of every step, and whatever was added
   to the first was missing there. */
function addAssistant(){
  const r=document.createElement('div'); r.className='msg-row assistant tool-only';
  r.innerHTML=avatarHTML()+'<div class="assistant-content">'+
    '<div class="msg-actions reply">'+REPLY_ACTIONS_HTML+'</div></div>';
  wireReplyActions(r);
  getThread().appendChild(r);
  trimThread(); scrollDown(); return r;
}
// Add something to the reply being drawn, after everything that came before it.
function addPart(el){
  const row=ensureLiveAssistant();
  row.querySelector('.msg-actions.reply').before(el);
  keepThinkingLast(); return el;
}
function wireReplyActions(row){
  const acts=row.querySelector('.msg-actions.reply'); if(!acts) return;
  // The reply's own markdown is the faithful copy: lists keep their numbers and line breaks,
  // which reading the rendered blocks back ran together.
  _wireCopy(acts.querySelector('[data-act="copy"]'), ()=>replyText(row), ()=>replyHTML(row));
  acts.querySelector('[data-act="regen"]').onclick=()=>regenerate(row);
}
function replyText(row){
  // A card stands in the text, so its rows are copied from there, in its place.
  return [...row.querySelectorAll('.msg-body')].map(body=>{
    const slots=body.querySelectorAll('.card-slot'); let n=0;
    return shownText(withCards(body._raw??'```hud```').replace(HUD_RX,()=>'\uE000'+(n++)+'\uE001')).replace(/\s*\uE000(\d+)\uE001\s*/g,(m,i)=>'\n\n'+slotText(slots[i])+'\n\n').trim();
  }).filter(Boolean).join('\n\n');
}
/* The line over steps that followed one another, where they happened, and it says what they were:
   "Read 2 files, ran a command". It said "Used 3 tools", so the only way to learn what had happened
   was to open it. All steps of a reply stood above its first word, also those between its texts.
   What goes on now is not said here: that is the line at the end (`showThinking`). */
function toolActivityText(rows){
  const is=(row,cls)=>row.classList.contains(cls), lower=t=>t.charAt(0).toLowerCase()+t.slice(1);
  const unrun=rows.filter(row=>is(row,'unrun')), failed=rows.filter(row=>is(row,'bad')&&!is(row,'unrun'));
  const worked=rows.filter(row=>!is(row,'bad')), groups=new Map();
  worked.forEach(row=>{
    const t=row._tool||{}, [one,many]=t.did||[t.label||'Used a tool',t.label_plural||'Used {n} tools'];
    const g=groups.get(many)||{one,many,on:new Set(),n:0}; groups.set(many,g); g.n++; g.on.add(t.summary||g.n);
  });
  // A file read in three pieces is one file; a command run three times is three commands.
  const said=[...groups.values()].map(g=>{
    const n=/ (?:files|folders|pages|notes|notebooks)$/.test(g.many)?g.on.size:g.n;
    return {n:g.n,text:n>1?g.many.replace('{n}',n):g.one};
  });
  const wrong=failed.length+unrun.length, short=!wrong||rows.length<=3;
  const shown=said.length>3?said.slice(0,2):said, more=said.slice(shown.length).reduce((sum,g)=>sum+g.n,0);
  const parts=short?shown.map((g,i)=>i?lower(g.text):g.text):[rows.length+' steps'];
  if(more&&short) parts.push(more+' more step'+(more===1?'':'s'));
  if(failed.length) parts.push(failed.length+(parts.length?'':' step'+(failed.length===1?'':'s'))+' failed');
  const cut=unrun.filter(row=>row.querySelector('.tres').textContent==='Stopped').length;
  for(const [n,what] of [[unrun.length-cut,' not run'],[cut,' stopped']]) if(n) parts.push(n+(parts.length?'':' step'+(n===1?'':'s'))+what);
  return parts.join(', ');
}
function syncToolActivity(activity){
  if(!activity) return;
  const rows=[...activity.querySelectorAll('.tool-row:not(.pending)')];
  // Until the first of them is done, the line at the end says it all.
  activity.classList.toggle('hidden',!rows.length); if(!rows.length) return;
  // One step needs no list to hold it: the line is the step, "Read notes.md, 3 lines", and opens
  // straight to what came of it.
  const one=rows.length===1?rows[0]:null, label=activity.querySelector('.tool-summary');
  if(one) label.replaceChildren(...[...one.querySelectorAll('.tname,.tsum,.tres')].filter(n=>n.textContent).flatMap((n,i)=>i?[' ',n.cloneNode(true)]:[n.cloneNode(true)]));
  else label.textContent=toolActivityText(rows);
  const opens=!one||!!one._view; activity.classList.toggle('one',!!one); activity.classList.toggle('plain',!opens);
  activity.querySelector('summary').tabIndex=opens?0:-1;
  if(!opens) activity.open=false; else if(one&&activity.open) openStep(one,true);
  activity.classList.toggle('has-error',rows.some(row=>row.classList.contains('bad')&&!row.classList.contains('unrun')));
}
// The line the next step belongs to: the last one, as long as nothing was written or asked since.
function activityHere(){
  const last=ensureLiveAssistant().querySelector('.msg-actions.reply');
  let el=last.previousElementSibling;
  while(el&&el.matches('.thinking-row,.msg-body:empty,.allowed-note')) el=el.previousElementSibling;
  if(el&&el.matches('.tool-activity')) return el;
  const box=document.createElement('details'); box.className='tool-activity hidden';
  box.innerHTML='<summary><svg class="ico sm tool-disclosure" aria-hidden="true"><use href="#i-chevron-right"/></svg><span class="tool-summary"></span></summary><div class="tool-list"></div>';
  box.querySelector('summary').onclick=e=>{ if(box.classList.contains('plain')) e.preventDefault(); };
  box.ontoggle=()=>{ if(box.open&&box.classList.contains('one')) openStep(box.querySelector('.tool-row:not(.pending)'),true); };
  return addPart(box);
}
// A long path is cut at its start: the end says which file it is. "." is the folder Cagentic
// works in, which has a name.
function pathEnd(path){
  if(/^\.[\\/]?$/.test(path)) return String(state.settings.workspace||'').split(/[\\/]/).filter(Boolean).pop()||path;
  if(path.length<=56) return path;
  const end=path.slice(-55), cut=end.search(/[\\/]/);
  return '\u2026'+(cut<0?end:end.slice(cut));
}
// What a step is about, as it stands beside the step's name.
function aboutStep(t){
  const about=t.summary||'';
  if(/^https?:/.test(about)) return about.replace(/^https?:\/\/(?:www\.)?/,'').replace(/\/$/,'');
  return / (?:files|folders|notebooks)$/.test((t.did||[])[1])?pathEnd(about):about;
}
// One row for each call. Calls of one tool used to share a row that kept only the last one's
// target and result, so of five reads you could see one file, and a failed one not at all.
function addToolRow(t){
  const activity=activityHere();
  const row=document.createElement('div'); row.className='tool-row pending';
  row.dataset.name=t.name||''; row._tool=t;
  /* One status mark per row: a spinner while it runs, a check when it worked,
     a cross when it failed. It used to be a check from the start (and a
     chevron for commands), so a running or failed call looked done. */
  row.innerHTML='<div class="tool-line"><span class="tool-icon" aria-hidden="true"><span class="tool-spin"></span>'+
    '<svg class="ico sm tool-ok"><use href="#i-check"/></svg><svg class="ico sm tool-bad"><use href="#i-close"/></svg></span>'+
    '<span class="tname">'+esc(t.doing||t.ask||t.label||t.name||'')+'</span>'+
    (t.summary?'<span class="tsum'+(/command|files$/.test((t.did||[])[0])?' code':'')+'" title="'+esc(t.summary)+'">'+esc(aboutStep(t))+'</span>':'')+
    '<span class="tres"></span></div>';
  activity.querySelector('.tool-list').appendChild(row);
  live.toolRows.set(t.id||row,row); if(t.job) beside.told.add(t.job);
  syncToolActivity(activity); scrollDown(); return row;
}
// Results arrive with the id of their call. The page used to keep only the last row it had
// drawn, so with several calls in one message a row span for ever or showed another's result.
function toolRowFor(d){
  const row=live.toolRows.get(d.id); if(row) return row;
  return [...live.toolRows.values()].find(r=>r.classList.contains('pending')&&r.dataset.name===(d.name||''));
}
// What a successful memory or skill_save call says, as words for a person:
// "OK: remembered [m_3f2a]: Prefers tabs" -> {title:'Memory updated', text:'Prefers tabs'}.
// Lists and searches return no "OK:" line and stay ordinary tool rows.
function memoryChipOf(name,line){
  line=String(line||'');
  if(/skill/.test(name)){
    const k=/^OK:\s*(saved new|updated|removed|retired)\s+skill\s+'([^']+)'(?::\s*(.*))?/i.exec(line); if(!k) return null;
    const did=k[1].toLowerCase();
    return {title:did==='saved new'?'Skill saved':did==='updated'?'Skill updated':'Skill removed',text:k[2]+(k[3]?': '+k[3]:''),at:'#stSkillTitle'};
  }
  if(!/memory|remember/.test(name)) return null;  // a model may call it save_memory or remember
  const m=/^OK:\s*(already remembered|remembered|updated memory|forgot)\s*\[[^\]]*\][^:]*:?\s*(.*)$/i.exec(line);
  if(!m) return null;
  const verb=m[1].toLowerCase();
  return {title:verb==='forgot'?'Memory removed':verb==='already remembered'?'Already remembered':'Memory updated',text:m[2],at:'#stMemTitle'};
}
// Saving something about you is worth seeing, the way other assistants say "Memory updated". It
// was folded away with the other tools under "Used 1 tool", so nobody saw what had been saved or
// that it had been. Now it is a line of the reply, with a way to take it back.
function showMemoryLine(row,chip,done){
  const activity=row.closest('.tool-activity'), line=row.querySelector('.tool-line'), res=line.querySelector('.tres'), sum=line.querySelector('.tsum');
  row.classList.add('ok','memory-row');
  line.querySelector('.tname').textContent=chip.title;
  if(sum) sum.remove();
  res.textContent=chip.text; res.title=chip.text+(done&&done.before&&done.now?'\nBefore: '+done.before.text:'');
  row.querySelectorAll('.memory-act').forEach(b=>b.remove());
  const button=(label,run)=>{ const b=document.createElement('button'); b.type='button'; b.className='memory-act'; b.textContent=label; b.onclick=()=>run(b); line.appendChild(b); };
  // It no longer holds: taken back here, or changed since in another chat or in Settings.
  const over=()=>{ row.classList.add('past'); res.title='Changed again since'; const u=row.querySelector('.memory-undo'); if(u) u.remove(); };
  if(done){
    button('Undo',async b=>{
      b.disabled=true;
      try{ _memData=await api('/api/memory/undo',done); over(); toast(chip.title.startsWith('Skill')?'The skill is as it was before':'Memory is as it was before'); }
      catch(e){ b.disabled=false; toast(e.message||'Couldn’t undo that. Try again.',true); }
    });
    line.lastChild.classList.add('memory-undo');
  } else if(done===false) over();
  button('Manage',()=>openSettings('personalization',{focus:chip.at}));
  if(activity){ addPart(row); syncToolActivity(activity); }
}
/* A finished step reads as one sentence, "Read notes.md, 3 lines", and opens to what came of it.
   The words are made in cagentic/steps.py, the same for a live reply and a chat opened again. */
function finishToolRow(row,t){
  const tool=row._tool||{}, line=row.querySelector('.tool-line'), chip=t.ok===true&&memoryChipOf(row.dataset.name,t.first_line);
  row.classList.remove('pending','ok','bad','unrun');
  closeCard(row,t);
  if(chip){ showMemoryLine(row,chip,t.undo); return; }
  // The card itself stands below and says what was done. So does a question with its answer: "Asked
  // you a question", with the question once more, came in above it the moment it was answered.
  if(row._asked||t.ok===true&&row.dataset.name==='show_widget'&&/^OK: displayed /.test(t.first_line||'')){
    const box=row.closest('.tool-activity'); row.remove();
    if(box.querySelector('.tool-row')) syncToolActivity(box); else box.remove();
    return;
  }
  // No outcome at all: the reply ended while it ran (Stop, or the app was closed).
  const known=t.ok===true||t.ok===false, went=t.went||(!known?'unrun':t.ok?'ok':'bad');
  row.classList.add(went==='ok'?'ok':'bad'); row.classList.toggle('unrun',went==='unrun');
  line.querySelector('.tname').textContent=(known?t.step||tool.label:tool.ask)||tool.label||tool.name||'';
  line.querySelector('.tres').textContent=known?t.outcome||'':'Stopped';
  row._view=t.body&&!t.body.needs?()=>stepView(t.body,t.edit&&(b=>undoStep(row,t.edit,b))):null;
  row._made=went==='ok'&&t.body&&t.body.wrote?t.body:null;
  if(row._view) line.replaceWith(stepButton(row,line));
  syncToolActivity(row.closest('.tool-activity')); showMadePicture(t.body);
}
function stepButton(row,line){
  const b=document.createElement('button'); b.type='button'; b.className='tool-line'; b.setAttribute('aria-expanded','false');
  b.append(...line.childNodes); b.insertAdjacentHTML('beforeend','<svg class="ico sm tool-disclosure" aria-hidden="true"><use href="#i-chevron-right"/></svg>');
  b.onclick=()=>openStep(row,b.getAttribute('aria-expanded')!=='true');
  return b;
}
// Built when it is opened: a long chat has hundreds of these, and most stay closed.
function openStep(row,open){
  if(!row._view) return;   // nothing came of it; a search in the page opens it all the same
  const line=row.querySelector('.tool-line'), view=row.querySelector('.tool-view')||(open?row.appendChild(row._view()):null);
  line.setAttribute('aria-expanded',open?'true':'false'); if(view) view.hidden=!open;
}
/* What opens under a step: the command and what it printed, the change, or what was read. It is the
   box code in a reply has, with Copy in the same place. */
function stepView(d,undo){
  const box=document.createElement('div'), file=d.path?String(d.path).split(/[\\/]/).pop():'';
  box.className='codeblock tool-view'+(d.prose?' prose':'');
  const name=file||(d.command?'Terminal':d.url?String(d.url).replace(/^https?:\/\/(?:www\.)?([^/?#]*).*$/,'$1'):d.error?'Error message':'Result');
  box.innerHTML='<div class="cb-head"><span class="cb-lang">'+esc(name)+'</span><span class="cb-acts"></span></div>';
  const acts=box.querySelector('.cb-acts'), act=(label,run)=>{
    const b=document.createElement('button'); b.type='button'; b.className='cb-act'; b.textContent=label; b.onclick=run; acts.append(b);
  };
  if(d.opens&&!d.gone) act('Open',()=>showFile(d.path,'open'));
  if(d.path&&!d.gone) act('Show in folder',()=>showFile(d.path,'folder'));
  if(undo) act('Undo',e=>undo(e.currentTarget));
  if(/^https?:/.test(d.url||'')) acts.insertAdjacentHTML('beforeend','<a class="cb-act" target="_blank" rel="noopener noreferrer" href="'+esc(safeUrl(d.url))+'">Open page</a>');
  if(d.text){
    box.dataset.raw=d.text;
    acts.insertAdjacentHTML('beforeend','<button type="button" class="cb-copy" title="Copy"><svg class="ico sm" aria-hidden="true"><use href="#i-copy"/></svg><span>Copy</span></button>');
  }
  const pre=d.diff?changeView(d.diff).view:document.createElement(d.markdown?'div':'pre'), say=(text,cls)=>{
    const s=document.createElement('span'); if(cls) s.className=cls; s.textContent=text; pre.append(s);
  };
  if(!d.diff){
    pre.tabIndex=0; pre.setAttribute('aria-label',name);
    if(d.command) say('$ '+d.command+'\n','cmd');
    if(d.markdown){ pre.className='md-small'; pre.innerHTML=md(d.text||''); }
    else if(d.text) linked(pre,d.text+(d.more||d.note?'\n':'')); else if(d.command) say('It printed nothing.\n','dm');
    else if(d.path) say('The file is empty.','dm');
  }
  if(d.more) say('\u2026 and '+d.more.toLocaleString('en')+' more characters','step-note');
  if(d.note) say(d.note,'step-note');
  box.append(pre); return box;
}
// Only the terminal had an /undo for what the model does to files.
async function undoStep(row,edit,button){
  button.disabled=true; let r;
  try{ r=await api('/api/files/undo',{edit,...shownChat()}); toast(r.said); }
  catch(e){ button.disabled=false; toast(e.message||'Couldn\u2019t undo that. Try again.',true); return; }
  (r.gone?button.parentNode.querySelectorAll('.cb-act'):[button]).forEach(b=>b.remove()); row._made=null;
  row.closest('.tool-activity').querySelector('summary').focus({preventScroll:true});
  const done=row.querySelector('.tres'), reply=row.closest('.msg-row'), made=reply.querySelector('.made-files');
  done.textContent=[done.textContent,'undone'].filter(Boolean).join(', ');   // steps.told says it like this too
  syncToolActivity(row.closest('.tool-activity'));
  if(made){ made.remove(); closeReply(reply); }
}
// Text with its web addresses as links, and nothing else made of it.
function linked(el,text){
  let at=0;
  for(const m of text.matchAll(/https?:\/\/[^\s<>"'`]+[^\s<>"'`.,;:!?)\]}]/g)){
    el.append(text.slice(at,m.index));
    const a=document.createElement('a'); a.href=safeUrl(m[0]); a.target='_blank'; a.rel='noopener noreferrer'; a.textContent=m[0];
    el.append(a); at=m.index+m[0].length;
  }
  el.append(text.slice(at));
}
/* The files a reply wrote, at its end and one click from being open. "I've saved it as index.html"
   left it to you to find out where. */
function closeReply(row){
  row.classList.remove('live');
  if(row===live.row&&!row._model) row._model=live.with;
  const files=new Map();
  row.querySelectorAll('.tool-row').forEach(step=>{ if(step._made) files.set(step._made.path,step._made); });
  if(!files.size||row.querySelector('.made-files')) return;
  const box=document.createElement('div'), all=[...files.values()]; box.className='made-files';
  all.slice(-4).forEach(f=>{
    const name=String(f.path).split(/[\\/]/).pop(), chip=document.createElement('span'); chip.className='made-file';
    chip.innerHTML='<button type="button"><svg class="ico sm" aria-hidden="true"><use href="#i-file"/></svg><span class="made-name"></span></button>'+
      (f.opens?'<button type="button" title="Show in folder" aria-label="Show '+esc(name)+' in its folder"><svg class="ico sm" aria-hidden="true"><use href="#i-folder"/></svg></button>':'');
    const [first,second]=chip.querySelectorAll('button');
    chip.querySelector('.made-name').textContent=name; first.title=(f.opens?'Open ':'Show in its folder: ')+f.path;
    first.onclick=()=>showFile(f.path,f.opens?'open':'folder'); if(second) second.onclick=()=>showFile(f.path,'folder');
    box.append(chip);
  });
  row.querySelector('.msg-actions.reply').before(box);
}
async function showFile(path,how){
  try{ const r=await api('/api/files/show',{path,how,...shownChat()}); if(r.error) toast(r.error,true); }
  catch(err){ toast(err.message,true); }
}
// One app-wide toast for things that are about the app, not about the reply:
// "Now using llama3.2", "Moved to Thesis". They used to be written into the
// transcript, where they read as part of the conversation and were gone after
// a reload. Same look as the Models dialog's toast.
// An optional action ({label, run}) adds one button, for Undo: it keeps the
// toast up twice as long, because reading and reaching for it takes longer.
// It stays while the pointer is on it, and a click puts it away.
function toast(text,isErr,action){
  let t=$('#appToast');
  if(!t){ t=document.createElement('div'); t.id='appToast'; t.className='mb-toast app-toast'; document.body.appendChild(t); }
  t.setAttribute('role',isErr?'alert':'status');
  t.textContent=text||''; t.classList.toggle('err',!!isErr);
  t.classList.toggle('has-action',!!action);
  const away=()=>{ clearTimeout(t._h); _toastLine.disconnect(); t.classList.remove('show'); t.inert=true; t._about=''; };
  t._about='';
  if(action){
    const b=document.createElement('button'); b.type='button'; b.className='toast-act'; b.textContent=action.label;
    // Not on to the notice behind it: what the button does may have put up the next one.
    b.onclick=e=>{ e.stopPropagation(); away(); if(document.activeElement===b){ b.blur(); takeBackCursor(); } action.run(); };
    t.appendChild(b);
  }
  const stays=!!(action&&action.stays);
  // The cursor stays in the message box. On a button that is gone, Enter pressed that and sent nothing.
  t.onmousedown=e=>e.preventDefault();
  t.onclick=away; t.onmouseenter=()=>clearTimeout(t._h); t.onmouseleave=()=>{ clearTimeout(t._h); if(!stays) t._h=setTimeout(away,1500); };
  placeToast(t); keepToastClear(t);
  const time=toastTime(t,isErr?8000:action?6400:3200);
  t.classList.remove('show'); void t.offsetWidth; t.classList.add('show'); t.inert=false;
  clearTimeout(t._h); t.classList.toggle('stays',stays); if(!stays) t._h=setTimeout(away,time);
}
// Into the top line of what it is about, the chat or the open dialog, beside everything that can be
// pressed there. Below that line it stood over the question, which is at the top of the window while
// its answer is being written. It still goes below when the line has no room for it.
function placeToast(t){
  const dialog=_windowWithALine(), over=(dialog?dialog.querySelector('.modal-card'):$('#mainContent')).getBoundingClientRect();
  const bar=dialog?dialog.querySelector('.st-head,.mb-head'):$('.hud-header');
  const line=(bar&&bar.offsetHeight?bar:$('.hud-header')).getBoundingClientRect(), half=t.offsetWidth/2+8;
  // Enough air that the number on the Installed tab, which comes a moment later, doesn't move it.
  const room=half+16;
  let from=0, to=window.innerWidth, middle=(over.left+over.right)/2, top=line.bottom+8;
  if(bar){
    // A chat's own title may be covered for three seconds, a button and a dialog's title may not.
    const taken=[...bar.querySelectorAll('button,h2')].filter(n=>!n.closest('.conversation-heading')&&n.offsetWidth).map(n=>n.getBoundingClientRect());
    const mid=(line.left+line.right)/2, left=Math.max(line.left,...taken.filter(r=>r.left<mid).map(r=>r.right)), right=Math.min(line.right,...taken.filter(r=>r.left>=mid).map(r=>r.left));
    if(right-left>=2*room){
      from=left; to=right; top=line.top+Math.max(8,(line.height-t.offsetHeight)/2);
      // Close beside the tabs it looked like one more of them.
      middle=mid-room>=left&&mid+room<=right?mid:(left+right)/2;
    }
  }
  // On a new chat the message box is in the middle, and in a small window it begins right here: a click
  // into it closed the notice instead. There is room at the foot of the window then.
  const box=$('#cmdBox').getBoundingClientRect(), low=window.innerHeight-t.offsetHeight-12;
  if(!dialog&&top<box.bottom&&top+t.offsetHeight+4>box.top&&low>box.bottom+4) top=low;
  t.style.left=Math.max(from+half,Math.min(to-half,middle))+'px';  // never past the edge
  t.style.top=top+'px';
}
// What stands in that line can grow meanwhile: the number on the Installed tab comes with the list,
// and pushed the first tab under a notice that stood beside it. Not from under the pointer, though.
const toastAgain=()=>{ const t=$('#appToast.show'); if(t&&!t.matches(':hover')) placeToast(t); };
const _toastLine=new ResizeObserver(toastAgain);
// A window that opens grows into its place: measured on the way there, a notice lay on the search box.
document.addEventListener('animationend',e=>{ if(e.animationName==='modalIn') toastAgain(); });
function keepToastClear(t){
  _toastLine.disconnect();
  const dialog=_windowWithALine(), bar=dialog?dialog.querySelector('.st-head,.mb-head'):$('.hud-header');
  if(bar) [bar,...bar.querySelectorAll('button,h2')].forEach(n=>_toastLine.observe(n));
  if(!dialog) _toastLine.observe(log);  // the first message moves the box from the middle to the foot
}
// Settings and the Models window have a line of their own: a notice from before them lay over the tabs
// of the Models window, and took the click on "Hugging Face". A question in the middle of the window
// has none, and a notice below its title lay on its buttons: that one stays with what is under it.
function _windowWithALine(){ return [...document.querySelectorAll('.modal:not(.hidden)')].reverse().find(m=>m.querySelector('.st-head,.mb-head'))||null; }
function moveToast(){ const t=$('#appToast.show'); if(t){ placeToast(t); keepToastClear(t); } }
// Three seconds are enough for "Deleted Gemma 3 4B." and not for why a model couldn't be loaded.
function toastTime(t,least){
  return Math.max(least,Math.min(15000,t.firstChild?t.firstChild.textContent.length*60:0));
}
// Where the model's own view of a long chat begins, above *row*. It said "Older messages condensed,
// 35 tokens freed" over reply after reply, which told nobody what had happened to their chat.
// There is one line at most, in the same place live and after a reload, and nothing is removed.
function markSummary(row){
  getThread().querySelectorAll('.compact-mark').forEach(n=>n.remove());
  if(!row||!row.previousElementSibling) return;
  const n=document.createElement('div'); n.className='compact-mark'; n.setAttribute('role','note');
  n.textContent='The model gets a summary of the messages above';
  n.title='This chat is longer than the model can read at once. You still have every message.';
  row.before(n);
}
// A note stands where it happened: inside the reply once there is one, above it until then. All
// of them used to go to the end of the chat, below a reply that went on growing above them.
function placeNote(n){
  if(live.row&&live.row.isConnected) addPart(n); else { getThread().appendChild(n); keepThinkingLast(); }
  scrollDown();
}
// What /help, /models and /diag answer: lines, many of them a name and its meaning lined up with
// spaces for the terminal. Run together they were one solid paragraph.
function noteLines(p,text){
  p.classList.add('lines');
  text.split('\n').forEach(line=>{
    const pair=/^(\s*\S.*?)\s{2,}(\S.*)$/.exec(line);
    (pair?pair.slice(1):[line]).forEach(part=>{
      const cell=document.createElement('span'); cell.textContent=part||' '; if(!pair) cell.className='whole'; p.append(cell);
    });
  });
}
// What a turn has to say about itself, live and in a chat that is opened again.
function addTurnNote(d){
  const see=[{label:'Choose one that can',keep:true,run:()=>toggleModelMenuSoon(0,()=>askAgain(note),true)}];
  const note=addNote(d.text,{once:true,actions:d.topic==='unseen'?see:[]});
  return note;
}
// A line about the chat itself. `how` is true for a problem, or {bad, actions:[{label, run}]}:
// a problem with a known way out carries the button for it, so nobody has to go looking.
function addNote(text, how){
  const {bad=false,actions=[],once=false}=how&&typeof how==='object'?how:{bad:!!how};
  text=String(text||'').trim();
  // Engine notes are written lowercase for the terminal ("the 54 enabled
  // tools take…"); in the chat they read as sentences.
  if(text) text=text.charAt(0).toUpperCase()+text.slice(1);
  // The context-size warning arrived on every turn, so a chat grew one
  // identical paragraph per message. Those are said once per chat.
  if(once&&text&&[...getThread().querySelectorAll('.note-row:not(.err)')].some(el=>el.firstChild.textContent===text)) return null;
  const n=document.createElement('div'); n.className='note-row'+(bad?' err':'');
  n.setAttribute('role',bad?'alert':'status');
  const p=document.createElement('div'); p.className='note-text'; n.append(p);
  if(text.includes('\n')) noteLines(p,text); else p.textContent=text;
  if(actions.length){
    const row=document.createElement('div'); row.className='note-acts';
    actions.forEach(a=>{
      const b=document.createElement('button'); b.type='button'; b.className='note-act'; b.textContent=a.label;
      // Once used, the way out is taken: a second "Try again" would send the message twice.
      b.onclick=()=>{ if(a.keep!==true) row.remove(); a.run(); };
      row.append(b);
    });
    n.append(row);
  }
  placeNote(n); return n;
}
/* Approvals and questions. The card sits in the reply, below what led to it, and belongs to the row
   of its tool call; once that call has a result the row says how it went and the card is done.
   The cursor stays where the person has it. The card used to take it, so the first space of "no
   wait, not that" pressed Approve, and what was typed before it was lost. Enter and Esc answer from
   the message box instead, and neither they nor the mouse can until the card has been there for a
   moment: a second click, or a word being typed, was meant for what stood there before. */
const CARD_PAUSE=600;
let _keyAt=-CARD_PAUSE, _keyBefore=-CARD_PAUSE;
document.addEventListener('keydown',e=>{
  if(!/^(?:Shift|Control|Alt|Meta)$/.test(e.key)){ _keyBefore=_keyAt; _keyAt=performance.now(); }
},true);
function openCard(){ return log.querySelector('.perm-box:not(.decided)'); }
// Where a key goes when nobody has the cursor: a click on a reply, an empty spot or a button that is
// gone by now leaves it on the page itself.
const FIELDS='input,textarea,select,[contenteditable]', CONTROLS=FIELDS+',button,a,summary,[role="menu"]';
function inUse(el,what=CONTROLS){ return !!(el&&el.closest&&el.closest(what)); }
function menuOpen(){ return modelMenuOpen()||!$('#headerMenu').classList.contains('hidden')||!$('#ctxMenu').classList.contains('hidden'); }
// The step that waits for a card. A model may write `bash` where the card says `run_bash`: then it
// is the call that waits.
function stepOfCard(tool){
  const waiting=[...live.toolRows.values()].filter(r=>r.classList.contains('pending'));
  return waiting.filter(r=>r.dataset.name===tool).pop()||waiting.pop();
}
function placeCard(box,tool,settle){
  const row=stepOfCard(tool);
  if(row){ row._closeCard=settle; box._row=row; }
  asking(box,true);
  addPart(box); holdCard(box); scrollDown(); syncHint();
  const status=$('#responseStatus'); if(status) status.textContent=box.getAttribute('aria-label');
}
function holdCard(box){
  box._since=performance.now(); box.classList.add('fresh');
  clearTimeout(box._hold); box._hold=setTimeout(()=>box.classList.remove('fresh'),CARD_PAUSE);
}
function tooSoon(box){ return performance.now()-box._since<CARD_PAUSE; }
function cardInView(box){
  const b=(box.querySelector('.perm-btns')||box).getBoundingClientRect(), r=log.getBoundingClientRect();
  return b.top>=r.top&&b.bottom<=r.bottom+1;
}
// A yes to a button that is out of sight would be a yes to nothing the person has seen.
function showCard(box){ scrollDown(true); holdCard(box); syncHint(); }
// The key that sends a message says yes while there is nothing to send. True: the key is used up.
function approveByKey(e){
  const box=openCard(); if(!box||!box._answer||somethingToSend()) return false;
  if(!cardInView(box)) showCard(box);
  else if(!e.repeat&&!tooSoon(box)&&_keyAt-_keyBefore>=CARD_PAUSE) box._answer('yes');
  return true;
}
// Esc says no. It used to end the whole reply, on a card that says "Deny Esc".
function refuseByKey(e){
  const box=openCard(); if(!box) return false;
  if(!cardInView(box)) showCard(box);
  else if(!e.repeat&&!tooSoon(box)&&!box.querySelector('.ask-input')?.value.trim()) box._refuse();
  return true;
}
// A question may have the cursor, because the answer is typed, but only from an empty message box,
// and not in the middle of a word.
function offerCursor(box){
  const field=box.querySelector('.ask-input'), at=document.activeElement;
  if(!field||!box.isConnected||somethingToSend()||_visibleDialog()||menuOpen()||(at!==input&&inUse(at))) return;
  const wait=CARD_PAUSE-(performance.now()-_keyAt);
  if(wait>0) setTimeout(()=>offerCursor(box),wait);
  else if(_stick) field.focus({preventScroll:true});
}
// While it waits for the person nothing else is going on, so the line that says so is away.
function asking(box,on){
  if(!on){ const status=$('#responseStatus'); if(status) status.textContent=''; syncHint(); }
  if(box._row) box._row._asking=on;
  if(on) clearThinking(); else if(state.busy) showStatus('tool');
}
function closeCard(row,t){ const close=row._closeCard; row._closeCard=null; row._asking=false; if(close) close(t); }
// Why a reply ends where it does: stopped, failed or cut off. Saved with the chat (`ending`), so
// this line is the same live and after coming back to it, where the reason used to be gone and
// only the question was left. The sentences are written for the terminal too, so the part that only
// says what a button here does is left out.
const SAID_BY_BUTTON=/ (?:Start Ollama, then send|Download it under Models|Unload other models|Lower the context length in|Delete the model and download it again|Turn thinking off, or raise|Then send your message again\.$|Give the model a longer context length|Start a new chat, or pick a model that can read more|Say "continue"|Pick another model\.$|Try again, or pick another model\.$)[^]*$/;
function endingText(text,ways){
  // LM Studio and its like load a model with a length that is set there, so no button here says that.
  if(!ways.length||atHome(state.settings.model)&&text.includes('a longer context length')) return text;
  return namedAsHere(text.replace(SAID_BY_BUTTON,''));
}
// A reason has the exact name, which is what a terminal needs typed.
function namedAsHere(text){ return text.replace(/^"([^"]+)"(?= isn't installed)/,(all,name)=>modelTitle(name)); }
function addEnding(e){
  if(!e||!e.text) return null;
  if(live.row&&!live.body) closeLastLine(live.row);
  const failed=e.how==='failed', n=document.createElement('div');
  n.className='note-row ending'+(failed?' err':''); n.setAttribute('role',failed?'alert':'status'); n.ending=e;
  if(!_drawing) n.spec=wait.spec; // whose failure it is. A saved chat doesn't say.
  n.innerHTML=(failed?'<svg class="ico" aria-hidden="true"><use href="#i-warning"/></svg>':'')+'<div class="note-text"></div><div class="note-acts"></div>';
  getThread().appendChild(n);
  // One sentence with nothing to press ends the words above it. It stood under their Copy and Regenerate.
  if(e.how==='stopped'&&!waysOut(e,n).length){
    const words=n.previousElementSibling.querySelector('.assistant-content');
    words.insertBefore(n,words.querySelector(':scope > .msg-actions'));
  }
  paintEnding(n);
  // The old reply is back, and this line took the place of the one that held its arrows.
  const asked=!_drawing&&[...getThread().querySelectorAll('.msg-row.user')].at(-1); if(asked&&asked._versions) drawVersions(asked);
  scrollDown();
  // Until it has looked again, the page still believes what this failure just disproved. One that
  // breaks off in the middle has no code for it: Ollama being gone is the likeliest reason.
  const look=e.code==='not_installed'?loadModelCatalog():e.code==='not_running'||failed&&state.busy&&!isCloudModel(wait.spec)?memBroke():null;
  if(look) look.then(()=>{ n.looked=true; paintEnding(n); });
  return n;
}
// Drawn again when a model comes, goes or loads: once the missing model is back or Ollama is
// running, what is left to do is to ask again.
function paintEnding(n){
  const ways=waysOut(n.ending,n), box=n.querySelector('.note-acts'), now=ways.map(w=>w[0]).join('|');
  if(n.busy||n.shown===now) return;
  n.shown=now;
  n.querySelector('.note-text').textContent=endingText(n.ending.text,ways);
  box.replaceChildren(...ways.map(([label,run,during])=>{
    const b=document.createElement('button'); b.type='button'; b.className='note-act'; b.textContent=label;
    b.onclick=async()=>{
      if(n.busy) return;
      // The line stands there a moment before the reply it ends is over. A press in that moment did nothing.
      if(state.busy){
        n.busy=true;
        for(let i=0;i<60&&state.busy;i++) await new Promise(r=>setTimeout(r,50));
        n.busy=false;
        if(state.busy||!n.isConnected) return;
        paintEnding(n); if(!b.isConnected) return; // something else is offered by now
      }
      if(during){ n.busy=b.disabled=true; b.textContent=during; }
      await run();
      if(during){ n.busy=false; n.shown=''; paintEnding(n); }
    };
    return b;
  }));
}
function paintLastEnding(){ const n=log.querySelector('.j-thread > .ending:last-child'); if(n&&n.ending) paintEnding(n); }
// What can be done about an ending, the likeliest first: by its `code` (see ERROR_CODES in
// ollama_client.py), and by what its text says. Each of these ended with advice to follow elsewhere.
function waysOut({how,code,text},note){
  const spec=state.settings.model||'', says=what=>text.includes(what);
  const again=['Try again',()=>regenerate(note)], go=['Continue',()=>send('Continue')];
  // With nobody else here to ask, the menu held the model that had just failed, and nothing more.
  const other=readyModels().some(m=>memKey(m.spec)!==memKey(spec))?['Try another model',()=>toggleModelMenuSoon(0,()=>regenerate(note))]:['Get another model',()=>openModels()];
  const tune=(label,dial)=>[label,()=>openSettings('tuning',{focus:dial==='num_ctx'&&isBig(spec)?'#tnBigRange':'#tn-'+dial})];
  const setup=(label,at)=>[label,()=>openSettings('models',{focus:at})];
  // Words that did arrive have Copy and Regenerate under them. A thought alone, or nothing, does not.
  if(how==='stopped') return note.parentElement?.matches('.assistant-content')||note.previousElementSibling?.matches('.msg-row.assistant:not(.tool-only)')?[]:[again];
  if(says('raise the limit in')) return [go,tune('Raise the limit','max_steps')];
  if(says('or raise the context length')&&_ctxUsage?.adjustable) return [go,tune('Raise the context length','num_ctx')];
  if(says('Say "continue"')) return how==='failed'?[go,again]:[go];
  // Another one was chosen since, in whatever way, and what stopped the model before says nothing
  // about it. The question stood there without an answer and without a button that asks it.
  if(note?.spec&&spec&&memKey(note.spec)!==memKey(spec)) return [['Try again with '+modelTitle(spec),()=>regenerate(note)],other];
  if(code==='not_running'&&/^Ollama isn/.test(text)) return note.looked&&mem.available?[again,other]
    :/isn.t installed/.test(text)?[['Get Ollama',getOllama],again,other]
    :note.looked&&mem.problem?[again,other] // a service, say: nothing to start from here
    :[['Start Ollama',async()=>{ if(await startOllama()){ note.busy=false; regenerate(note); } },'Starting…'],other];
  if(code==='not_installed') return note.looked&&modelState(spec).kind!=='missing'?[again,other]:[other,['Download it',()=>findModel(spec,true)]];
  if(code==='cant_run'&&/download it again/.test(text)&&!isBig(spec)) return [['Download it again',()=>fetchAgain(spec.replace(/^ollama:/,''))],other];
  if(code==='cant_run'||says('Pick another model.')) return [other];
  if(code==='no_memory'&&memOthers(spec).length) return [['Unload the others',async()=>{ await memAlone(spec); note.busy=false; regenerate(note); },'Unloading…'],other,...(isBig(spec)?[]:[tune('Lower the context length','num_ctx')])];
  if(code==='no_memory') return isBig(spec)?[other,again]:[other,tune('Lower the context length','num_ctx'),again];
  if(says('Lower the context length')) return [tune('Lower the context length','num_ctx'),other,again];
  if(code==='too_long'){
    const more=says('context length')&&_ctxUsage?.adjustable&&tune('Raise the context length','num_ctx');
    // It is the question that is too long, or the model that reads very little: a new chat is the same again.
    if(note.parentElement?.querySelectorAll('.msg-row.user').length===1) return more?[more,other]:[other];
    return [['Ask in a new chat',()=>askInNewChat(note)],more||other];
  }
  if(says('Turn thinking off')) return [tune('Change it in Tuning','think'),again,other];
  if(says('Set “Longest reply”')) return [tune('Change it in Tuning','num_predict'),again,other];
  if(says('"Give up after"')) return [again,other,tune('Wait longer','read_timeout')];
  if(says('has no credit left')&&BILLING[providerName(spec)]) return [['Add credit',()=>openSite(BILLING[providerName(spec)])],again,other];
  if(says('refused the API key')) return [setup('Change the key','#stProviders'),other];
  if(/address in Settings > Models/.test(text)) return [again,setup('Change the address',modelParts(spec).provider==='openai'?'#setOpenaiBase':'#setOllamaHost')];
  return [again,other];
}
// The question goes along: a chat that is full is no use, but what was just asked still is.
async function askInNewChat(note){
  let row=note; while(row&&!row.matches('.msg-row.user')) row=row.previousElementSibling;
  await newChat();
  if(row&&!getThread().contains(row)) restoreComposerDraft(row._rawMessage||row.querySelector('.bubble')?.textContent||'',{attachments:row._attachments});
  input.focus();
}
/* The change a "yes" would make. It comes as a patch, whose own lines ("--- a/notes.md",
   "@@ -0,0 +1,3 @@") say nothing to most people: the name and the count are in the card's title,
   what is left is the text. A new file is simply shown, without a "+" in front of every line. */
function changeView(diff){
  const lines=diff.split('\n'), pre=document.createElement('pre');
  pre.className='perm-diff'; pre.tabIndex=0; pre.setAttribute('aria-label','The change');
  const count=/^ {2}.* \+(\d+) -(\d+)$/.exec(lines[0]); if(count) lines.shift();
  const fresh=lines.some(l=>l.startsWith('@@ -0,0 '));
  let first=true;
  const add=(text,cls)=>{ const span=document.createElement('span'); if(cls) span.className=cls; span.textContent=text+'\n'; pre.appendChild(span); };
  lines.forEach((line,i)=>{
    if(i<2&&/^(?:---|\+\+\+) /.test(line)) return;
    const at=/^@@ -(\d+)(?:,\d+)? \+(\d+)/.exec(line);
    if(at){ if(!first||+at[2]>1) add('Line '+at[2],'dm'); first=false; return; }
    if(fresh&&line.startsWith('+')) return add(line.slice(1));
    if(/^ {2}\u2026 \+\d+ more/.test(line)) return add('\u2026 and '+line.replace(/\D+/g,'')+' more lines','dh');
    // The sign stands apart from the text: "+- Passport" is a list item that was added.
    add(line.charAt(0)+' '+line.slice(1),line.startsWith('+')?'da':line.startsWith('-')?'dd':'');
  });
  const plural=n=>n+' line'+(n==='1'?'':'s');
  return {view:pre,size:!count?'':fresh?'New, '+plural(count[1]):'+'+count[1]+' \u2212'+count[2]};
}
function showPermission(d){
  const box=document.createElement('div'); box.className='perm-box';
  const title=d.title||(d.label||'Use '+String(d.tool||'a tool').replace(/_/g,' '))+'?';
  box.setAttribute('role','group'); box.setAttribute('aria-label',title);
  box.innerHTML='<div class="pq"><strong class="pq-what">'+esc(title)+'</strong></div>';
  // A file by its name and the folder it is in, or whatever else the call is about.
  const about=document.createElement('div'); about.className='pq-about';
  if(d.file){
    about.title=d.path||'';
    about.innerHTML='<span class="pq-sum">'+esc(d.file)+'</span><span class="pq-in">in '+esc(d.folder)+'</span>';
  } else if(d.summary&&!d.request&&!d.plan) about.innerHTML='<span class="pq-sum">'+esc(d.summary)+'</span>';
  if(about.firstChild) box.appendChild(about);
  // Show the patch before the buttons — approving a file change you can't see
  // is exactly what this preview exists to prevent.
  if(d.diff){
    const change=changeView(d.diff); box.appendChild(change.view);
    if(change.size){ const n=document.createElement('span'); n.className='pq-size'; n.textContent=change.size; about.append(n); }
  } else if(d.plan){
    // Drawn like a reply: it is one, and the raw version was a wall of ** and ##.
    const plan=document.createElement('div'); plan.className='perm-plan msg-body'; plan.dir='auto'; plan.tabIndex=0;
    plan.innerHTML=md(d.plan); box.appendChild(plan);
  } else if(d.request){
    // The whole of it. The summary is one cut line, and the end of a long command
    // is exactly the part that matters.
    const pre=document.createElement('pre'); pre.className='perm-diff perm-req';
    pre.textContent=d.request; pre.tabIndex=0; box.appendChild(pre);
  }
  // What the user needs to know before deciding, not after: what a command can
  // reach, and whether it asked for the network. Only what is a warning is amber.
  const fact=(text,warn)=>{
    const line=document.createElement('p'); line.className='perm-fact'+(warn?' warn':''); line.textContent=text; box.appendChild(line);
  };
  if(d.sandbox) fact(d.sandbox,!!d.unconfined);
  if(d.network) fact('It asks for the internet.',true);
  if(d.note) fact(d.note,true);
  const btns=document.createElement('div'); btns.className='perm-btns';
  const decide=a=>{
    box.classList.add('decided'); asking(box,false);
    // A plan is what the next minutes are about, so it stays. Everything else is told by its step.
    if(d.plan) box.replaceWith(planCard(d.plan,a==='yes')); else box.remove();
  };
  box._prompt=d.id;
  box._answered=a=>{
    const focused=box.contains(document.activeElement); decide(a);
    if(focused&&!_visibleDialog()) input.focus({preventScroll:true});
  };
  const answer=(a,covers,rule)=>{
    if(box.classList.contains('decided')||tooSoon(box)) return;
    decide(a);
    // The buttons that had focus are gone; go back to the composer, not <body>.
    if(!_visibleDialog()) input.focus({preventScroll:true});
    postAnswer('/api/permission',rule?{answer:a,id:d.id,rule}:{answer:a,id:d.id})
      .then(taken=>{ if(!taken&&a!=='no') toast('That was no longer waiting, so nothing ran.',true); });
    if(covers) addAllowed(covers,rule||d.tool);
    scrollDown();
  };
  const button=(cls,label,key,...how)=>{
    const b=document.createElement('button'); b.type='button'; b.className=cls;
    b.innerHTML=esc(label)+(key?'<kbd>'+esc(key)+'</kbd>':''); b.onclick=()=>answer(...how); return b;
  };
  btns.append(button('yes','Approve',sendKey(),'yes'),
    button('no',d.plan?'Keep planning':'Deny','Esc','no'));
  // Offer the narrow standing grant ahead of the blanket one — "allow git status" is a
  // far smaller decision than "allow every command". Both end with the app, and say so.
  const standing=document.createElement('div'); standing.className='perm-standing';
  if(d.rule){ const covers=d.rule_label||d.rule; standing.append(button('rule','Allow '+covers+' until I quit','','rule',covers,d.rule)); }
  if(!d.once){ const covers=d.any_label||'this tool'; standing.append(button('always','Allow '+covers+' until I quit','','always',covers)); }
  if(standing.firstChild) btns.append(standing);
  box._answer=a=>answer(a); box._refuse=()=>answer('no');
  box.appendChild(btns);
  placeCard(box,d.tool,()=>{
    // Answered on another screen, or the reply was stopped: buttons nobody waits for go too.
    const focused=box.contains(document.activeElement); box.remove(); syncHint();
    if(focused&&!_visibleDialog()) input.focus({preventScroll:true});
  });
}
// The plan that was agreed on, or not. It used to go with the card, and it is the one text worth
// reading again while the work goes on.
function planCard(text,approved){
  const box=document.createElement('div'); box.className='plan-kept';
  box.innerHTML='<div class="plan-kept-head"><strong>Plan</strong><span>'+(approved?'Approved':'Not approved')+'</span></div><div class="perm-plan msg-body" dir="auto" tabindex="0">'+md(text)+'</div>';
  return box;
}
// The way back from a standing yes, until the next message. It sat on the card, which goes as soon
// as the step is done: after a quick command that was 14 ms.
function addAllowed(covers,what){
  const n=document.createElement('div'); n.className='allowed-note';
  n.innerHTML='<span>Allowed until you quit: '+esc(covers)+'.</span><button type="button" class="perm-undo">Undo</button>';
  n.querySelector('button').onclick=async()=>{
    try{ await api('/api/settings',{ask_again:what}); n.remove(); toast('You will be asked again.'); }
    catch(e){ toast(e.message||'That couldn\u2019t be undone. Try again.',true); }
    if(!_visibleDialog()) input.focus({preventScroll:true});
  };
  addPart(n);
}

// Whether the turn that asked was still waiting for this answer.
async function postAnswer(url,body){
  try{
    const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
    return r.ok;
  }catch(e){ return false; }
}

// The model asking *us* something. Distinct from an approval: it wants information, not
// permission, and the turn is parked on the answer exactly the same way. Before this the tool
// was terminal-only, so on the web the model was told to ask in its reply instead — which turned
// a question with defined options into prose somebody had to answer in prose.
// What the model is told: an empty answer would count as nobody being there.
const SKIPPED='The user skipped this question. Go on without an answer.';
function showQuestion(d,saved){
  const box=document.createElement('div'); box.className='perm-box ask-box';
  box.setAttribute('role','group'); box.setAttribute('aria-label',d.question||'Question');
  const question='<div class="pq"><strong class="pq-what">'+esc(d.question||'')+'</strong></div>';
  // The question stays in the chat with its answer: what follows makes no sense without them.
  const settle=text=>{
    const focused=box.contains(document.activeElement);
    box.classList.add('decided');
    box.innerHTML=question+'<div class="ask-said">'+esc(text===SKIPPED?'Skipped':text)+'</div>';
    if(focused&&!_visibleDialog()) input.focus({preventScroll:true});
  };
  const step=stepOfCard('ask_user_question'); if(step) step._asked=true;
  if(saved){ addPart(box); settle(d.answer||'Not answered'); return; }
  box._prompt=d.id; box._answered=a=>{ settle(a||'Not answered'); asking(box,false); };
  box.innerHTML=question;
  const send=text=>{
    if(box.classList.contains('decided')||tooSoon(box)) return;
    settle(text); asking(box,false);
    postAnswer('/api/answer',{id:d.id,answer:text})
      .then(taken=>{ if(!taken){ settle('Not answered'); toast('That was no longer waiting for an answer.',true); } });
  };

  const options=Array.isArray(d.options)?d.options.filter(Boolean):[];
  if(options.length){
    const row=document.createElement('div'); row.className='ask-options';
    options.forEach(opt=>{
      const b=document.createElement('button'); b.type='button'; b.textContent=opt;
      b.onclick=()=>send(opt); row.appendChild(b);
    });
    box.appendChild(row);
  }

  // Always offer free text, even with options: a list the model wrote may not contain the
  // answer, and the turn is parked until there is one.
  const row=document.createElement('div'); row.className='perm-btns ask-row';
  const field=document.createElement('input');
  field.type='text'; field.className='ask-input'; field.autocomplete='off';
  field.placeholder=options.length?'Or answer in your own words…':'Your answer…';
  field.setAttribute('aria-label','Your answer');
  const go=document.createElement('button'), skip=document.createElement('button');
  go.type=skip.type='button'; go.className='yes'; go.textContent='Answer'; go.disabled=true;
  skip.className='no'; skip.innerHTML='Skip<kbd>Esc</kbd>'; skip.title='Go on without an answer';
  const submit=()=>{ const v=field.value.trim(); if(v) send(v); };
  go.onclick=submit; skip.onclick=()=>send(SKIPPED);
  field.addEventListener('input',()=>{ go.disabled=!field.value.trim(); syncHint(); });
  field.addEventListener('focus',syncHint); field.addEventListener('blur',syncHint);
  field.addEventListener('keydown',e=>{ if(e.key==='Enter'&&!e.isComposing){ e.preventDefault(); submit(); } });
  row.append(field,go,skip); box.appendChild(row);
  box._refuse=()=>send(SKIPPED); box._say=send;   // said aloud, in a voice chat

  placeCard(box,'ask_user_question',t=>{
    if(!box.classList.contains('decided')) settle(t.ok?t.result||t.first_line:'Not answered');
    syncHint();
  });
  offerCursor(box);
}

// ---- THE REPLY BEING WRITTEN --------------------------------------------------
// It is the gateway's, and goes on without this page. The page reads its events: from the first one
// after a reload or in another window, and from where it was when the connection broke.
async function readSSE(response, onEvent){
  const reader=response.body.getReader(), dec=new TextDecoder(); let buf='';
  while(true){
    const chunk=await reader.read();
    if(chunk.done) throw new Error('The connection was cut.');
    buf+=dec.decode(chunk.value,{stream:true}); let i;
    while((i=buf.indexOf('\n\n'))>=0){ const line=buf.slice(0,i); buf=buf.slice(i+2);
      if(line.startsWith('data: ')){
        const event=JSON.parse(line.slice(6));
        onEvent(event);
        /* "end" is the turn's last word. Waiting for the socket to close as well
           kept Stop showing, and the next message queued, for as long as the
           gateway had anything left to do after the reply (it used to write a new
           chat's title there: minutes on a large local model). */
        if(event.kind==='end'){ reader.cancel().catch(()=>{}); return; }
      }
    }
  }
}
// The name of a reply is made here, so that a Stop can say which one it means, also when it gets to
// the gateway before the message does.
const newReplyId=()=>Date.now().toString(36)+Math.random().toString(36).slice(2,12);
// The page gets ready to draw the reply to the message in *row*: a new one, or *joined*, one that
// was already being written when this chat was opened.
function beginReply(row, joined, name){
  resetLive(); live.userRow=row; live.chat=state.currentId; live.sending=!joined; live.with=modelNamed();
  live.id=joined?joined.id:name||newReplyId(); live.old=joined?joined.events:0;
  live.began=Date.now()-(joined?joined.age:0);
  _eventAt=live.began; showThinking(); _eventAt=0;
  setBusy(true); compactOrb(true);
  return _abortCtrl=new AbortController();
}
// Leaving a chat ends nothing but the reading of its reply, which goes on and is joined when the chat
// is opened again. It used to be stopped, and the chat that was opened had to wait for that.
function leaveReply(){
  if(!state.busy) return;
  _waitsKnown[openCard()?'add':'delete'](state.currentId);
  hangUp(); _abortCtrl=null; clearThinking(); setBusy(false); resetLive();
  _chatLeft=true; watchChats();
}
// Not while the message is on its way: hanging up could be faster than the message.
function hangUp(){ if(_abortCtrl&&!live.sending) _abortCtrl.abort(); }
// The message has got there after its chat was left. Only now can the list know of the chat.
function goOnAlone(ctrl){ ctrl.abort(); _chatLeft=true; watchChats(); }
function takeEvent(ev){
  // What was there before this page was is put together at once, as a saved chat is.
  const old=ev.n<=live.old;
  live.seen=ev.n||live.seen;
  _drawing=old; _eventAt=Math.min(Date.now(),live.began+(ev.at||0));   // `began` is a moment late, by what the answer took to get here
  // One event that can't be drawn must not cost the rest of the reply.
  try{ handle(ev); }catch(e){ console.error('Part of the reply could not be drawn:',e); }
  _drawing=false; _eventAt=0;
  if(old&&ev.n===live.old) scrollDown();
}
// Draws the reply until it is over, and tells how it went. Without a *response* it asks for one.
async function followReply(response, ctrl){
  const mine=live, out={ok:true,errorText:'',refused:false,undone:false};
  if(mine.stopping) ctrl.abort();   // Stop was pressed while the message was on its way: it hears the end itself
  for(let tries=0;;){
    try{
      if(!response) response=await fetch('/api/chat/events?chat='+encodeURIComponent(mine.chat)+'&reply='+encodeURIComponent(mine.id)+'&after='+mine.seen,{signal:ctrl.signal});
      if(!response.ok) throw new Error('This reply is no longer being written.');
      await readSSE(response,ev=>{
        if(live!==mine) return;
        const d=ev.data||{}; tries=0;
        // `refused`: the turn never began, so the saved chat doesn't have this message.
        if(ev.kind==='error'){ out.ok=false; out.errorText=String(d.text||''); out.code=d.code; out.refused=!!d.refused; }
        if(ev.kind==='end'){ out.undone=!!d.undone; if(d.undone||d.ending) out.ok=false; }
        takeEvent(ev);
      });
      return out;
    }catch(e){
      const gone=response&&!response.ok; response=null;
      if(ctrl.signal.aborted||gone||++tries>5) throw e;
      await new Promise(go=>setTimeout(go,tries*200));
    }
  }
}
async function joinReply(reply){
  const row=[...getThread().querySelectorAll('.msg-row.user')].pop(), ctrl=beginReply(row,reply), mine=live;
  try{
    const out=await followReply(null,ctrl);
    if(live!==mine) return;
    clearThinking();
    if(state.busy) finishTurn(out.ok,!out.undone);
    if(out.undone||out.refused) await reconcileCurrent();
  }catch(e){ await replyLost(ctrl,mine); }
}
// The connection broke and there was no way back to the reply. The chat is drawn as it is saved, and
// if the reply is still being written after all, that joins it.
async function replyLost(ctrl,mine){
  if(ctrl.signal.aborted||live!==mine) return;   // Stop and leaving the chat tidy up themselves
  setConnectionState('offline'); settleLiveBody(); clearThinking(); settleStaleTurnUI();
  setBusy(false); resetLive(); _abortCtrl=null;
  if(await reconcileCurrent()&&!state.busy) unqueue(true);
}
// A message that the gateway didn't take goes back into the box it came from, also when another chat
// has been opened since. *shown* is what the window showed when it was sent (see shownChat).
function giveBack(shown,text,presentation){
  const key=shown.empty?'new':shown.chat;
  if(key===_draftKey){ restoreComposerDraft(text,presentation); return; }
  const said=presentation.displayText!==undefined?presentation.displayText:_splitUserPayload(text).text;
  addToDraft(key,{text:said,files:(presentation.attachments||[]).filter(a=>a.path)});
}
// The same, said where the person is by now.
async function notSent(shown,text,presentation,why){
  if(shown.chat===state.currentId) await reconcileCurrent();
  giveBack(shown,text,presentation);
  const c=state.chats.find(c=>c.id===shown.chat);
  toast('Couldn’t send your message'+(c&&shown.chat!==state.currentId?' in \u201c'+plainTitle(c.title)+'\u201d':'')+'. '+(why?why+' ':'')+'What you wrote is back in the box'+(c&&shown.chat!==state.currentId?' there':'')+'.',true);
}

// ---- LIVE TURN --------------------------------------------------------------
// The reply being drawn. `toolRows` holds its rows by call id; `planned` is set once the plan is
// final; `seen` counts its events, and the first `old` of them were there before this page was.
// `sending`: the message is on its way, and the gateway hasn't said yet that it has it. `writing`
// and `quiet`: see `quietSoon`.
const newLive=()=>({chat:'',id:'',writing:null,quiet:0,word:0,heard:0,paused:null,sending:false,stopping:false,began:0,old:0,seen:0,row:null,body:null,raw:'',toolRows:new Map(),planBox:null,planned:false,thinking:null,thinkBox:null,stepThoughts:null,retrying:false,tokensIn:0,tokensOut:0});
let live=newLive();
let _liveRenderFrame=0;
let _liveLastPaint=0;
function resetLive(){
  if(_liveRenderFrame) clearTimeout(_liveRenderFrame);
  _liveRenderFrame=0; clearTimeout(live.quiet);
  live=newLive();
}
function ensureLiveAssistant(){
  if(live.row&&live.row.isConnected) return live.row;
  live.row=addAssistant();
  // Copy and Regenerate appear when the reply is finished: while it streamed
  // they looked ready, but Regenerate did nothing and Copy took half a reply.
  live.row.classList.add('live'); keepThinkingLast();
  return live.row;
}
function ensureLiveBody(){
  const body=document.createElement('div'); body.className='msg-body'; body.dir='auto';
  addPart(body); live.body=body; live.raw=''; return body;
}
// md() parses a whole document, so running it on a half-arrived reply makes the
// block structure flicker frame to frame: an unterminated ``` fence renders as
// wrapped prose until its closing fence lands and then collapses into a code
// block, a lone "-" or "#" is a paragraph for a frame before the rest of the
// line turns it into a list item or heading, and a table header is a paragraph
// until its |---| delimiter arrives. Each of those changes the answer's height
// while the viewport is pinned to the bottom, which is what made the page bob
// as it streamed. Complete the document before rendering it.
function completeStreamingMarkdown(src,final){
  const s=src||''; if(final) return s;
  const lines=_lines(s); let last=lines.pop();   // the line still being typed
  for(let i=0;i<lines.length;i++) if(_FENCE.test(lines[i])&&(i=_fenceEnd(lines,i))>=lines.length)
    return lines.concat(/^\s*(?:`+|~+)\s*$/.test(last)?[]:last.replace(/`+$/,'')).join('\n');
  // Hold it back while it is nothing but the start of a block marker or a fence. "1" is a
  // paragraph, "1." is a paragraph, "1. go" is a list item — rendering the first two and then
  // swallowing them is itself a height change, so nothing is shown until the line means something.
  if(/^\s*(?:[-*+>|]+|#{1,6}|\d+[.)]?|``.*|~~~.*|\\\[?|\$\$?)\s*$/.test(last)) last='';
  // A table is only a table once its |---| line is there in full; until then its header
  // would be a paragraph.
  const above=lines[lines.length-1]||'', first=!/^\s*\|/.test(above);
  if(/^\s*\|/.test(last)&&first) last='';
  else if(!first&&!/^\s*\|/.test(lines[lines.length-2]||'')&&/^[\s:|-]*$/.test(last)&&!(_TABLE_RULE.test(last)&&_splitRow(last).length===_splitRow(above).length)){ last=''; lines.pop(); }
  // Close what is open in it, so a phrase is bold, code or a link from its first word and does not
  // turn into one, with its markers in sight until then.
  last=last.replace(/(^|[^\\])\\$/,'$1').replace(/\s*`{2,}[\w+#.-]*$/,'');
  if((last.match(/`/g)||[]).length%2) last=last.endsWith('`')?last.slice(0,-1):last+'`';
  else{
    last=last.replace(/!\[[^\]]*(?:\](?:\([^)]*)?)?$/,'').replace(/(^|[^\\])\[([^\]]*)(?:\](?:\([^)]*)?)?$/,'$1$2').replace(/([^*])\*$/,'$1');
    if((last.match(/\*\*/g)||[]).length%2) last=/\*\*\s*$/.test(last)?last.replace(/\*\*\s*$/,''):last.trimEnd()+'**';
    else if(/(?:^|[\s(])\*[^\s*][^*]*$/.test(last)) last=last.trimEnd()+'*';
  }
  // Maths can take several lines. A $$ or \[ inside code is none.
  const all=lines.concat(last).join('\n');
  let from=lines.length; while(from&&lines[from-1].trim()&&!_FENCE.test(lines[from-1])) from--;
  const tail=lines.slice(from).concat(last).join('\n').replace(/`[^`]*`/g,'');
  const open=[['\\[','\\]'],['\\(','\\)']].find(([a,b])=>tail.lastIndexOf(a)>tail.lastIndexOf(b));
  if(open) return all.trimEnd()+open[1];
  return tail.split('$$').length%2?all:all.trimEnd()+'$$';
}
// What ended in the middle keeps the look it had on its way. Stopped in a bold word, a reply turned
// into "**Day 2: Bel". A number in brackets is whole, though: only on its way can it become a link.
function cutOff(said){ return completeStreamingMarkdown(said,/\]\s*$/.test(said)); }
function closeLastLine(row){
  const body=[...row.querySelectorAll('.assistant-content > .msg-body')].at(-1);
  if(!body?._raw||body.nextElementSibling?.matches('.msg-actions,.thinking-row')===false) return;
  paintBlocks(body,replyBlocks(body._raw,false,true)); fillCards(body);
}
// Only from the first block that changed. Drawing the whole reply again for every piece of text
// threw away the reader's selection and any click on a code block's Copy, and made a long reply
// slower with every line.
function paintBlocks(body,blocks){
  const old=body._blocks||[]; let same=0;
  while(same<old.length&&same<blocks.length&&old[same]===blocks[same]) same++;
  while(body.children.length>same) body.lastElementChild.remove();
  if(blocks.length>same) body.insertAdjacentHTML('beforeend',blocks.slice(same).join(''));
  body._blocks=blocks;
}
function paintLiveBody(final){
  _liveRenderFrame=0; _liveLastPaint=Date.now();
  if(!live.body||!live.body.isConnected) return;
  if(!final&&!live.planned) addPlanBlock(planSteps(live.raw));
  final=final===true;
  const raw=withCards(live.raw,!final), blocks=replyBlocks(raw,!final), card=final?-1:raw.lastIndexOf('```hud');
  paintBlocks(live.body,blocks); fillCards(live.body);
  // Copy and Regenerate belong to text; a reply that has only called tools has none yet.
  if(blocks.length) live.row.classList.remove('tool-only');
  // The numbers of a card take a while to arrive, and for that long nothing moved on the screen.
  const drawing=card>=0&&!raw.includes('```',card+6);
  if(drawing){ wait.what=/"(?:panel|type)"\s*:\s*"(?:bar|column|line|area|pie|donut|chart)/.test(raw.slice(card))?'Drawing a chart':'Making a card'; if(wait.phase!=='card') showStatus('card'); }
  else if(blocks.length) clearThinking();
  live.body.classList.toggle('cursor',!drawing); scrollDown();
  if(!final&&!drawing) quietSoon();
}
// Re-parsing and re-inserting the whole answer at 60fps is both wasteful and
// uneven on a long reply — a frame that overruns its budget lands the next one
// late, so the text advances in visible lurches. Roughly 18 repaints a second
// reads as continuous and leaves the main thread time to lay them out.
const LIVE_PAINT_MS=55;
function scheduleLiveBody(){
  if(_liveRenderFrame) return;
  const wait=Math.max(0,LIVE_PAINT_MS-(Date.now()-_liveLastPaint));
  _liveRenderFrame=setTimeout(()=>paintLiveBody(false),wait);
}
function flushLiveBody(){
  if(_liveRenderFrame){ clearTimeout(_liveRenderFrame); _liveRenderFrame=0; }
  paintLiveBody(true);
}
// The stretch of text being written is finished: a tool runs, a card opens, the reply ends.
function settleLiveBody(){
  finishThinking();
  const body=live.body; if(!body) return;
  flushLiveBody();
  body.classList.remove('cursor');
  // Kept as markdown for Copy. What held only a plan or a tool call has nothing to show.
  if(shownText(live.raw)||body.querySelector('.card-slot > *')) body._raw=live.raw; else body.remove();
  live.body=null; live.raw='';
}
function dropLiveBody(){
  if(_liveRenderFrame){ clearTimeout(_liveRenderFrame); _liveRenderFrame=0; }
  if(live.body) live.body.remove();
  live.body=null; live.raw='';
  if(live.row&&!live.row.querySelector('.msg-body')) live.row.classList.add('tool-only');
}
// The engine asked this step again and here is the new answer. Only the step goes: the whole reply
// used to be removed, with the tools it had already used and the thoughts that led to them.
function dropStep(){
  live.retrying=false; finishThinking(); dropLiveBody();
  const row=live.row, box=row&&thinkBoxOf(row), before=live.stepThoughts; live.stepThoughts=null;
  if(box&&before){
    box._said=box._said.slice(0,before.length); paintThoughts(box); box._ms=before.ms;
    if(before.length) labelThinkBox(box); else box.remove();
  }
  if(row&&[...row.querySelector('.assistant-content').children].every(el=>el.matches('.msg-actions,.thinking-row'))){ row.remove(); live.row=null; keepThinkingLast(); }
}
// The finished text of one step with its cards, live or saved.
function showAnswer(text){
  if(!live.body&&(shownText(text)||withCards(text).includes('```hud'))) ensureLiveBody();
  if(live.body){ live.raw=text; settleLiveBody(); }
}
// ---- WAITING FOR THE MODEL ----------------------------------------------------
// The wait before a local model's first word is mostly not thinking: a 21 GB model takes a minute
// to come off the disk, then it reads the chat. The line said "Thinking 51s" through all of it, so
// a model that was loading looked stuck, or slow. It names what is happening now: Ollama lists a
// model only once it is in memory, so "not listed yet" is loading and "listed, but silent" is
// reading. Each label is something that is really going on (see `showThinking`'s old verbs:
// "hello" was answered with "Reviewing…").
const wait={phase:'',spec:'',since:0,timer:0,again:false,told:false,waitsFor:'',size:0,chat:null,why:'',until:0,what:'',left:0,leftIn:''};
const LOAD_TIMES_KEY='cagentic_load_times';
function loadTimes(){ try{ return JSON.parse(localStorage.getItem(LOAD_TIMES_KEY))||{}; }catch(e){ return {}; } }
// When a load was last held up by something else. A model that takes four seconds was said to take
// "about 2m 6s" from the day on which it had to wait for the end of a long answer.
// And when it last waited for something that is no step of its own, such as the reply in another chat:
// the loading begins after that, and its clock with it.
const loadHeld=new Map(), loadWaited=new Map();
function noteHeld(spec,why,now){
  loadHeld.set(mbKey(spec),now); if(loadWaits(spec,why)) loadWaited.set(memKey(spec),now);
}
function noteLoadTime(spec,since,now){
  const key=mbKey(spec), seconds=(now-Math.max(since,loadHeld.get(key)||0))/1000;
  if(!spec||seconds<2) return;
  const all=loadTimes(); all[key]=Math.round(seconds);
  const keys=Object.keys(all); if(keys.length>30) delete all[keys[0]];
  try{ localStorage.setItem(LOAD_TIMES_KEY,JSON.stringify(all)); }catch(e){}
}
// Magnitude tries out what makes a model quickest here before it is used for the first time.
function firstLoad(spec){ return isBig(spec)&&!usualLoadTime(spec); }
function usualLoadTime(spec){ return loadTimes()[mbKey(spec)]||0; }
// Two things are steps of the loading itself. The line goes on naming the model, and they stand below it:
// for one message it read "Loading", "Starting Magnitude", "Making room in memory", "Starting Magnitude"
// and "Loading" within thirteen seconds, to somebody who had chosen a model and no Magnitude.
function loadStep(spec,why){
  return why==='engine'?(isBig(spec)?'Magnitude':'Ollama')+', which runs this model, is starting.':why==='room'?'Making room in memory first.':'';
}
// What a load is held up by, in the same words here, in the header and in the lists; "" while the
// model is on its way in.
function loadWaits(spec,why){
  // "Another model" and "an answer" left it open which, and for whom.
  const first=why==='load'&&[...mem.rows.values()].find(r=>r.state==='loading'&&r.waits_for!=='load'&&memKey(r.name)!==memKey(spec));
  const chats=why==='reply'?state.chats.filter(c=>c.mark==='answering'&&c.id!==state.currentId):[];
  return why==='load'?'Waiting for '+(first?modelTitle(first.name):'another model')+' to load'
    :why==='reply'?chats.length===1&&!state.busy?'Waiting for the reply in \u201c'+plainTitle(chats[0].title)+'\u201d':'Waiting for an answer to finish'
    :why==='program'?'Waiting for another program’s answer to finish'
    :why==='silent'?'Waiting for Ollama to answer':'';
}
// Behind another chat's reply, while its own model is loaded beside the one that writes there: then the
// loading is what it waits for. The chat named that reply, and the header above it said "Loading".
function loadsInLine(){ const row=wait.phase==='line'&&memRow(wait.spec); return !!row&&row.state==='loading'&&!row.waits_for; }
function waitLabel(){
  const beside=loadsInLine();
  if(beside||wait.phase==='loading') return loadWaits(wait.spec,beside?'':wait.waitsFor)
    ||'Loading '+modelTitle(wait.spec)+' into memory'+(wait.size?' ('+fmtSize(wait.size)+')':'');
  if(wait.phase==='reading'&&!wait.again) return 'Reading your message';
  if(wait.phase==='tool') return toolNow()?._tool.doing||'Working';
  // The other chat's name as the list has it: it can get one meanwhile.
  if(wait.phase==='line') return 'Waiting for the reply in \u201c'+plainTitle((state.chats.find(c=>c.id===wait.chat.id)||wait.chat).title)+'\u201d';
  if(/^(?:pause|again)$/.test(wait.phase)) return 'Trying again';
  if(wait.phase==='card') return wait.what;
  if(wait.phase==='writing') return live.writing?live.writing.doing:'Writing';
  return 'Thinking';
}
function toolNow(){ return [...live.toolRows.values()].find(row=>row.classList.contains('pending')&&!row._asking); }
function waitHint(seconds){
  const beside=loadsInLine(), phase=beside?'loading':wait.phase, why=beside?'':wait.waitsFor;
  if(phase==='loading'&&why==='silent') return 'It is open but doesn’t react. If it stays like this, quit Ollama and start it again.';
  if(phase==='line'&&seconds>=4) return 'Models on this computer answer one chat after the other.';
  if(/^(?:pause|again)$/.test(phase)) return wait.why;
  // Its connection can stay open with nothing behind it, for ten minutes. Ollama is asked by the gateway.
  if(/^(?:thinking|writing)$/.test(phase)&&live.heard&&isCloudModel(modelNamed())&&clock()-live.heard>=SILENT_MS)
    return 'Nothing has arrived for a while. It may still be thinking, or the connection was lost. You can stop it and try again.';
  if(phase==='writing'&&!live.writing&&seconds>=8) return 'If it’s writing a file, you’ll see it when it’s done.';
  if(phase==='loading'&&why==='load') return seconds>=4?'Models are loaded one after the other.':'';
  if(phase==='loading'&&why==='program') return 'This model is loaded as soon as that is done.';
  if(phase==='loading'&&seconds>=4) return loadStep(wait.spec,why)||(firstLoad(wait.spec)?'The first time can take a few minutes: Magnitude tries out what runs fastest here.'
    :seconds>=60&&!usualLoadTime(wait.spec)&&!(wait.size&&wait.size<4e9)?'Large models can take a few minutes.':'The next messages won’t wait for this.');
  if(phase!=='reading'||seconds<12||wait.again) return '';
  const row=memRow(wait.spec), toGo=mem.reading&&mem.reading.seconds_left;
  return (toGo>=10?'About '+(toGo<90?Math.round(toGo/10)*10+' seconds':Math.round(toGo/60)+' minutes')+' left. ':'')+
    (row&&/^partly/.test(memSlow(row))&&!memFine(row)?'Part of this model runs on the processor, because there is too little memory for all of it. That makes it slow.'
    :getThread().querySelectorAll('.msg-row.user').length>1?'It reads the whole chat before it answers.'
    :'The first message takes longest: the model reads Cagentic’s instructions too.');
}
function paintWait(){
  const row=live.thinking; if(!row) return;
  const left=wait.phase==='pause'?Math.ceil((wait.until-Date.now())/1000):0;
  if(wait.phase==='pause'&&left<1) return setWaitPhase('thinking');
  const loads=wait.phase==='loading'||loadsInLine(), seconds=(Date.now()-(loads&&loadSince(wait.spec)||wait.since))/1000, usual=loads&&!wait.waitsFor?usualLoadTime(wait.spec):0;
  if(loads) paintModelState();
  const label=row.querySelector('.thinking-label'), text=waitLabel();
  if(label.textContent!==text){
    // A step that is done in a blink is not announced: with many of them the line flickered.
    if(label.textContent&&wait.phase==='tool'&&Date.now()-wait.since<300) return;
    label.textContent=text;
    const busy=$('#busyLabel'); if(busy) busy.textContent=text+'…';
  }
  row.querySelector('.thinking-timer').textContent=left?'in '+fmtSeconds(left*1000):seconds<1?'':fmtSeconds(Math.floor(seconds)*1000)+(usual>seconds?' of about '+fmtSeconds(usual*1000):'');
  // What a step is about: "Running a command", then the command.
  const tool=wait.phase==='tool'&&toolNow(), about=row.querySelector('.thinking-about'), at=row.querySelector('.thinking-at');
  const call=wait.phase==='writing'&&live.writing, lines=call&&call.lines>4?call.lines.toLocaleString(UI_LANG)+' lines':'';
  // How much of it the model has read: 19 minutes of "Reading your message" looked like a hang.
  const readTo=wait.phase==='reading'&&seconds>=3&&mem.reading?Math.round(mem.reading.share*100)+'%':'';
  const what=tool&&tool.querySelector('.tsum')?.textContent||call&&call.summary||'', far=tool&&tool._at||lines||readTo, step=far?'\u00b7 '+far:'';
  if(about.textContent!==what) about.textContent=what;
  if(at.textContent!==step) at.textContent=step;
  const hint=row.querySelector('.thinking-hint'), more=waitHint(seconds);
  if(hint.textContent!==more){ hint.textContent=more; if(more) scrollDown(); }
}
function setWaitPhase(phase,since){
  if(wait.phase===phase) return;
  if(wait.phase==='loading'&&phase) noteLoadTime(wait.spec,wait.since,clock()); // '': stopped, or it failed
  wait.phase=phase; wait.since=since||clock();
  paintWait(); paintModelState();
}
// What the last look at the engines says about the model being waited for.
function syncWait(){
  if(!wait.phase||/^(?:thinking|tool|card|writing|again)$/.test(wait.phase)||wait.told) return;
  const row=memRow(wait.spec);
  if(row&&row.state==='loaded') setWaitPhase('reading');
  else if(memCan(wait.spec)&&mem.known) setWaitPhase('loading',memSince(wait.spec));
}
// The gateway loads the model before it asks it anything, and says so. That is worth more than
// what the last look at the engines says: it knows of a load that waits for something else.
function waitForModel(d){
  if(!live.thinking) return;
  if(wait.spec!==d.model) wait.since=clock(); // another one was chosen, and its load begins now
  else if(wait.waitsFor&&!loadsInLine()) noteHeld(d.model,wait.waitsFor,clock());
  wait.told=true; wait.spec=d.model; wait.waitsFor=d.waits_for||''; wait.size=d.size||(catalogRow(d.model)||{}).size||0; wait.chat={id:d.chat,title:d.title};
  // At the end of the line it says that it is this chat's turn, and nothing about its model.
  if(d.state==='ready'&&wait.phase!=='line') memHeard();
  setWaitPhase(d.state==='queued'?'line':d.state!=='ready'?'loading':wait.again?'thinking':'reading'); paintWait(); paintModelState();
}
// A service that takes no more for the moment is asked again by itself, and this line counts down
// to it. As notes in the chat, a long job would collect one for every pause.
function waitForService(d){
  wait.why=(d.text||'').replace(/ Trying again(?: in [^.]*)?\.$/,''); wait.until=clock()+d.wait*1000;
  setWaitPhase(d.wait?'pause':'again'); paintWait();
}
function stopWaiting(){
  if(wait.timer){ clearInterval(wait.timer); wait.timer=0; }
  if(!wait.phase) return;
  if(wait.phase==='loading'){ wait.left=Date.now(); wait.leftIn=state.currentId; }
  setWaitPhase(''); wait.again=false;
}
/* The one line at the end of a reply that says what is going on, whenever nothing is being written
   and nobody is asked anything. Its words change where they stand. There used to be three such
   lines in three places, so while a reply used tools the text jumped up and down with them. */
function statusLine(){
  if(!live.thinking){
    const t=live.thinking=document.createElement('div'); t.className='thinking-row';
    t.setAttribute('role','status'); t.setAttribute('aria-live','polite');
    // Before the first word it is where the reply will be: the mark, what is happening, for how
    // long, and, once it takes a while, one line on why.
    t.innerHTML=avatarHTML()+'<span class="thinking-text"><span class="thinking-main"><span class="thinking-label"></span><span class="thinking-about"></span><span class="thinking-at"></span><span class="thinking-timer" aria-hidden="true"></span></span><span class="thinking-hint"></span></span>';
  }
  keepThinkingLast(); clearInterval(wait.timer); wait.timer=setInterval(paintWait,250);
}
function showStatus(phase,since){ statusLine(); wait.again=true; setWaitPhase(phase,since); scrollDown(); }
// None of a tool call can be read while a model writes it, and a whole file takes it a minute or
// more: there was one sentence with a dot behind it, or "Thinking 12s" that didn't count on, as if
// it were stuck. Magnitude and the services say what is coming (`live.writing`). Ollama says
// nothing until it is complete, so there a silence means that.
const QUIET_MS=3000, SILENT_MS=45000;
function callsAreSilent(){ const spec=modelNamed(); return !!spec&&!isCloudModel(spec)&&!isBig(spec); }
function quietSoon(){
  clearTimeout(live.quiet);
  // The line of its thoughts counts on by itself, until a service is silent for too long to be a pause.
  const thinks=!live.writing&&!callsAreSilent()&&live.thinkBox;
  if(thinks&&!isCloudModel(modelNamed())) return;
  // Not at every breath of a model that takes seconds for a word.
  const from=clock(), mine=live, slow=Math.min(5000,from-(live.word||from)); live.word=from;
  live.quiet=setTimeout(()=>{
    if(mine!==live||!state.busy||!(live.writing||live.thinkBox||live.body&&!live.thinking)) return;
    if(live.thinkBox){ live.paused=live.thinkBox; finishThinking(true); }
    if(live.body) live.body.classList.remove('cursor');
    // A service that would have said so has gone back to thinking.
    showStatus(live.writing||callsAreSilent()?'writing':'thinking',from);
  },thinks?SILENT_MS:live.writing?600:Math.max(QUIET_MS,slow*3));
}
function showThinking(again){
  statusLine(); scrollDown();
  const spec=modelNamed(), row=memRow(spec);
  wait.spec=spec; wait.again=!!again; wait.told=false; wait.waitsFor=''; wait.size=(catalogRow(spec)||{}).size||0;
  const local=spec&&!isCloudModel(spec)&&(!isBig(spec)||!mem.known||mem.big);
  if(local&&!isBig(spec)&&(ollamaOff()||mem.ollama==='starting')) wait.waitsFor='engine';
  const phase=!local?'thinking':row&&row.state==='loaded'?'reading':'loading';
  // After a step it goes on "thinking", also while it reads what came back: one word, one clock.
  setWaitPhase(again&&phase==='reading'?'thinking':phase,local&&phase==='loading'?memSince(spec):0);
  if(local&&!_drawing) memPoll();
}
function clearThinking(){ stopWaiting(); if(live.thinking){live.thinking.remove();live.thinking=null;} }
// In the reply once there is one, in the column of its text.
function keepThinkingLast(){
  const t=live.thinking; if(!t) return;
  const row=live.row&&live.row.isConnected?live.row:null;
  t.classList.toggle('in-reply',!!row);
  if(row) row.querySelector('.msg-actions.reply').before(t); else getThread().appendChild(t);
}
// What the line under a reply is for: which model wrote it, and how fast. The speed counts writing
// only. It used to divide by the whole wait, loading included, so a 28 tokens/s model read
// "↓7.3k ↑82 · 28.4s · 3 tok/s" the first time anyone tried it.
function statsRow(s){
  const out=+s.output||0, writing=(+s.write_ms||0)/1000, speed=out>=20&&writing>=.2?out/writing:0;
  const parts=[], facts=[];
  if(s.model) parts.push(modelTitle(s.model));
  if(speed) parts.push((speed<10?speed.toFixed(1):Math.round(speed))+' tokens/s');
  if(s.seconds>=1) parts.push(fmtSeconds(s.seconds*1000));
  /* spent is null when the model has no known rate — show nothing rather than implying the
     turn was free. */
  if(s.cost&&s.cost.spent>0) parts.push(fmtCost(s.cost.spent)+(s.cost.saved>=0.005?' (saved '+fmtCost(s.cost.saved)+')':''));
  const read=(+s.input||0)+(+s.cache_read||0)+(+s.cache_write||0);
  if(read) facts.push('Read '+read.toLocaleString(UI_LANG)+' tokens'+(s.cache_read?', '+(+s.cache_read).toLocaleString(UI_LANG)+' of them from the cache':''));
  if(out) facts.push('Wrote '+out.toLocaleString(UI_LANG)+' tokens'+(writing>=.2?' in '+writing.toFixed(1)+' s':''));
  if(s.cost&&s.cost.helpers>0) facts.push('Helpers cost '+fmtCost(s.cost.helpers)+' of it');
  if(s.load_ms>=1000) facts.push('Loading the model took '+fmtSeconds(s.load_ms));
  if(s.model) facts.push(s.model.replace(/^ollama:/,''));
  if(!parts.length) return null;
  const row=document.createElement('div'); row.className='done-stats'; row.title=facts.join('\n');
  row.innerHTML=parts.map(esc).join('<span class="ds-sep">·</span>');
  return row;
}
function placeStats(reply,stats){
  const actions=reply&&reply.querySelector('.msg-actions.reply');
  if(actions) actions.append(stats); else (reply||getThread()).appendChild(stats);
}
function handle(ev){
  const k=ev.kind, d=ev.data||{};
  if(!_drawing) voiceReads(k,d);
  if(k==='model'){ waitForModel(d); return; }
  if(k==='answered'){
    // In another window, if the card is still open here.
    const box=[...getThread().querySelectorAll('.perm-box:not(.decided)')].find(b=>b._prompt===d.id);
    if(box) box._answered(d.answer);
    // The time it took to answer is not the step's, also for a page that comes later.
    else if(wait.phase==='tool'){ wait.since=clock(); paintWait(); }
    return;
  }
  live.heard=clock();
  if(!_drawing&&/^(?:delta|assistant|narration|thinking|tool_call)$/.test(k)) memHeard();
  // The waiting line ends with the first word that can be seen (`paintLiveBody`), a card, or the
  // reply. Everything else happens above it.
  if(k==='assistant'||k==='narration'||k==='error'||k==='done') clearThinking();
  // Every step of a turn starts with one. After a tool has run, a local model reads the result for
  // seconds or minutes, and the screen showed nothing at all.
  if(k==='context'&&state.busy&&live.row&&wait.phase!=='thinking') showThinking(true);
  if(k!=='thinking'&&k!=='chat_titled'){ finishThinking(); live.paused=null; }
  if(k!=='writing'&&k!=='chat_titled'){ live.writing=null; clearTimeout(live.quiet); if(k!=='delta'&&k!=='thinking') live.word=0; }
  if(live.retrying&&!['info','warn','error','compact','chat_titled'].includes(k)) dropStep();
  if(k==='user'){
    if(d.id&&live.userRow) live.userRow._id=d.id;
  } else if(k==='versions'){ placeVersions(d);
  } else if(k==='delta'){
    if(!live.body) ensureLiveBody();
    live.raw+=d.text||'';
    live.tokensOut+=Math.round((d.text||'').length/4);
    scheduleLiveBody();
  } else if(k==='assistant'||k==='narration'){
    // `narration` is what a model says before it uses a tool when replies aren't streamed. It was
    // left out here, and there after a reload.
    const txt=(d.text||'');
    showAnswer(txt);
    if(state.voiceOut&&!vc.on&&!_drawing){ const p=plain(txt.replace(/\n## (?:Sources|Pages read)\n\n(?:- \[\d+\] .*(?:\n|$))+$/,'')); if(p) speak(p); }
  } else if(k==='thinking'){
    liveThinking(d);
  } else if(k==='plan'){
    addPlanBlock(d.steps||[],true);
  } else if(k==='writing'){
    // Shown when it takes longer than a blink: most calls are one line.
    const first=!live.writing; live.writing=d; if(first&&wait.phase!=='writing') quietSoon();
  } else if(k==='tool_call'){
    // Text still open here was the call itself, written out by a model without tool support:
    // anything meant for the reader has arrived as `assistant` by now.
    dropLiveBody(); addToolRow(d); showStatus('tool');
  } else if(k==='tool_result'){
    const row=toolRowFor(d); if(row) finishToolRow(row,d);
    if(state.busy) showStatus(toolNow()?'tool':'thinking');
    if(/_async$/.test(d.name)) lookBeside();
    if(d.name==='config_set') mbRefreshSettings();   // the name the greeting says
  } else if(k==='tool_progress'){
    // "Asking a helper" stood there for minutes, and nothing said whether it got anywhere.
    const row=live.toolRows.get(d.id); if(row){ row._at=d.text; if(live.thinking) paintWait(); }
  } else if(k==='permission'){ if('answer' in d) addPart(planCard(d.plan,d.answer==='yes')); else{ showPermission(d); lookBeside(); }
  } else if(k==='question'){ showQuestion(d,'answer' in d); lookBeside();
  } else if(k==='context'){
    // Used to arrive as an `info` message reading "sending ~N tokens to <model>", which this
    // had to recognise by its wording to keep out of the transcript. It is a number now.
    live.tokensIn=+d.used||0; live.stepThoughts=null;
    showContextMeter(d);
  } else if(k==='compact'){
    // `turn` counts the person's messages; null means the model reads the whole chat again.
    markSummary(d.turn==null?null:getThread().querySelector('.msg-row.user[data-idx="'+(+d.turn)+'"]'));
  } else if(d.topic==='attached'){
    // The message itself shows its files; the terminal has only this line.
  } else if(k==='info'||k==='warn'){
    // `restart`: this step is being asked again. What it wrote stays until the new answer
    // arrives; when that fails too, half an answer is better than none.
    if(d.restart){ live.retrying=true; finishThinking(); if(!live.thinking) showThinking(!!live.row); }
    else { live.retrying=false; settleLiveBody(); }
    if('wait' in d){ waitForService(d); return scrollDown(); }
    const note=addTurnNote(d);
    if(note&&d.restart&&live.body) live.body.before(note);
    keepThinkingLast();
  } else if(k==='error'){
    live.retrying=false; settleLiveBody();
    // A refused message isn't in the chat: `send` and `streamEdit` say why, where it went back to.
    if(!d.refused) addEnding({how:'failed',text:d.text||'Something went wrong. Try again.',code:d.code});
  } else if(k==='widget'){
    renderWidget(d);
  } else if(k==='chat_titled'){
    if(_drawing) return;   // the list this page got has the name it has by now
    // A new chat joins the sidebar as soon as its first message is sent, under its first words.
    // This comes again when the model has thought of a name, which can take as long as it loads.
    const known=state.chats.find(c=>c.id===d.id); listsChanged();
    if(known) known.title=d.title;
    else state.chats.unshift({id:d.id,title:d.title,updated_at:Date.now()/1000,turns:1,project_id:d.project_id||''});
    if(d.id===state.currentId) setConversationTitle(d.title);
    renderSessions();
    return;
  } else if(k==='done'){
    settleLiveBody();
    // The gateway's own count of the reasoning: a chat opened again shows that number.
    const box=live.row&&thinkBoxOf(live.row); if(box&&d.thinking_ms){ box._ms=d.thinking_ms; labelThinkBox(box); }
    // `stats` is this turn alone; `usage` is the session's running total, which read like a
    // per-turn cost while silently growing every turn.
    const stats=statsRow(d.stats||{...(d.turn_usage||{}),cost:d.cost});
    if(stats) placeStats(live.row,stats);
    addEnding(d.ending);
  } else if(k==='end'&&!d.undone){
    settleLiveBody(); addEnding(d.ending);   // stopped in another window
  }
  scrollDown();
}
// Clipboard helper that survives a non-secure origin (the gateway is plain
// http on localhost, where navigator.clipboard is available in Chrome but not
// everywhere) — falls back to a hidden textarea + execCommand.
// *html* is the same text for a program that shows formatting. Word, a mail and Notion take that
// one, and a table arrives as a table there, not as bars and dashes. An editor takes the text.
function copyText(text,html){
  // Refused in some windows (no permission, or not in front), where the older way still works.
  if(!navigator.clipboard||!window.isSecureContext) return copyBySelection(text,html);
  const as=(type,what)=>new Blob([what],{type}), both=html&&window.ClipboardItem&&navigator.clipboard.write;
  return (both?navigator.clipboard.write([new ClipboardItem({'text/plain':as('text/plain',text),'text/html':as('text/html',html)})])
    :navigator.clipboard.writeText(text)).catch(()=>copyBySelection(text,html));
}
function copyBySelection(text,html){
  return new Promise((resolve,reject)=>{
    try{
      const ta=document.createElement('textarea'), was=document.activeElement;
      ta.value=text; ta.setAttribute('readonly','');
      ta.style.cssText='position:fixed;top:-1000px;opacity:0';
      if(html) ta.addEventListener('copy',e=>{ e.preventDefault(); e.stopPropagation(); e.clipboardData.setData('text/plain',text); e.clipboardData.setData('text/html',html); });
      document.body.appendChild(ta); ta.select();
      const ok=document.execCommand('copy');
      document.body.removeChild(ta); if(was) was.focus({preventScroll:true});
      ok?resolve():reject(new Error('copy rejected'));
    }catch(err){ reject(err); }
  });
}
// The page's HTML without what only this page knows: its classes, colours, buttons and boxes.
function cleanHTML(...from){
  const box=document.createElement('div'); box.append(...from);
  box.querySelectorAll('.pn-card:not([data-kind="sent"]) > .pn-body').forEach(b=>b.replaceChildren(cardTable(b.parentElement)));
  box.querySelectorAll('input[type="checkbox"]').forEach(c=>c.replaceWith(c.checked?'\u2611 ':'\u2610 '));
  box.querySelectorAll('button,svg,input,.cb-head,.sr-only,img:not([src^="http"])').forEach(el=>el.remove());
  box.querySelectorAll('.user-message-text').forEach(el=>{ const p=document.createElement('p'); p.innerHTML=el.innerHTML.replace(/\n/g,'<br>'); el.replaceWith(p); });
  box.querySelectorAll('*').forEach(el=>{
    const side=el.style.textAlign;
    for(const name of el.getAttributeNames()) if(!/^(href|src|alt|start|colspan|rowspan)$/.test(name)) el.removeAttribute(name);
    if(el.matches('table')) el.style.borderCollapse='collapse';
    else if(el.matches('th,td')) el.style.cssText='border:1px solid #999;padding:4px 8px;text-align:'+(side||'left');
    else if(el.matches('pre,code')) el.style.cssText='font-family:Consolas,Menlo,monospace'+(el.matches('pre')?';white-space:pre-wrap':'');
  });
  box.querySelectorAll('div,span').forEach(el=>el.replaceWith(...el.childNodes));
  return box.innerHTML;
}
function replyHTML(row){ return cleanHTML(...[...row.querySelectorAll('.msg-body')].flatMap(b=>[...b.cloneNode(true).childNodes])); }
// Copied with the mouse, a sentence took the page's colours along: out of the dark look it arrived
// in Word as white on black, and a code block brought its label and "Copy" with it.
document.addEventListener('copy',e=>{
  const sel=getSelection(); if(e.defaultPrevented||!sel.rangeCount||sel.isCollapsed||inUse(e.target)) return;
  const range=sel.getRangeAt(0), inside=range.commonAncestorContainer, at=inside.nodeType===1?inside:inside.parentElement;
  if(!log.contains(at)) return;
  e.preventDefault(); e.clipboardData.setData('text/plain',sel.toString());
  if(at.closest('pre')) return;   // code is text, and its lines would run together
  // Half a list is a list too: what the selection stands in comes along, up to the message.
  let part=range.cloneContents();
  for(let el=at;el&&el!==log&&!el.matches('.msg-body,.msg-row,.j-thread');el=el.parentElement){ const shell=el.cloneNode(false); shell.append(part); part=shell; }
  e.clipboardData.setData('text/html',cleanHTML(part));
});
function flashBtn(btn, done, revert){
  // Only the label changes. Setting the button's textContent wiped its icon,
  // so after one copy the button was a bare word for the rest of the session.
  const label=btn.querySelector('span')||btn, icon=btn.querySelector('use');
  const original=label.textContent, ok=done==='Copied';
  label.textContent=done; btn.classList.add('did-copy');
  if(icon&&ok) icon.setAttribute('href','#i-check');
  setTimeout(()=>{ label.textContent=revert||original; btn.classList.remove('did-copy'); if(icon) icon.setAttribute('href','#i-copy'); },1400);
}
log.addEventListener('click',e=>{
  const btn=e.target.closest('.cb-copy'); if(!btn) return;
  const block=btn.closest('.codeblock');
  // Prefer the stashed raw source: textContent of a highlighted <code> is the
  // same string today, but only because every span is inline — don't rely on it.
  const raw=block.dataset.raw!==undefined ? block.dataset.raw
    : (block.querySelector('pre code').textContent||'');
  copyText(raw).then(()=>flashBtn(btn,'Copied','Copy')).catch(()=>flashBtn(btn,'Failed','Copy'));
});

// ---- VOICE OUTPUT (TTS) -----------------------------------------------------
let voices=[];
function loadVoices(){ voices=window.speechSynthesis ? speechSynthesis.getVoices() : []; populateVoiceSelect(); }
if(window.speechSynthesis){ speechSynthesis.onvoiceschanged=loadVoices; loadVoices(); }
// Auto was one British voice for everything, so a reply in Turkish or German was read out as if it
// were English. The letters tell the language, or else its commonest words, or else this device.
const _LETTERS=[['ja',/[\u3040-\u30ff]/],['ko',/[\uac00-\ud7af]/],['zh',/[\u4e00-\u9fff]/],['ru',/[\u0400-\u04ff]/],['el',/[\u0370-\u03ff]/],
  ['ar',/[\u0600-\u06ff]/],['he',/[\u0590-\u05ff]/],['hi',/[\u0900-\u097f]/],['th',/[\u0e00-\u0e7f]/]];
const _COMMON={en:'the and you is of to that with for this are can it in',de:'der die das und ist nicht ich sie mit ein eine für auf zu den',
  fr:'le la les et est vous que pour dans un une des pas sur je',es:'el la los y es que para con una por no las del en se',it:'il la che di e per una sono con non del le si in è',
  pt:'o a os e que para com uma não do da em se um são',nl:'de het een en van is dat je niet met voor op zijn te ook',tr:'ve bir bu için ile da de çok daha ne gibi olarak var değil mi',
  pl:'i w na z że się nie do jest to jak o od przez dla',sv:'och att det är en som på för med inte jag av ett den du'};
function languageOf(text){
  const some=String(text||'').slice(0,1500), letters=(some.match(/\p{L}/gu)||[]).length;
  for(const [lang,re] of _LETTERS) if((some.match(new RegExp(re.source,'g'))||[]).length>letters*.3) return lang;
  const words=some.toLowerCase().match(/\p{L}+/gu)||[]; let best='', most=1;
  for(const lang in _COMMON){ const set=new Set(_COMMON[lang].split(' ')), n=words.filter(w=>set.has(w)).length; if(n>most&&n>words.length*.1){ best=lang; most=n; } }
  return best||voiceHome();
}
function voiceHome(){ return (navigator.language||'en').slice(0,2).toLowerCase(); }
function speaks(v){ return v.lang.slice(0,2).toLowerCase(); }
// An online voice sends what it reads to the company that makes it, so it is never picked by itself.
function isOnlineVoice(v){ return v.localService===false; }
function pickVoice(text){
  if(state.voiceName){ const v=voices.find(v=>v.name===state.voiceName); if(v) return v; }
  const own=voices.filter(v=>!isOnlineVoice(v)), lang=languageOf(text), fits=own.filter(v=>speaks(v)===lang);
  if(lang==='en'){ const uk=fits.filter(v=>/en.GB/i.test(v.lang)); if(uk.length) return uk.find(v=>/\bmale|daniel|arthur|george/i.test(v.name))||uk[0]; }
  return fits.find(v=>v.lang===navigator.language)||fits.find(v=>v.default)||fits[0]||own.find(v=>v.default)||own.find(v=>speaks(v)===voiceHome())||own[0]||null;
}
function speak(text){
  if(!window.speechSynthesis) return;
  const run=++_speechRun;
  speechSynthesis.cancel();
  const chunks=[]; let rest=String(text||'').trim();
  while(rest){
    let cut=Math.min(600,rest.length);
    if(cut<rest.length){ const boundary=Math.max(rest.lastIndexOf('. ',cut),rest.lastIndexOf(' ',cut)); if(boundary>240) cut=boundary+1; }
    chunks.push(rest.slice(0,cut).trim()); rest=rest.slice(cut).trim();
  }
  const voice=pickVoice(text); let at=0;
  if(!voice&&voices.length) return;   // only online ones, and none of them was chosen
  const next=()=>{
    if(run!==_speechRun||at>=chunks.length){ window.__jSpeak=false; return; }
    const u=new SpeechSynthesisUtterance(chunks[at++]); if(voice) u.voice=voice;
    u.rate=parseFloat(prefs.voiceRate)||1; u.pitch=0.9; u.onend=next; u.onerror=()=>{window.__jSpeak=false;};
    window.__jSpeak=true; speechSynthesis.speak(u);
  };
  next();
}
let _speechRun=0;
// The voice went on with the last reply after the next message was sent, another chat was opened or
// Esc was pressed. Only switching the whole setting off ended it.
function hush(){ voiceQuiet(); _speechRun++; window.__jSpeak=false; if(window.speechSynthesis) speechSynthesis.cancel(); }
function populateVoiceSelect(){
  const sel=$('#setVoice'); if(!sel) return;
  // Every voice, this device's language first. Only the English ones used to be listed, so
  // someone who chats in Dutch could not pick the Dutch voice they have.
  const mine=voiceHome(), rank=v=>speaks(v)===mine?0:speaks(v)==='en'?1:2, groups=new Map();
  let named=null; try{ named=new Intl.DisplayNames(['en'],{type:'language',languageDisplay:'standard'}); }catch(e){}
  const inWords=tag=>{ try{ return named.of(tag.replace('_','-'))||tag; }catch(e){ return tag; } };
  for(const v of voices){ const k=inWords(v.lang); if(!groups.has(k)) groups.set(k,[]); groups.get(k).push(v); }
  sel.innerHTML='<option value="">Auto</option>'+
    [...groups].sort((a,b)=>rank(a[1][0])-rank(b[1][0])||a[0].localeCompare(b[0]))
      .map(([k,list])=>'<optgroup label="'+esc(k)+'">'+list.sort((a,b)=>isOnlineVoice(a)-isOnlineVoice(b)||a.name.localeCompare(b.name))
        .map(v=>'<option value="'+esc(v.name)+'">'+esc(v.name+(isOnlineVoice(v)?', online':''))+'</option>').join('')+'</optgroup>').join('');
  $('#stVoiceOnline').hidden=!voices.some(isOnlineVoice);
  sel.value=state.voiceName||'';
}

// ---- VOICE INPUT (STT) ------------------------------------------------------
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let recog=null, recognizing=false;
let _dictationBase='', _dictationStart=0, _dictationEnd=0;
function setVoiceInputState(active){
  recognizing=active; const mic=$('#micBtn'); mic.classList.toggle('listening',active); $('#cmdBox').classList.toggle('listening',active);
  if(active) mic.title='Listening\u2026'; else if(mic.title==='Listening\u2026') keyTitle(mic,'Voice input');
  document.body.classList.toggle('listening',active);
}
function announceVoiceError(message,action){
  const status=$('#responseStatus'); if(status) status.textContent=message;
  // Say it where it can be seen: this used to change only a tooltip.
  toast(message,true,action);
  setTimeout(()=>{ if(status&&status.textContent===message) status.textContent=''; },3000);
}
// Where the system has no dictation of its own, Cagentic's works after a download.
function voiceOffer(){ return vc.status&&vc.status.supported&&window.isSecureContext?{label:'Set up',run:voiceSetUp}:undefined; }
// What to do about it. "Microphone access was denied." left everybody to find out where.
function micNotAllowed(){
  if(!window.isSecureContext) return 'Your phone\u2019s browser doesn\u2019t allow the microphone at this address. Use the microphone key on its keyboard instead.';
  const where=!IS_DESKTOP?'in your browser, beside this page’s address'
    :IS_MAC?'in System Settings, under Privacy & Security, Microphone'
    :/Win/.test(navigator.platform)?'in Windows Settings, under Privacy & security, Microphone':'in your computer’s settings';
  return 'Cagentic isn’t allowed to use the microphone. You can allow it '+where+'.';
}
const WINDOWS_APP=()=>IS_DESKTOP&&/Win/.test(navigator.platform);
// Edge's own recognition mostly isn't there in the app's window, and "Voice input couldn’t reach the
// speech service" was the end of it. What Windows has of its own writes into every text box.
function noVoiceHere(){
  return WINDOWS_APP()?'Voice input doesn’t work in this window. Press the Windows key and H to dictate instead.':'Voice input isn\u2019t available in this window.';
}
if(!SR){
  // No speech engine in this window (some desktop web views have none). Say so
  // on the button instead of offering a control that can only fail.
  const mic=$('#micBtn'); mic.classList.add('unavailable'); mic.setAttribute('aria-disabled','true');
  mic.title='Voice input isn\u2019t available in this window';
}
if(SR){
  recog=new SR(); recog.interimResults=true; recog.continuous=false;
  recog.onstart=()=>setVoiceInputState(true);
  recog.onend=()=>setVoiceInputState(false);
  recog.onerror=e=>{
    setVoiceInputState(false); if(e.error==='aborted') return;   // see dropDictation
    announceVoiceError({'not-allowed':micNotAllowed(),'audio-capture':'No microphone was found.','no-speech':'Nothing was heard. Try again.',
      'service-not-allowed':noVoiceHere(),'language-not-supported':noVoiceHere(),'network':WINDOWS_APP()?noVoiceHere():'Voice input couldn’t reach the speech service.'}[e.error]||'Voice input stopped. You can keep typing.',/service|language|network/.test(e.error)?voiceOffer():undefined);
    if(WINDOWS_APP()) input.focus();   // where the dictation of Windows writes to
  };
  recog.onresult=e=>{
    let txt=''; for(let i=0;i<e.results.length;i++) txt+=e.results[i][0].transcript;
    const left=_dictationBase.slice(0,_dictationStart), right=_dictationBase.slice(_dictationEnd);
    const before=left&&!/\s$/.test(left)?' ':''; const after=right&&!/^\s/.test(right)?' ':'';
    input.value=left+before+txt.trim()+after+right; autoGrow(); syncComposerState(); scheduleDraftSave();
    if(e.results[e.results.length-1].isFinal) input.focus();
  };
}
// The words still being recognised belong to a message that has gone, or to the chat that was
// left: they came back into the box after sending.
function dropDictation(){ if(vc.dictating) voiceEnd(); else if(recognizing&&recog) recog.abort(); }
// With voice chat on this computer, its own ears write what is said, and nothing goes to anybody.
function toggleMic(){
  if(vc.on) return;
  if(vc.dictating){ voiceEnd(); return; }
  // Known since the page opened: asked for here, the first words were said to nobody.
  if(!recognizing&&vc.status&&vc.status.installed){ voiceDictate(); return; }
  if(!SR){ toast(noVoiceHere(),true,voiceOffer()); input.focus(); return; }
  if(recognizing){ recog.stop(); } else {
    _dictationBase=input.value; _dictationStart=input.selectionStart??input.value.length; _dictationEnd=input.selectionEnd??_dictationStart;
    // It always listened for English, whatever the person speaks.
    recog.lang=navigator.language||'en-US';
    try{ recog.start(); }catch(e){ setVoiceInputState(false); announceVoiceError('Voice input couldn’t start. You can keep typing.'); }
  }
}

// ---- CONFIRM DIALOG ---------------------------------------------------------
let _confirmCb=null;
// A confirmation names what it is about and puts the action on its button:
// "Delete chat?" / "Delete chat", not "Confirm" / "Delete".
function showConfirm(msg,cb,opts={}){
  _confirmCb=cb;
  // "This computer" is the phone to somebody who holds one.
  $('#confirmMsg').textContent=IS_REMOTE&&theComputer.name?msg.replace(/\bthis computer\b/g,()=>theComputer.name):msg;
  $('#confirmTitle').textContent=opts.title||'Are you sure?';
  const ok=$('#confirmOk'); ok.textContent=opts.ok||'Delete';
  ok.className=opts.danger===false?'btn-primary':'btn-danger';
  $('#confirmCancel').textContent=opts.cancel||'Cancel';
  openDialog('#confirmModal','#confirmCancel');
}
$('#confirmOk').onclick=()=>{ const go=_confirmCb; _confirmCb=null; closeDialog('#confirmModal'); if(go) go(); };
$('#confirmCancel').onclick=()=>{ closeDialog('#confirmModal'); _confirmCb=null; };
$('#confirmClose').onclick=()=>{ closeDialog('#confirmModal'); _confirmCb=null; };
$('#confirmModal').addEventListener('click',e=>{ if(e.target.id==='confirmModal'){ closeDialog('#confirmModal'); _confirmCb=null; } });

// ---- CONTEXT MENU (⋮) -------------------------------------------------------
let _ctxChatId=null, _projCtxId=null, _ctxMode='chat', _ctxOpener=null;
function positionCtxMenu(menu,event){
  // Under the button that opened it; at the pointer for a right-click, which comes without a type.
  const anchor=event.currentTarget?.getBoundingClientRect(), button=event.type==='click'&&anchor;
  const x=button?anchor.left:event.clientX;
  const y=button?anchor.bottom+4:event.clientY;
  menu.style.left=Math.max(8,Math.min(x,window.innerWidth-menu.offsetWidth-8))+'px';
  menu.style.top=Math.max(8,Math.min(y,window.innerHeight-menu.offsetHeight-8))+'px';
}
// A second press on the same button closes it again.
function _ctxToggles(e){
  if(e.type!=='click'||!_ctxOpener||_ctxOpener!==e.currentTarget) return false;
  hideCtx(); return true;
}
// The menu's opener is the "..." button, so focus returns to it; a right-click
// passes the same button for the row that was clicked.
function _ctxOpen(opener){
  if(_ctxOpener&&_ctxOpener!==opener) _ctxOpener.setAttribute('aria-expanded','false');
  _ctxOpener=opener||null;
  $('#ctxMenu').setAttribute('aria-label',opener===$('#computerBtn')?'Your computers':'Chat actions');
  if(_ctxOpener&&_ctxOpener.hasAttribute('aria-expanded')) _ctxOpener.setAttribute('aria-expanded','true');
}
function chatMenuItemsHTML(chatId){
  const chat=state.chats.find(c=>c.id===chatId);
  const filed=!!(chat&&chat.project_id&&state.projects.some(p=>p.id===chat.project_id));
  return '<button class="ctx-item" type="button" role="menuitem" data-action="rename"><svg class="ico sm" aria-hidden="true"><use href="#i-edit"/></svg> Rename</button>'+
    '<button class="ctx-item" type="button" role="menuitem" data-action="project"><svg class="ico sm" aria-hidden="true"><use href="#i-folder"/></svg> '+(filed?'Move to another project':'Add to project')+'</button>'+
    // A filed chat could be moved but never taken back out, though the gateway
    // has always had the route for it.
    (filed?'<button class="ctx-item" type="button" role="menuitem" data-action="unfile"><svg class="ico sm" aria-hidden="true"><use href="#i-close"/></svg> Remove from project</button>':'');
}
function showCtx(e,chatId){
  if(_ctxToggles(e)) return;
  _ctxChatId=chatId; _ctxMode='chat';
  _ctxOpen(e.currentTarget);
  const m=$('#ctxMenu');
  m.innerHTML=chatMenuItemsHTML(chatId)+
    '<div class="ctx-sep"></div>'+
    '<button class="ctx-item ctx-danger" type="button" role="menuitem" data-action="delete"><svg class="ico sm" aria-hidden="true"><use href="#i-trash"/></svg> Delete</button>';
  m.classList.remove('hidden');
  positionCtxMenu(m,e);
  requestAnimationFrame(()=>m.querySelector('.ctx-item')?.focus());
}
/* ---- THE PERSON'S OTHER COMPUTERS (on a phone) ----
   Each computer has its own Cagentic at its own address, paired on its own. Switching is opening that
   address, so nothing of one (a chat, a draft, a reply on its way) can end up in the other. The list
   is the computer's; the last one is kept here for when this computer doesn't answer. */
const COMPUTERS_KEY='cagentic_computers';
let _computers=null, theComputer={name:'',system:''};
// The computer that answers, as it says itself. Everything that names it goes by this.
function setComputer(computer){
  if(!computer||!computer.name) return;
  theComputer=computer;
  $('#mbTabRec').textContent=computer.system==='mac'?'For this Mac':'For this PC';
  if(!IS_REMOTE) return;
  $('#modelsTitle').textContent='Models on '+computer.name;
  drawComputers();
}
function goToComputer(url,name){
  // Until the other one answers, this page stays as it is, and looked as if nothing had been tapped.
  toast('Opening '+name+'\u2026 Until then you are still on '+(theComputer.name||'this one')+'.');
  location.href=url;
}
function computerNow(){ return theComputer.name||(_computers&&_computers.name)||''; }
function otherComputers(){
  if(!IS_REMOTE) return [];
  if(!_computers) try{ _computers=JSON.parse(localStorage.getItem(COMPUTERS_KEY)||'null'); }catch(e){}
  return ((_computers&&_computers.others)||[]).filter(c=>c&&/^http:\/\/[\d.]+:\d+$/.test(c.url));
}
function drawComputers(){
  const others=otherComputers();
  $('#computerBtn').hidden=!others.length;
  $('#computerName').textContent=computerNow();
  // In sight while you write, or a message goes to the PC that was meant for the Mac.
  $('#msWhere').textContent=others.length?computerNow():'';
}
async function loadComputers(){
  if(!IS_REMOTE) return;
  try{
    const found=await api('/api/computers'), before=otherComputers();
    // One that is asleep stays in the list: waking it is easier than finding its address again.
    const there=new Set(found.others.map(c=>c.url));
    _computers={name:found.name,others:[...found.others,...before.filter(c=>!there.has(c.url)).map(c=>({...c,away:true}))].slice(0,12)};
    localStorage.setItem(COMPUTERS_KEY,JSON.stringify(_computers));
  }catch(e){}
  drawComputers();
}
function showComputers(e){
  if(_ctxToggles(e)) return;
  _ctxMode='computer'; _ctxOpen(e.currentTarget);
  const others=otherComputers(), twice=c=>c.name===computerNow()||others.some(o=>o!==c&&o.name===c.name);
  const m=$('#ctxMenu'), tick='<svg class="ico sm ctx-tick" aria-hidden="true"><use href="#i-check"/></svg>';
  m.innerHTML='<button class="ctx-item" type="button" role="menuitemradio" aria-checked="true" data-action="here"><span>'+esc(computerNow())+'</span>'+tick+'</button>'+
    others.map(c=>'<button class="ctx-item" type="button" role="menuitemradio" aria-checked="false" data-action="computer" data-url="'+esc(c.url)+'" data-name="'+esc(c.name)+'"><span>'+esc(c.name)+
      (twice(c)?' <small>'+esc(c.url.replace(/^http:\/\/|:\d+$/g,''))+'</small>':'')+
      (c.away?' <small>not answering</small>':'')+'</span>'+tick+'</button>').join('');
  m.classList.remove('hidden');
  positionCtxMenu(m,e);
  requestAnimationFrame(()=>m.querySelector('.ctx-item')?.focus());
}
$('#computerBtn').onclick=e=>{ e.stopPropagation(); showComputers(e); };
drawComputers();
// Set when "New project" is picked from the Add to project dialog: the chat that
// dialog was opened for goes into the project once it exists. Without it the
// project was made empty and the chat stayed where it was.
let _newProjectForChat=null;
function showNewProjectModal(forChat=null){
  _newProjectForChat=forChat||null;
  $('#newProjectInput').value=''; $('#newProjectOk').disabled=true; newProjectSays('');
  openDialog('#newProjectModal','#newProjectInput');
}
function closeNewProjectModal(){ closeDialog('#newProjectModal'); }
function newProjectSays(wrong){ const p=$('#newProjectWrong'); p.textContent=wrong; p.hidden=!wrong; $('#newProjectWhat').hidden=!!wrong; }

function showProjectCtx(e,projectId){
  if(_ctxToggles(e)) return;
  _projCtxId=projectId; _ctxMode='project';
  _ctxOpen(e.currentTarget);
  const m=$('#ctxMenu');
  m.innerHTML='<button class="ctx-item" type="button" role="menuitem" data-action="proj-new-chat"><svg class="ico sm" aria-hidden="true"><use href="#i-plus"/></svg> New chat in project</button>'+
    '<button class="ctx-item" type="button" role="menuitem" data-action="proj-config"><svg class="ico sm" aria-hidden="true"><use href="#i-settings"/></svg> Project settings</button>'+
    '<button class="ctx-item" type="button" role="menuitem" data-action="proj-rename"><svg class="ico sm" aria-hidden="true"><use href="#i-edit"/></svg> Rename</button>'+
    '<div class="ctx-sep"></div>'+
    '<button class="ctx-item ctx-danger" type="button" role="menuitem" data-action="proj-delete"><svg class="ico sm" aria-hidden="true"><use href="#i-trash"/></svg> Delete</button>';
  m.classList.remove('hidden');
  positionCtxMenu(m,e);
  requestAnimationFrame(()=>m.querySelector('.ctx-item')?.focus());
}
function hideCtx(restoreFocus=false){
  let opener=_ctxOpener;
  // Drawn again under the open menu, the list has another button there.
  if(opener&&!opener.isConnected) opener=nameRow(_projCtxId?{kind:'project',id:_projCtxId}:{kind:'chat',id:_ctxChatId})?.querySelector('.ci-menu-btn,.sg-menu');
  $('#ctxMenu').classList.add('hidden');
  opener?.setAttribute('aria-expanded','false');
  _ctxChatId=null; _projCtxId=null; _ctxOpener=null;
  if(restoreFocus&&opener?.isConnected) refocus(opener);
}
document.addEventListener('click',e=>{
  const m=$('#ctxMenu');
  if(m.contains(e.target)){
    e.stopPropagation();
    const item=e.target.closest('[data-action]');
    const action=item&&item.dataset.action; if(!action) return;
    const chatId=_ctxChatId, projId=_projCtxId;
    hideCtx(true);
    if(action==='computer'){ goToComputer(item.dataset.url,item.dataset.name); }
    if(action==='delete'){ confirmDeleteChat(chatId); }
    else if(action==='rename'){ startNaming('chat',chatId); }
    else if(action==='project'){ showProjectPicker(chatId); }
    else if(action==='unfile'){ removeFromProject(chatId); }
    else if(action==='proj-new-chat'){ newChatInProject(projId); }
    else if(action==='proj-rename'){ startNaming('project',projId); }
    else if(action==='proj-delete'){
      const p=state.projects.find(p=>p.id===projId);
      showConfirm('Its chats are kept and move back to Chats. The project\u2019s instructions are deleted.',async()=>{
        try{
          const r=await api('/api/projects/delete',{id:projId});
          state.projects=r.projects; state.activeProjectId=null; renderSessions();
          toast('Project deleted');
        }catch(e){ toast(e.message||'Couldn’t delete the project. Try again.',true); }
      },{title:'Delete \u201c'+(p?p.name:'this project')+'\u201d?',ok:'Delete project'});
    }
    else if(action==='proj-config'){ showProjectConfig(projId); }
  } else { hideCtx(); }
});
$('#ctxMenu').addEventListener('keydown',e=>{
  const items=[...e.currentTarget.querySelectorAll('.ctx-item')]; if(!items.length) return;
  const at=Math.max(0,items.indexOf(document.activeElement));
  if(e.key==='ArrowDown'||e.key==='ArrowUp'){
    e.preventDefault(); items[(at+(e.key==='ArrowDown'?1:-1)+items.length)%items.length].focus();
  } else if(e.key==='Home'){ e.preventDefault(); items[0].focus(); }
  else if(e.key==='End'){ e.preventDefault(); items[items.length-1].focus(); }
  else if(e.key==='Escape'){ e.preventDefault(); e.stopPropagation(); hideCtx(true); }
});
$('#ctxMenu').addEventListener('focusout',e=>{
  // Its own button is about to be clicked, which closes it (see _ctxToggles).
  if(e.relatedTarget&&e.relatedTarget!==_ctxOpener&&!e.currentTarget.contains(e.relatedTarget)) hideCtx();
});

function confirmDeleteChat(chatId){
  const c=state.chats.find(c=>c.id===chatId), name=c?plainTitle(c.title):'';
  showConfirm('The chat and the files you attached to it are deleted. The daily backups keep a copy for up to 7 days.',()=>deleteChat(chatId),
    {title:name?'Delete \u201c'+name+'\u201d?':'Delete chat?',ok:'Delete chat'});
}
async function removeFromProject(chatId){
  const c=state.chats.find(c=>c.id===chatId); if(!c||!c.project_id) return;
  try{
    const r=await api('/api/projects/remove_chat',{project_id:c.project_id,chat_id:chatId});
    state.projects=r.projects; state.chats=r.chats; renderSessions(); toast('Moved back to Chats');
  }catch(e){ toast(e.message||'Couldn’t move the chat. Try again.',true); }
}
// A project had no way to start a chat inside it: you made a chat, then filed it.
async function newChatInProject(projectId){
  const p=state.projects.find(p=>p.id===projectId);
  // Without a new chat it was the old one, still open, that moved into the project.
  if(!p||!await newChat()) return;
  try{
    const r=await api('/api/projects/add_chat',{project_id:projectId,chat_id:state.currentId});
    state.projects=r.projects; state.chats=r.chats; state.startedIn=projectId;
    state._openProjectsRoot=true; state._openProjects.add(projectId);
    renderSessions(); if(log.querySelector('.j-empty')) showEmpty();
  }catch(e){ toast(e.message||'Couldn’t add the chat to the project. Try again.',true); }
}
$('#sessionList').addEventListener('scroll',e=>{
  $('#sessionsPanel').classList.toggle('scrolled',e.target.scrollTop>0);
  if(_ctxOpener&&e.target.contains(_ctxOpener)) hideCtx();   // or the menu stands beside another chat than its own
},{passive:true});
// A name that doesn't fit is shown whole when the pointer rests on it, with what its mark means: that
// one makes room for the row's buttons just then. The others need no label.
$('#sessionList').addEventListener('pointerover',e=>{
  const name=e.target.closest('.ci-title,.sg-name'); if(!name) return;
  const mark=name.closest('.chat-item-j,.sess-group-head')?.querySelector('.chat-mark');
  const says=[name.scrollWidth>name.clientWidth?name.textContent:'',mark?mark.title:''].filter(Boolean).join('\n');
  if(says) name.title=says; else name.removeAttribute('title');
},{passive:true});
// Right-click is what a desktop app's sidebar rows are expected to answer to.
$('#sessionList').addEventListener('contextmenu',e=>{
  const chat=e.target.closest('.chat-item-j'), head=e.target.closest('.sess-group-head');
  const btn=chat?chat.querySelector('.ci-menu-btn'):(head?head.querySelector('.sg-menu'):null);
  if(!btn) return;
  e.preventDefault(); e.stopPropagation();
  const at={currentTarget:btn,clientX:e.clientX,clientY:e.clientY};
  if(chat) showCtx(at,chat.dataset.id); else showProjectCtx(at,head.dataset.project);
});

// ---- RENAME -------------------------------------------------------------------
// A name turns into a field where it stands: with a double click, F2, or Rename in a menu. It took a
// window over the whole app to change three words. Enter or a click elsewhere keeps what was
// typed, Esc keeps the old name.
let _naming=null;   // {kind,id,was,field,head}
const _named=n=>(n.kind==='chat'?state.chats:state.projects).find(it=>it.id===n.id);
function nameRow(n){
  return [...document.querySelectorAll('#sessionList '+(n.kind==='chat'?'.chat-item-j':'.sess-project'))].find(row=>(n.kind==='chat'?row.dataset.id:row.dataset.project)===n.id);
}
// `head` is the title at the top, for the open chat. Otherwise it is the row in the sidebar.
function startNaming(kind,id,head=false){
  endNaming(true);
  const n={kind,id,head:head&&!!$('#conversationTitle').offsetParent}, it=_named(n); if(!it) return;
  n.was=kind==='chat'?plainTitle(it.title):it.name;
  const field=n.field=document.createElement('input');
  Object.assign(field,{type:'text',dir:'auto',className:'name-field',value:n.was,autocomplete:'off',spellcheck:false});
  field.setAttribute('aria-label',kind==='chat'?'Name of this chat':'Name of this project');
  field.addEventListener('keydown',e=>{
    if(e.isComposing) return;
    if(!e.ctrlKey&&!e.metaKey) e.stopPropagation();   // around the field these keys mean something else
    if(e.key==='Enter'||e.key==='Escape'){ e.preventDefault(); endNaming(e.key==='Enter',true); }
  });
  field.addEventListener('blur',()=>{ if(_naming===n&&!n.moving) endNaming(true); });
  // The list may be folded away or closed, as when F2 is pressed in the chat of a narrow window.
  if(!n.head&&!nameRow(n)){ openSessions(); _listedChat=''; renderSessions(); }
  _naming=n; if(!placeNaming()) _naming=null; else field.select();
}
function placeNaming(){
  const n=_naming, host=n.head?$('.conversation-heading'):nameRow(n); if(!host) return false;
  host.classList.add('naming');
  if(n.kind==='project') host.querySelector('.sg-disclosure').after(n.field); else if(n.head) host.append(n.field); else host.prepend(n.field);
  n.field.focus({preventScroll:n.head});
  return true;
}
async function endNaming(keep,byKey=false){
  const n=_naming; if(!n) return;
  _naming=null; n.field.closest('.naming')?.classList.remove('naming'); n.field.remove();
  const name=n.field.value.trim(), it=_named(n), key=n.kind==='chat'?'title':'name', before=it&&it[key];
  const show=value=>{ const now=_named(n); if(now) now[key]=value; listsChanged(); if(n.kind==='chat'&&n.id===state.currentId) setConversationTitle(value); renderSessions(); };
  const changed=keep&&it&&name&&name!==n.was;
  // The new name stands there at once, not after the old one has flashed up again.
  if(changed) show(name);
  if(byKey) (n.head?input:nameRow(n)?.querySelector('.ci-title,.sg-disclosure')||input).focus({preventScroll:true});
  if(!changed) return;
  try{
    await api('/api/'+n.kind+'s/rename',{id:n.id,[key]:name});
    // A double click also opens the chat, and its answer can still bring the old name.
    if((_named(n)||{[key]:name})[key]!==name) show(name);
  }catch(e){ show(before); toast(e.status?e.message:'Couldn’t save the new name. Try again.',true); }
}
$('#sessionList').addEventListener('dblclick',e=>{
  const row=e.target.closest('.ci-title')&&e.target.closest('.chat-item-j');
  if(row&&row.dataset.id) startNaming('chat',row.dataset.id);
});
// F2, on whatever has the focus in the sidebar and otherwise on the open chat.
function nameByKey(){
  const at=document.activeElement, chat=at.closest('.chat-item-j'), project=at.closest('.sess-project');
  if(chat&&chat.dataset.id) startNaming('chat',chat.dataset.id);
  else if(project) startNaming('project',project.dataset.project);
  else if(state.chats.some(c=>c.id===state.currentId)) startNaming('chat',state.currentId,true);
}
$('#newProjectInput').addEventListener('input',e=>{ $('#newProjectOk').disabled=!e.target.value.trim(); newProjectSays(''); });
$('#newProjectModal').addEventListener('click',e=>{ if(e.target.id==='newProjectModal') closeNewProjectModal(); });

// ---- PROJECT PICKER MODAL ---------------------------------------------------
let _projPickChatId=null;
async function showProjectPicker(chatId){
  _projPickChatId=chatId;
  const chat=state.chats.find(c=>c.id===chatId);
  $('#projectModalTitle').textContent=chat&&state.projects.some(p=>p.id===chat.project_id)?'Move to project':'Add to project';
  const body=$('#projectModalBody'); body.innerHTML='';
  if(!state.projects.length){
     body.innerHTML='<div class="empty-hint md">No projects yet. Create one below.</div>';
  } else {
    projectsInOrder().forEach(p=>{
      const d=document.createElement('button');
      d.type='button';
      d.className='proj-item-j';
      const here=!!chat&&chat.project_id===p.id;
      d.innerHTML='<svg class="ico sm" aria-hidden="true"><use href="#i-folder"/></svg><span class="proj-name">'+esc(p.name)+'</span>'+
        (here?'<svg class="ico sm proj-here" aria-hidden="true"><use href="#i-check"/></svg><span class="sr-only">Current project</span>':'');
      if(here) d.setAttribute('aria-current','true');
      d.onclick=async()=>{
        if(here){ closeProjectPicker(); return; }
        try{
          const r=await api('/api/projects/add_chat',{project_id:p.id,chat_id:_projPickChatId});
          state.projects=r.projects; state.chats=r.chats;
          // Open the project it went into: the chat used to drop out of sight
          // into a collapsed group, which looked like it had been deleted.
          state._openProjectsRoot=true; state._openProjects.add(p.id);
          renderSessions(); closeProjectPicker(); toast('Moved to '+p.name);
        }catch(e){ toast(e.message||'Couldn’t move the chat. Try again.',true); }
      };
      body.appendChild(d);
    });
  }
  openDialog('#projectModal','.proj-item-j, #projectModalNewBtn');
}
function closeProjectPicker(){ closeDialog('#projectModal'); _projPickChatId=null; }
$('#projectModalClose').onclick=closeProjectPicker;
$('#projectModalCancel').onclick=closeProjectPicker;
$('#projectModal').addEventListener('click',e=>{ if(e.target.id==='projectModal') closeProjectPicker(); });
$('#projectModalBody').addEventListener('keydown',e=>{
  const step={ArrowDown:1,ArrowUp:-1}[e.key], rows=[...e.currentTarget.querySelectorAll('.proj-item-j')], at=rows.indexOf(e.target);
  if(step&&at>=0){ e.preventDefault(); rows[(at+step+rows.length)%rows.length].focus(); }
});
$('#projectModalNewBtn').onclick=()=>{
  const chatId=_projPickChatId;
  closeProjectPicker();
  showNewProjectModal(chatId);
};

// ---- PROJECT CONFIG MODAL ---------------------------------------------------
// Saved while it is written, as in Settings. Esc, Cancel and the x threw it away without a word,
// and it is the longest text anybody writes outside a chat.
let _projConfigId=null, _projTimer=null, _projLine=Promise.resolve(), _projStatusTimer=null;
const _projUnsaved=new Map();  // what couldn't be saved is there again the next time it is opened
function projStatus(text,isErr){
  const el=$('#projConfigStatus'); clearTimeout(_projStatusTimer);
  el.textContent=text||''; el.classList.toggle('error',!!isErr);
  if(text==='Saved') _projStatusTimer=setTimeout(()=>{ el.textContent=''; },1800);
}
function showProjectConfig(projectId){
  const p=state.projects.find(p=>p.id===projectId); if(!p) return;
  const has=_projUnsaved.get(projectId)||p;
  _projConfigId=projectId; projStatus('');
  $('#projConfigName').value=has.name||'';
  $('#projConfigPrompt').value=has.system_prompt||'';
  $('#projConfigContext').value=has.context||'';
  openDialog('#projConfigModal','#projConfigPrompt');
}
function saveProjectConfig(){
  clearTimeout(_projTimer); _projTimer=null;
  const id=_projConfigId, p=state.projects.find(p=>p.id===id); if(!p) return;
  const now={name:$('#projConfigName').value.trim()||p.name,system_prompt:$('#projConfigPrompt').value,context:$('#projConfigContext').value};
  if(!_projUnsaved.has(id)&&now.name===p.name&&now.system_prompt===(p.system_prompt||'')&&now.context===(p.context||'')) return;
  _projUnsaved.set(id,now); projStatus('Saving\u2026');
  // One after the other, or an older text could be the last to arrive.
  _projLine=_projLine.then(async()=>{
    const open=()=>_projConfigId===id;
    try{
      const r=await api('/api/projects/config',{id,...now});
      state.projects=r.projects; if(_projUnsaved.get(id)===now) _projUnsaved.delete(id);
      renderSessions(); if(log.querySelector('.j-empty')) showEmpty();
      if(r.name_taken){ if(open()) projStatus(r.name_taken,true); else toast(r.name_taken+' The other changes are saved.',true); }
      else if(open()&&!_projUnsaved.has(id)) projStatus('Saved');
    }catch(e){
      const why=(e&&e.message)||'Try again.';
      if(open()) projStatus('Not saved. '+why,true);
      else toast('The settings of \u201c'+p.name+'\u201d are not saved. '+why,true,{label:'Open',run:()=>showProjectConfig(id)});
    }
  });
}
function closeProjectConfig(){ saveProjectConfig(); closeDialog('#projConfigModal'); _projConfigId=null; }
$('#projConfigClose').onclick=closeProjectConfig;
$('#projConfigModal').addEventListener('click',e=>{ if(e.target.id==='projConfigModal') closeProjectConfig(); });
$('#projConfigModal').addEventListener('input',()=>{ clearTimeout(_projTimer); _projTimer=setTimeout(saveProjectConfig,900); });
$('#projConfigModal').addEventListener('change',saveProjectConfig);
$('#projConfigName').addEventListener('blur',e=>{ const p=state.projects.find(p=>p.id===_projConfigId); if(p&&!e.target.value.trim()) e.target.value=p.name; });
$('#projConfigName').addEventListener('keydown',e=>{ if(e.key==='Enter'&&!e.isComposing){ e.preventDefault(); $('#projConfigPrompt').focus(); } });

// ---- SESSIONS ---------------------------------------------------------------
// By the last message in one of their chats, as the chats themselves. A project went up when it was
// renamed or a chat was moved, and stayed where it was when it was used.
function projectsInOrder(){
  const last={}; state.chats.forEach(c=>{ last[c.project_id]=Math.max(last[c.project_id]||0,c.updated_at||0); });
  const at=p=>Math.max(p.created_at||0,last[p.id]||0);
  return [...state.projects].sort((a,b)=>at(b)-at(a));
}
// Without the marks of Markdown, and only those: "fix my_file_name.py" stood there as "myfilename.py".
function plainTitle(t){
  return String(t||'').replace(/^\s*(?:#{1,6}|[-*+>])\s+|`+/g,'')
    .replace(/(^|[^\p{L}\p{N}*_\/\\])(\*{1,3}|_)(?=[\p{L}\p{N}"'\u201c(])([^*]*?[^\s*])\2(?![\p{L}\p{N}*_\/])/gu,'$1$3')
    .replace(/([\p{L}\p{N}.,:;!?)"'\u201d])\*{2,3}(?![\p{L}\p{N}*\/])/gu,'$1')   // the end of one that began before
    .replace(/\s+/g,' ').trim();
}
// A piece of a message can begin or end in the middle of such a pair.
function plainWords(t){ return String(t||'').replace(/\*\*|`/g,'').replace(/(^|\s)#{1,6}\s/g,'$1').replace(/\s+/g,' ').trim(); }
function currentTitle(){ const c=state.chats.find(c=>c.id===state.currentId); return c?c.title:'New Chat'; }
function setConversationTitle(value){
  let title=plainTitle(value)||'New chat';
  // "untitled" is the stored placeholder until a title is written; the list
  // already maps it, the header showed it raw while the first reply streamed.
  if(/^(new chat|untitled)$/i.test(title)) title='New chat';
  if(_naming&&_naming.head&&_naming.id!==state.currentId) endNaming(true);
  const heading=$('#conversationTitle'); if(heading) heading.textContent=title;
  paintProject();
  document.title=title==='New chat'?'Cagentic':title+' · Cagentic';
}
// "House move /" before the title. The project was named only in the sidebar, and there only while
// it was open.
function paintProject(){
  const p=projectHere(), at=$('#conversationProject'); at.hidden=!p; if(!p) return;
  at.firstElementChild.textContent=p.name; at.title='Project settings of \u201c'+p.name+'\u201d'; at.setAttribute('aria-label',at.title);
}
$('#conversationProject').onclick=()=>{ const p=projectHere(); if(p) showProjectConfig(p.id); };
// Search takes capitals, accents and the dot on an i as the same letter, and finds words in any
// order (sessions.fold and sessions.search); what is marked follows the same rule.
function foldText(text){ return String(text||'').toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g,'').replace(/\u0131/g,'i'); }
function _highlightSnippet(text, q){
  text=String(text||'');
  const phrase=foldText(q).split(/\s+/).filter(Boolean).join(' ');
  if(!phrase) return esc(text);
  let flat=''; const chars=[...text], places=[];
  chars.forEach((c,i)=>{ const f=foldText(c); flat+=f; for(let k=0;k<f.length;k++) places.push(i); });
  const marked=new Set();
  for(const word of (flat.includes(phrase)?[phrase]:phrase.split(' '))){
    for(let at=flat.indexOf(word);at>=0;at=flat.indexOf(word,at+word.length)) for(let k=at;k<at+word.length;k++) marked.add(places[k]);
  }
  // Each piece is escaped on its own, never the finished markup.
  let html='', piece='', on=false;
  const close=()=>{ if(piece) html+=on?'<mark>'+esc(piece)+'</mark>':esc(piece); piece=''; };
  chars.forEach((c,i)=>{ if(marked.has(i)!==on){ close(); on=marked.has(i); } piece+=c; }); close();
  return html;
}
function wireDisclosure(el,isOpen,label,focusKey,onToggle){
  el.setAttribute('aria-expanded',isOpen?'true':'false');
  el.setAttribute('aria-label',(isOpen?'Collapse ':'Expand ')+label);
  el.dataset.focusKey=focusKey;
  el.onclick=onToggle;
}
// The list is drawn anew whenever something in it changes, which threw out whoever was in it with the
// keyboard: when a reply ended, and after each chat they deleted. They keep the button they were on, and
// where that is gone the one that has taken its place.
function heldInList(list){
  const at=document.activeElement; if(!list.contains(at)||!at.classList.length) return ()=>{};
  // Not `offsetParent`: with thousands of chats it draws each row that isn't on the screen, one by one.
  const alike=()=>[...list.querySelectorAll('.'+at.classList[0])].filter(el=>!el.closest('.sess-group-chats:not(.open)'));
  const name=el=>el.dataset.focusKey||(el.closest('[data-id]')||{dataset:{}}).dataset.id||(el.closest('[data-project]')||{dataset:{}}).dataset.project;
  const was=name(at), place=alike().indexOf(at);
  return ()=>{ const now=alike(); (now.find(el=>name(el)===was)||now[Math.min(place,now.length-1)]||$('#sidebarNewChatBtn')).focus({preventScroll:true}); };
}
let _listDay='';   // the day "Today" stood for when the list was drawn
let _listedChat='';   // the chat whose row was last brought into view
function renderSessions(){
  const list=$('#sessionList'); if(!list) return;
  // The list is drawn anew while a name in it is being typed, say when a title arrives.
  const naming=_naming&&!_naming.head?_naming:null, typed=naming&&[naming.field.selectionStart,naming.field.selectionEnd];
  if(naming) naming.moving=true;
  const holdOn=naming?null:heldInList(list);
  list.innerHTML='';
  list.classList.toggle('long',state.chats.length>200);
  _listDay=new Date().toDateString();
  // Opening a chat shows where it is, also from the search: its project opens and its row comes
  // into view. Once per chat, so the project can be closed again.
  const here=state.chats.find(c=>c.id===state.currentId), found=here&&_listedChat!==here.id;
  if(found){
    _listedChat=here.id;
    if(state.projects.some(p=>p.id===here.project_id)){ state._openProjectsRoot=true; state._openProjects.add(here.project_id); }
  }
  // Build a map of project_id -> chat list
  const projChats={};
  state.projects.forEach(p=>{ projChats[p.id]=state.chats.filter(c=>c.project_id===p.id); });
  // A chat whose project was deleted still carries that id; it belongs under
  // Chats again rather than nowhere.
  const unaffiliated=state.chats.filter(c=>!c.project_id||!projChats[c.project_id]);
  const projects=projectsInOrder(), started=here?null:projectHere();
  const icon=(name,cls)=>'<svg class="ico '+cls+'" aria-hidden="true"><use href="#'+name+'"/></svg>';
  const section=(name,key,open,toggle,extra)=>{
    const group=document.createElement('div'); group.className='sess-group';
    const head=document.createElement('div'); head.className='sess-group-head sess-section'+(open?' open':'');
    head.innerHTML='<button class="sg-disclosure" type="button"><span class="sg-name">'+name+'</span>'+icon('i-chevron-right','sm sg-caret')+'</button>'+(extra||'');
    const body=document.createElement('div'); body.id=key+'Body'; body.className='sess-group-chats'+(open?' open':'');
    wireDisclosure(head.querySelector('.sg-disclosure'),open,name.toLowerCase(),key+'-root',()=>{ toggle(); renderSessions(); });
    head.querySelector('.sg-disclosure').setAttribute('aria-controls',body.id);
    head._chats=open?[]:key==='chats'?unaffiliated:Object.values(projChats).flat();
    group.append(head,body); list.appendChild(group);
    return {head,body};
  };
  let chatBody=list;
  if(!state.projects.length){
    // A heading, an arrow and "No projects yet" were three things about something not in use. One
    // row that starts the first project is enough.
    const add=document.createElement('button'); add.type='button'; add.className='sidebar-new-chat first-project';
    add.innerHTML=icon('i-folder','')+'<span>New project</span>';
    add.onclick=()=>showNewProjectModal();
    list.appendChild(add);
  } else {
    const {head,body}=section('Projects','projects',state._openProjectsRoot,()=>{ state._openProjectsRoot=!state._openProjectsRoot; },
      '<button class="sg-add" type="button" title="New project" aria-label="New project">'+icon('i-plus','sm')+'</button>');
    head.querySelector('.sg-add').onclick=e=>{ e.stopPropagation(); showNewProjectModal(); };
    projects.forEach((p,projectIndex)=>{
      const chats=projChats[p.id], isOpen=state._openProjects.has(p.id), name=esc(p.name);
      const pHead=document.createElement('div'); pHead.className='sess-group-head sess-project'+(isOpen?' open':'');
      pHead.dataset.project=p.id; pHead._chats=isOpen?[]:chats;
      pHead.innerHTML='<button class="sg-disclosure" type="button">'+icon('i-folder','sg-folder')+'<span class="sg-name" dir="auto">'+name+'</span>'+icon('i-chevron-right','sm sg-caret')+'</button>'+
        '<button class="sg-new" type="button" title="New chat in this project" aria-label="New chat in '+name+'">'+icon('i-plus','sm')+'</button>'+
        '<button class="sg-menu" type="button" title="Project menu" aria-label="Open menu for '+name+'" aria-haspopup="menu" aria-expanded="false">'+icon('i-more','sm')+'</button>';
      wireDisclosure(pHead.querySelector('.sg-disclosure'),isOpen,p.name,'project-'+p.id,()=>{
        if(state._openProjects.has(p.id)) state._openProjects.delete(p.id); else state._openProjects.add(p.id);
        renderSessions();
      });
      pHead.querySelector('.sg-new').onclick=e=>{ e.stopPropagation(); newChatInProject(p.id); };
      pHead.querySelector('.sg-menu').onclick=e=>{ e.stopPropagation(); showProjectCtx(e,p.id); };
      const pBody=document.createElement('div'); pBody.id='projectChats'+projectIndex;
      pBody.className='sess-group-chats sess-in-project'+(isOpen?' open':'');
      pHead.querySelector('.sg-disclosure').setAttribute('aria-controls',pBody.id);
      if(p===started) pBody.innerHTML='<div class="chat-item-j active" aria-current="page"><span class="ci-title">New chat</span></div>';
      chats.forEach(c=>{ pBody.appendChild(makeChatItem(c)); });
      if(!pBody.childElementCount) pBody.innerHTML='<div class="empty-hint">No chats yet</div>';
      body.append(pHead,pBody);
    });
    chatBody=section('Chats','chats',state._openUnaffiliated!==false,()=>{ state._openUnaffiliated=state._openUnaffiliated===false; }).body;
  }
  if(!unaffiliated.length){
    chatBody.insertAdjacentHTML('beforeend','<div class="empty-hint">No chats yet</div>');
  } else {
    // Grouped by when each chat was last used, newest first: a long history is
    // found by "that was last week" far more often than by its title.
    let bucket='';
    [...unaffiliated].sort((a,b)=>(b.updated_at||0)-(a.updated_at||0)).forEach(c=>{
      const label=chatDateBucket(c.updated_at);
      if(label!==bucket){
        // "Chats" with "Today" right under it was two headings for one list.
        if(bucket||label!=='Today'||chatBody===list){
          const head=document.createElement('div'); head.className='sess-date'; head.textContent=label;
          chatBody.appendChild(head);
        }
        bucket=label;
      }
      chatBody.appendChild(makeChatItem(c));
    });
  }
  if(found) list.querySelector('.chat-item-j.active')?.scrollIntoView({block:'nearest'});
  if(naming){ if(placeNaming()) naming.field.setSelectionRange(...typed); else _naming=null; naming.moving=false; } else holdOn();
  paintProject(); saveFolds(); paintMarks(); watchChats();
  // The first screen names the project too, and went on doing so when that was renamed or deleted.
  const title=log.querySelector('.j-empty-title'); if(title&&state.settings.model&&title.textContent!==emptyTitle()) showEmpty();
}
// ---- THE OTHER CHATS ----------------------------------------------------------
// A reply goes on when its chat is left. The list says in which chat one is being written, which one
// waits for the person, and where one has come that nobody has seen yet. Of several chats that are
// folded away, the row over them says what needs the person most.
const MARKS={waiting:'Waiting for you',answering:'Writing a reply',new:'New reply',helping:'A helper is at work'};
function markOf(chats){ return Object.keys(MARKS).find(m=>chats.some(c=>c.mark===m&&c.id!==state.currentId))||''; }
function setMark(button,mark){
  const old=button.parentElement.querySelector(':scope > .chat-mark');
  if((old?old.dataset.mark:'')===mark) return;
  if(old) old.remove(); else button._name=button.getAttribute('aria-label')||button.textContent;
  button.setAttribute('aria-label',button._name+(mark?', '+MARKS[mark].toLowerCase():''));
  if(!mark) return;
  const el=document.createElement('span'); el.className='chat-mark '+mark; el.dataset.mark=mark; el.title=MARKS[mark];
  button.after(el);
}
// Said once, and not of a question that was on the screen when its chat was left.
const _waitsKnown=new Set();
function tellWaiting(){
  state.chats.forEach(c=>{
    if(c.mark!=='waiting'){ _waitsKnown.delete(c.id); return; }
    if(c.id===state.currentId||_waitsKnown.has(c.id)) return;
    _waitsKnown.add(c.id);
    toast('\u201c'+plainTitle(c.title)+'\u201d is waiting for you.',false,{label:'Open',run:()=>loadChat(c.id)});
  });
}
function paintMarks(){
  const list=$('#sessionList'), known=new Map(state.chats.map(c=>[c.id,c])); tellWaiting();
  list.querySelectorAll('.chat-item-j[data-id]').forEach(row=>{ const c=known.get(row.dataset.id); if(c) setMark(row.querySelector('.ci-title'),markOf([c])); });
  list.querySelectorAll('.sess-group-head').forEach(head=>setMark(head.querySelector('.sg-disclosure'),markOf(head._chats)));
  // With the sidebar away, the button that brings it back says it, where somebody is needed.
  const mark=markOf(state.chats), show=$('#logsBtn'), news=mark==='waiting'?', a chat is waiting for you':mark==='new'?', there is a new reply':'';
  show.dataset.mark=news?mark:''; show.setAttribute('aria-label','Show or hide the sidebar'+news);
}
// One small request for all of them, and only while something goes on in one that isn't shown.
let _chatsTimer=0, _chatLeft=false;
const goesOn=mark=>mark==='waiting'||mark==='answering', turns=mark=>goesOn(mark)||mark==='helping';
function watchChats(){
  clearTimeout(_chatsTimer);
  if(_chatLeft||state.chats.some(c=>c.id!==state.currentId&&turns(c.mark))||waitingElsewhere().length) _chatsTimer=setTimeout(lookAtChats,document.hidden?10000:1500);
}
// A message waits for the reply before it in its own chat, also when that one has been left: it goes
// out from here then. It used to be back in the box when the chat was opened again.
// One that waits for a first model goes when there is one (`adoptModel`): sent before, it was refused.
function waitingElsewhere(){
  if(!state.settings.model) return [];
  return Object.entries(_drafts()).filter(([chat])=>chat!=='new'&&chat!==_draftKey)
    .map(([chat,kept])=>({chat,...(_draftOf(kept).queue[0]||{held:true})})).filter(q=>!q.held);
}
const _goingOut=new Set();
async function sendElsewhere(q){
  const mine=_waitingOf(q), shown={chat:q.chat,empty:false};
  if(!q.id||_goingOut.has(q.id)||[..._underway.values()].some(([at])=>at.chat===q.chat)) return;
  _goingOut.add(q.id);
  let res=null, no={}, refused='';
  const ctrl=new AbortController();
  try{
    res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:mine.message,reply:q.id,chat:q.chat,away:true}),signal:ctrl.signal});
    if(!res.ok) no=await res.json().catch(()=>({}));
    // The reply goes on without a reader. Its first event says that the message was taken.
    else await readSSE(res,ev=>{ if(ev.kind==='error'&&ev.data.refused) refused=ev.data.text; ctrl.abort(); });
  }catch(e){}
  _goingOut.delete(q.id); _chatLeft=true;
  if(!res||no.code==='busy') return;
  if(no.code==='held') changeWaiting(q,w=>({...w,held:true}));   // for the box, once the chat is opened
  else if(no.code==='gone') forgetDraft(q.chat);
  else if(res.status!==403){
    changeWaiting(q,()=>null);
    if(refused||(!res.ok&&no.code!=='sent')) await notSent(shown,mine.message,mine.presentation,refused||no.error||'');
  }
}
// Only when the message was taken, or a page that is closed just then would lose it.
function changeWaiting({chat,id},change){
  if(chat===_draftKey){ _queue=_queue.filter(q=>q.id!==id||change(q)); saveDraft(); renderQueue(); syncHint(); return; }
  const all=_drafts(), draft=_draftOf(all[chat]);
  draft.queue=draft.queue.map(q=>q.id===id?change(q):q).filter(Boolean);
  if(draft.text||draft.files.length||draft.queue.length) all[chat]=_draftKept(draft); else delete all[chat];
  _keepDrafts(all);
}
async function lookAtChats(){
  _chatLeft=false;
  let marks; try{ marks=(await api('/api/chats/marks',undefined,8000)).marks; }catch(e){ _chatsTimer=setTimeout(lookAtChats,10000); return; }
  // One that was left with its first message has just joined the list, and may be done by now; one
  // that is done has another name and another place in it.
  let changed=Object.keys(marks).some(id=>id!==state.currentId&&marks[id]!=='helping'&&!state.chats.some(c=>c.id===id));
  state.chats.forEach(c=>{
    const was=c.mark; c.mark=marks[c.id]||'';
    if(c.id!==state.currentId&&was!==c.mark&&turns(was)&&!goesOn(c.mark)) changed=true;
  });
  await Promise.all(waitingElsewhere().filter(q=>!goesOn(marks[q.chat])).map(sendElsewhere));
  if(changed) await refreshChats(); else paintMarks();
  watchChats();
}
// What is folded away stays so after a restart.
let _folds='';
function saveFolds(){
  const now=JSON.stringify({open:[...state._openProjects].filter(id=>state.projects.some(p=>p.id===id)),projects:state._openProjectsRoot,chats:state._openUnaffiliated});
  if(now!==_folds) try{ localStorage.setItem('cagentic_folds',_folds=now); }catch(e){}
}
function loadFolds(){
  try{
    const f=JSON.parse(localStorage.getItem('cagentic_folds')||'null'); if(!f) return;
    state._openProjects=new Set(Array.isArray(f.open)?f.open:[]); state._openProjectsRoot=f.projects!==false; state._openUnaffiliated=f.chats!==false;
  }catch(e){}
}
loadFolds();
// The app speaks English on every computer, so its weekdays and months do too: on a German Windows
// the list read "Yesterday", "Previous 7 days", "Dezember".
const UI_LANG='en';
function daysAgo(then){
  const day=d=>new Date(d.getFullYear(),d.getMonth(),d.getDate()).getTime();
  return Math.round((day(new Date())-day(then))/86400000);
}
// Writing a month takes the browser as long as making a whole row, so each one is written once.
const _monthNames=new Map();
function chatDateBucket(ts){
  const then=new Date((+ts||0)*1000), now=new Date(), days=daysAgo(then);
  if(!ts||days<=0) return 'Today';
  if(days===1) return 'Yesterday';
  if(days<=7) return 'Previous 7 days';
  if(days<=30) return 'Previous 30 days';
  const year=then.getFullYear(), key=year+'-'+then.getMonth()+(year===now.getFullYear()?'':'y');
  if(!_monthNames.has(key)) _monthNames.set(key,then.toLocaleString(UI_LANG,year===now.getFullYear()?{month:'long'}:{month:'long',year:'numeric'}));
  return _monthNames.get(key);
}
// The same for one chat, the way a mail program says it. "Previous 7 days" is a heading.
function chatWhen(ts){
  if(!ts) return '';
  const then=new Date(ts*1000), days=daysAgo(then);
  // As reminders and routines say it: "1:22 PM" stood beside "today at 13:22".
  if(days<=0) return then.toLocaleTimeString(UI_LANG,{hour:'2-digit',minute:'2-digit',hourCycle:'h23'});
  if(days===1) return 'Yesterday';
  if(days<7) return then.toLocaleDateString(UI_LANG,{weekday:'long'});
  const day={month:'short',day:'numeric'};
  return then.toLocaleDateString(UI_LANG,then.getFullYear()===new Date().getFullYear()?day:{...day,year:'numeric'});
}
function makeChatItem(c){
  const item=document.createElement('div'); item.className='chat-item-j'+(c.id===state.currentId?' active':'');
  item.dataset.id=c.id;
  item.innerHTML='<button class="ci-title" dir="auto" type="button"'+(c.id===state.currentId?' aria-current="page"':'')+'>'+esc(plainTitle(c.title))+'</button><button class="ci-menu-btn" type="button" title="Chat menu" aria-label="Open menu for '+esc(plainTitle(c.title))+'" aria-haspopup="menu" aria-expanded="false"><svg class="ico sm" aria-hidden="true"><use href="#i-more"/></svg></button>';
  // The second click of a double click is for the name (see startNaming).
  item.querySelector('.ci-title').onclick=e=>{ if(e.detail<2) loadChat(c.id); };
  item.querySelector('.ci-menu-btn').onclick=e=>{ e.stopPropagation(); showCtx(e,c.id); };
  return item;
}
// ---- DRAFTS -----------------------------------------------------------------
// What is typed but not sent belongs to the chat it was typed in, and survives a
// reload. It used to be one textarea shared by every chat and kept nowhere: a
// reload lost it, and switching chats carried it into the wrong conversation.
// A chat with no messages yet has no stable id (the gateway does not keep empty
// chats), so its draft is filed under "new".
const DRAFTS_KEY='cagentic_drafts';
let _draftKey=null, _draftTimer=null;
function _drafts(){ try{ return JSON.parse(localStorage.getItem(DRAFTS_KEY)||'{}')||{}; }catch(e){ return {}; } }
function saveDraft(){
  clearTimeout(_draftTimer); _draftTimer=null;
  if(!_draftKey) return;
  const all=_drafts(), files=list=>list.filter(a=>a.path&&!a.error).map(_draftFile);
  const draft={
    // A slash command is an action, not a thought to come back to.
    text:commandIn(input.value)?'':input.value, files:files(_attachments),
    // A message waiting for the reply to end has not been sent either: closing the window lost it.
    queue:_queue.map(q=>({id:q.id,text:q.presentation.displayText||'',files:files(q.presentation.attachments)})),
  };
  if(draft.text.trim()||draft.files.length||draft.queue.length) all[_draftKey]=_draftKept(draft); else delete all[_draftKey];
  // Bounded: drafts for chats long gone must not pile up for ever.
  const keys=Object.keys(all); if(keys.length>40) keys.slice(0,keys.length-40).forEach(k=>delete all[k]);
  _keepDrafts(all);
}
function _draftFile({name,path,size,kind,chars}){ return {name,path,size,kind,chars}; }
// Up to 0.7.0 a draft was its text.
// Words alone are kept as 0.7.0 kept them: it wrote "[object Object]" into the box of whoever went back to it.
function _draftKept(draft){ return draft.files.length||draft.queue.length?draft:draft.text; }
function _draftOf(kept){ return {text:'',files:[],queue:[],...(typeof kept==='string'?{text:kept}:kept)}; }
// Something for the box of a chat that has been left: a file that was still being added, a message
// that could not be sent.
function addToDraft(key,{text='',files=[]}){
  const all=_drafts(), draft=_draftOf(all[key]);
  draft.text=[text,draft.text].filter(t=>t.trim()).join('\n\n'); draft.files.push(...files.map(_draftFile)); all[key]=_draftKept(draft);
  _keepDrafts(all);
}
function forgetDraft(key){ const all=_drafts(); delete all[key]; _keepDrafts(all); }
function _keepDrafts(all){ try{ localStorage.setItem(DRAFTS_KEY,JSON.stringify(all)); }catch(e){} }
function scheduleDraftSave(){ clearTimeout(_draftTimer); _draftTimer=setTimeout(saveDraft,300); }
function clearDrafts(){ try{ localStorage.removeItem(DRAFTS_KEY); }catch(e){} }
function _waitingOf({id,text,files}){ return {id:id||newReplyId(),message:withMentions(text,files),presentation:{displayText:text,attachments:files}}; }
// Returns whether it is another one.
function switchDraft(cur){
  const key=(cur.messages&&cur.messages.length)?cur.id:'new';
  if(key===_draftKey) return false;
  dropDictation();
  if(_draftKey) saveDraft();
  _draftKey=key;
  const draft=_draftOf(_drafts()[key]);
  input.value=draft.text;
  // Attached files and waiting messages stay with the chat they were meant for. They used to stay
  // where they were, and went out in whichever chat was opened.
  _attachments=draft.files.map(a=>({...a,pending:false,error:null,thumb:null}));
  _queue=draft.queue.filter(q=>!cur.reply||q.id!==cur.reply.id).map(_waitingOf); _queueAt=null;
  renderAttachments(); renderQueue(); autoGrow();
  return true;
}
// A chat is opened in which messages wait and no reply is being written: the next one goes out now, or
// is back in the box when the reply before it was stopped or failed.
function goOnWaiting(messages){
  if(!_queue.length||!state.settings.model) return;
  const last=messages[messages.length-1];
  if(last&&last.role!=='user'&&!/stopped|failed/.test((last.ending||{}).how)) setTimeout(sendWaiting,0); else unqueue(true);
}
// After a reload the window shows the chat it was showing, also when another window has opened a
// different one since. One that was just being opened is the one that was wanted.
const SHOWN_KEY='cagentic_shown';
window.addEventListener('pagehide',()=>{
  const here=state.creatingChat?{}:_openingId?{chat:_openingId}:shownChat();
  saveDraft(); try{ sessionStorage.setItem(SHOWN_KEY,JSON.stringify(here)); }catch(e){}
});
function shownBefore(){ try{ return JSON.parse(sessionStorage.getItem(SHOWN_KEY))||{}; }catch(e){ return {}; } }

// A saved chat goes through the code that draws the live one, step by step, so the two cannot
// drift apart.
function drawSaved(messages){
  const endReply=()=>{ if(live.row) closeReply(live.row); resetLive(); };
  endReply();
  // Every message scrolled to the end as it was added, and each time the browser laid out all of
  // the chat so far: 300 messages took two seconds to open.
  _drawing=true;
  try{ messages.forEach(m=>{ try{
    if(m.role==='user'){
      endReply();
      const row=addUser(m.content,{id:m.id,attachments:m.attachments}); row._versions=m.versions;
      if(m.summary_above) markSummary(row);
      if(m.note) addNote(m.note,{once:true});
    } else {
      // What has ended in the background between two replies is no part of the one before it.
      if(m.apart) endReply();
      liveThinking({text:(m.thinking||[]).join('\n\n'),ms:m.thinking_ms});
      addPlanBlock(m.plan,true);
      if(m.content&&!m.apart) showAnswer(m.content);
      // Chats from before the results were kept have only the names of their tools.
      const tools=m.tool_details||(m.tools||[]).map(t=>typeof t==='string'?{name:t,ok:true}:t);
      tools.forEach(t=>{
        const row=addToolRow(t);
        if(t.question) showQuestion(t.question,true);
        finishToolRow(row,t);
        if(t.plan) addPart(planCard(t.plan.text,t.plan.approved));
        if(t.widget) renderWidget(t.widget);
      });
      if(m.apart){ if(m.content) showAnswer(m.content); live.row.classList.add('apart'); endReply(); }
    }
    (m.notes||[]).forEach(addTurnNote);
    addEnding(m.ending);
    const stats=m.stats&&statsRow(m.stats); if(stats) placeStats(live.row,stats);
    if(m.stats&&live.row) live.row._model=m.stats.model;
  }catch(e){
    // One message that can't be drawn must not keep the whole chat shut.
    console.error('A message could not be drawn:',e); addNote('Part of this chat can\u2019t be shown.',true);
  } }); } finally { _drawing=false; }
  endReply(); syncAnswered();
  getThread().querySelectorAll('.msg-row.user').forEach(row=>{ if(row._versions) drawVersions(row); });
  fitCards(); if(_stick) scrollDown(true);
}
function setCurrent(cur){
  leaveReply(); const other=switchDraft(cur);
  state.currentId=cur.id; state.startedIn=cur.project_id||''; _chatWith=cur.model;
  adoptModel(cur.model);
  _userMsgIdx=0;
  setConversationTitle(cur.title);
  const s=$('#jSession'); if(s) s.textContent=(cur.id||'--------').slice(0,8).toUpperCase();
  setOrbLabel(cur.title||'New Chat');
  clearLog(); syncCloudNote(); lookBeside();
  hideContextMeter();
  if(!cur.messages||!cur.messages.length){ showEmpty(); compactOrb(false); if(other) goOnWaiting([]); return; }
  compactOrb(true);
  _stick=true;
  drawSaved(cur.messages); syncCloudNote();
  scrollDown(true);
  refreshContextMeter();
  if(cur.reply) joinReply(cur.reply); else if(other) goOnWaiting(cur.messages);
}

// ---- NETWORK ----------------------------------------------------------------
function appGone(){ return state.connection==='offline'||state.connection==='restarted'; }
function setConnectionState(kind){
  // "Local gateway ready" sat in the corner all day beside a green dot: a word nobody outside the
  // code uses, saying that nothing is wrong. Now it speaks up only when something is.
  const states={
    loading:{label:'Starting\u2026',title:'Cagentic is starting'},
    online:{label:'',title:''},
    offline:IS_REMOTE?{label:'Computer isn’t answering',title:'It may be asleep, or Cagentic or Tailscale is off.'}:{label:'Cagentic isn’t responding',title:'The window lost touch with the app behind it. If this stays, quit Cagentic and open it again.'},
    restarted:{label:'Reload this page',title:'Cagentic was started again, so this page isn’t connected to it any more. Reload the page to go on.'},
  };
  if(!states[kind]) kind='offline';
  state.connection=kind;
  const next=states[kind], status=$('.gateway-status'); if(status) status.title=next.title;
  const text=$('#gatewayStatusText'); if(text) text.textContent=next.label;
  const dot=$('#gatewayStatusDot'); if(dot) dot.className='gateway-status-dot '+(appGone()?'offline':kind);
  paintModelState();
}
function showBootState(kind,e){
  clearLog(); setEmptyMode(false);
  const wrap=document.createElement('div'); wrap.className='boot-state '+kind;
  if(kind==='loading'){
    wrap.setAttribute('role','status');
    wrap.innerHTML='<span class="boot-spinner" aria-hidden="true"></span><span>Starting Cagentic\u2026</span>';
  } else {
    // It said to "check that the local gateway is running" whatever had happened. After a restart of
    // the app this page has an old key, so there only a reload helps, not another try.
    const stale=e.status===403, why=e.status||e.isNetworkError?e.message:'Something went wrong while opening. Try again.';
    wrap.setAttribute('role','alert');
    wrap.innerHTML='<span class="boot-icon" aria-hidden="true"><svg class="ico"><use href="#i-warning"/></svg></span>'+
      '<div><h1>Cagentic didn\u2019t start</h1><p>'+esc(why)+'</p></div>'+
      '<button class="btn-primary boot-retry" type="button"><svg class="ico sm" aria-hidden="true"><use href="#i-retry"/></svg>'+(stale?'Reload':'Try again')+'</button>';
    wrap.querySelector('.boot-retry').onclick=stale?()=>location.reload():boot;
  }
  log.appendChild(wrap);
}
// Which chat this window shows. Another window may have opened a different one since, and what is
// typed here must not go into that one.
function shownChat(){ return {chat:state.currentId,empty:!getThread().querySelector('.msg-row')}; }
/* Answers can overtake each other, and many bring the whole list of chats as it was when they were
   made. The one to "New chat in this project" came in after the reply to the first message, and that
   chat was gone from the list; a new name turned back into the old one. An answer that was already on
   its way when the list changed isn't taken: the list is asked for again. */
const lists={clock:0,changed:0,timer:0};
function listsChanged(){ lists.changed=++lists.clock; }
function takeLists(path,data,asked){
  if(!data||!(data.chats||data.projects)||/export/.test(path)) return;
  if(asked>lists.changed){ listsChanged(); return; }
  if(data.chats) data.chats=state.chats;
  if(data.projects) data.projects=state.projects;
  const here=data.current&&state.chats.find(c=>c.id===data.current.id); if(here) data.current.title=here.title;
  clearTimeout(lists.timer); lists.timer=setTimeout(refreshChats,0);
}
const forChat=(path,{chat,empty}=shownChat())=>path+'?chat='+encodeURIComponent(chat||'')+(empty?'&empty=1':'');
// *patience* is the longest to wait, for a question that is asked again and again: a connection can
// die without a word (the computer slept), and one that waited for it for ever was the last. *stop*
// ends the request from outside.
let _leaving=false; // the page is being closed: what is sent now has to outlive it
async function api(path,body,patience=0,stop=patience?new AbortController():null){
  const asked=++lists.clock, timer=patience?setTimeout(()=>stop.abort(),patience):0;
  let r, data, unreadable=false;
  try{
    r=await fetch(path,{method:body?'POST':'GET',headers:{'Content-Type':'application/json'},body:body?JSON.stringify(body):undefined,signal:stop?stop.signal:undefined,keepalive:_leaving});
    try{ data=await r.json(); }catch(e){ if(!(e instanceof SyntaxError)) throw e; unreadable=true; }
  }catch(e){
    // The browser's own words are "Failed to fetch".
    const error=new Error('Cagentic isn\u2019t responding. If the app was closed, open it again.');
    error.isNetworkError=true;
    throw error;
  }finally{ clearTimeout(timer); }
  if(unreadable||!data){
    // Every start of the app hands out a new key, so a browser tab from before a restart (an update,
    // say) is refused from then on. "Unreadable response" gave no hint that a reload is all it takes.
    const error=new Error(r.status===403
      ?'This page isn\'t connected to Cagentic any more, most likely because the app was restarted. Reload the page.'
      :'Cagentic\u2019s answer couldn\u2019t be read. Try again, and if this stays, quit Cagentic and open it again.');
    error.status=r.status; throw error;
  }
  if(!r.ok||(data&&data.error)){
    const error=new Error((data&&data.error)||('Request failed ('+r.status+').'));
    error.status=r.status; throw error;
  }
  takeLists(path,data,asked);
  return data;
}
// A question of which only the newest counts: asked again, it takes the place of the one before. The
// browser has six connections to the app. A search typed letter by letter, while Hugging Face took ten
// seconds to answer, held all of them, and the next message waited for answers nobody wanted any more.
const _asking=new Map();
function apiNewest(kind,path,patience=0){
  const stop=new AbortController(); apiStop(kind); _asking.set(kind,stop);
  return api(path,undefined,patience,stop).finally(()=>{ if(_asking.get(kind)===stop) _asking.delete(kind); });
}
function apiStop(kind){ _asking.get(kind)?.abort(); }
// For what the person asked for and didn't get. A request the gateway turned down proves that it is
// there, so only one without any answer makes it "unavailable".
function noteFailure(what,e){
  setConnectionState(e&&e.isNetworkError?'offline':'online');
  const why=String((e&&e.message)||'Try again.').trim();
  addNote(what+' '+why.charAt(0).toUpperCase()+why.slice(1)+fullStop(why),true);
}
// The one that is missing there. What a hook says, for one, comes without.
function fullStop(text){ return /[.!?\u2026]$/.test(text)?'':'.'; }
function requireCurrent(result){
  const current=result&&result.current;
  if(!current||current.error){
    const error=new Error((current&&current.error)||'This chat didn\u2019t arrive complete. Try again.');
    if(current) error.status=409;   // it answered, and said why not
    throw error;
  }
  setTimeout(noteStandIn,0,current);   // when it has been drawn
  return current;
}
// A chat whose own model is gone, or has no key any more, opened with another one without a word.
function noteStandIn(current){
  const own=current.stands_in_for, now=current.model;
  if(!own||state.currentId!==current.id||state.busy) return;
  const cloud=modelParts(own.model).provider, by=now&&isCloudModel(now)&&!cloud?providerName(now)||'Ollama’s cloud':'';
  const why=own.why==='no_key'?'which needs a key '+(cloud==='openai'&&providerName(own.model)!=='OpenAI'?'for ':'from ')+providerName(own.model):own.why==='gone'?'which isn’t on this computer any more':'which can’t be used here';
  state.standIn=addNote('This chat was with '+modelTitle(own.model)+', '+why+'. '+
    (now?modelTitle(now)+' answers from here on'+(by?', so '+by+' will read this chat':'')+'.':'Choose another model to go on.'),
    {once:true,actions:[
      ...(own.why==='no_key'?[{label:'Add the key',keep:true,run:()=>openSettings('models',{focus:cloud==='anthropic'?'#setAnthropicKey':'#setOpenaiKey'})}]:[]),
      ...(own.why==='gone'?[{label:'Download it',keep:true,run:()=>findModel(own.model,true)}]:[]),
      {label:'Another model',keep:true,run:()=>toggleModelMenuSoon()}]})||state.standIn;
}
function setBootReady(ready){
  state.bootReady=!!ready;
  for(const id of ['modelSwitch','newMissionBtn','sidebarNewChatBtn','sidebarSettingsBtn']){
    const control=$('#'+id); if(control) control.disabled=!state.bootReady||(state.creatingChat&&/new/i.test(id));
  }
  syncComposerState();
}
// ---- MODEL NAMES AND SIZES ----------------------------------------------------
// One model used to go by five names, depending on the screen: "unsloth/Qwen4-35B-A3…" in the
// header until the menu had been opened once, "Qwen4-35B-A3B" in the menu, the whole Hugging Face
// path under Installed, "qwen4:35b-a3b" beside it. And by two sizes, 21.6 GB here and 20.1 GB there,
// because one screen divided by 1000s and the next by 1024s. Whatever a person reads now goes
// through modelTitle() and fmtSize(); the exact tag is the tooltip. model_names.py has the same rules for
// the sentences that Python writes, and a test holds the two together.
const _MODEL_WORDS={deepseek:'DeepSeek',gpt:'GPT',oss:'OSS',glm:'GLM',lfm:'LFM',bge:'BGE',vl:'VL',ocr:'OCR',moe:'MoE',qwq:'QwQ',
  qat:'QAT',smollm:'SmolLM',minicpm:'MiniCPM',codellama:'Code Llama',llava:'LLaVA',olmo:'OLMo',starcoder:'StarCoder',
  exaone:'EXAONE',tinyllama:'TinyLlama',embeddinggemma:'EmbeddingGemma',codegemma:'CodeGemma',medgemma:'MedGemma',
  // Every model offered for chat is tuned to follow instructions; Google spells that "-it".
  it:'',latest:'',gguf:'',i1:''};
// Families written with a space before the version ("Gemma 3"), unlike "Qwen3".
const _MODEL_SPACED=/^(gemma|llama|mistral|mixtral|ministral|magistral|devstral|codestral|phi|granite|falcon|command|hermes|dolphin|small|nemotron|yi|glm|olmo|exaone)(\d.*)$/i;
const _MODEL_BUILD=/(?:^|[-_.:@])((?:ud-)?(?:i?q\d+(?:_[a-z0-9]+)*|(?:bf|fp?)(?:16|32)|mxfp\d\w*|int[48]|[48]bit|\d+gb))$/i;
function _modelWord(word){
  const low=word.toLowerCase();
  if(Object.hasOwn(_MODEL_WORDS,low)) return _MODEL_WORDS[low];
  if(/^\d+(\.\d+)?[bmk]$/i.test(word)||/^[ae]\d+b$/i.test(word)) return word.toUpperCase();
  if(/^\d+x\d+b$/i.test(word)) return word.slice(0,-1).toLowerCase()+'B';
  const spaced=_MODEL_SPACED.exec(word);
  if(spaced) return _modelWord(spaced[1])+' '+spaced[2];
  // "lfm2.5" and "smollm3" are LFM2.5 and SmolLM3, with the version right behind the name.
  const versioned=/^([a-z]+)(\d.*)$/i.exec(word), family=versioned?versioned[1].toLowerCase():'';
  if(Object.hasOwn(_MODEL_WORDS,family)&&_MODEL_WORDS[family]) return _MODEL_WORDS[family]+versioned[2];
  return /[A-Z]/.test(word)||!word?word:word[0].toUpperCase()+word.slice(1);
}
function _modelWords(text){ return text.split(/[-_\s]+/).map(_modelWord).filter(Boolean).join(' ').replace(/\bGPT OSS\b/,'GPT-OSS'); }
const _modelParts=new Map();
// What a spec says about itself: a readable title, who published it, and which build of it.
function modelParts(spec){
  spec=String(spec||'');
  const known=_modelParts.get(spec); if(known) return known;
  const parts={title:'',owner:'',build:'',provider:''};
  const cloud=/^(openai|anthropic):(.*)$/.exec(spec);
  if(cloud) parts.provider=cloud[1];
  // A service in OpenAI's place has names of its own: "qwen/qwen3-8b", or the path of a file.
  const way=cloud?cloud[2].replace(/\.gguf$/i,'').split(/[\\/]/):[], own=way.pop()||'';
  if(/^(?:claude-|chatgpt|gpt-\d|o\d)/i.test(own)){
    const dated=/^(.*?)-(\d{8}|\d{4}-\d{2}-\d{2}|latest)$/.exec(own), id=dated?dated[1]:own;
    if(dated&&dated[2]!=='latest') parts.build=dated[2];
    parts.title=/^claude-/i.test(own)
      // claude-haiku-4-5 is Claude Haiku 4.5, and claude-3-5-sonnet is Claude 3.5 Sonnet.
      ?id.replace(/(\d)-(\d)(?!\d)/g,'$1.$2').split('-').map(w=>w?w[0].toUpperCase()+w.slice(1):w).join(' ')
      :id.replace(/^(chat)?gpt-/i,(m,chat)=>chat?'ChatGPT-':'GPT-').replace(/^(\S*?\d\w*(?:\.\d+)?)-(.*)$/,(m,head,rest)=>head+' '+rest.split('-').map(w=>/^(?:mini|nano|preview)$/.test(w)?w:_modelWord(w)).join(' '));
  } else {
    let name=cloud?own:spec.replace(/^ollama:/,''), tag='';
    const big=/^magnitude:hf:([^/]+)\/([^/]+)(?:\/(.*))?$/i.exec(name), found=/^magnitude:local:(.+):[^:]*$/i.exec(name);
    const hub=/^(?:hf\.co|huggingface\.co)\/([^/]+)\/([^/:]+)(?::(.*))?$/i.exec(name);
    if(big||hub){
      parts.owner=(big||hub)[1]; name=(big||hub)[2]; tag=(big||hub)[3]||'';
      const file=big?_MODEL_BUILD.exec(tag.replace(/(-\d{5}-of-\d{5})?\.gguf$/i,'')):null;
      parts.build=big?(file?file[1]:''):tag; tag='';
      // bartowski names a repository after both: "Qwen_Qwen3-0.6B", "google_gemma-3-12b-it".
      const both=/^([A-Za-z0-9-]+)_(.+)$/.exec(name);
      if(both&&(parts.owner==='bartowski'||both[2].toLowerCase().startsWith(both[1].toLowerCase()))) name=both[2];
    } else if(found) name=found[1];
    else {
      const at=name.replace(/^magnitude:/,'').split('/'), last=at.pop(), colon=last.indexOf(':');
      parts.owner=at.length&&at[at.length-1]!=='library'?at[at.length-1]:'';
      name=colon<0?last:last.slice(0,colon); tag=colon<0?'':last.slice(colon+1);
      const build=_MODEL_BUILD.exec(tag); if(build){ parts.build=build[1]; tag=tag.slice(0,build.index); }
    }
    // Hugging Face's own converter names a repository after the build too: "Foo-7B-Q4_K_M-GGUF".
    name=name.replace(/[-_.]gguf$/i,'');
    for(let build;(build=_MODEL_BUILD.exec(name))&&build.index;){ parts.build=parts.build||build[1]; name=name.slice(0,build.index); }
    // A name somebody typed ("My model") is already written for people.
    parts.title=/\s/.test(name)?name:_modelWords(name+' '+tag)||name;
    // "UD" says who squeezed it, which is not what tells two builds apart.
    parts.build=/^latest$/i.test(parts.build)?'':parts.build.replace(/^ud-/i,'').toUpperCase();
  }
  if(way.length===1) parts.owner=way[0];
  _modelParts.set(spec,parts);
  return parts;
}
// Every model that can be chosen, so that two builds of one model can be told apart by name.
function _knownModels(){
  const specs=new Set((state.settings&&state.settings.models)||[]);
  ((mm.catalog&&mm.catalog.groups)||[]).forEach(g=>g.models.forEach(m=>specs.add(m.spec)));
  mb.pulls.forEach(p=>specs.add(p.model));
  return [...specs];
}
// The known ones under each title, until one of the lists they come from is another one. Every row asked
// all the others for theirs, three times: with 200 models a letter in the search took a quarter of a second.
const _titled={from:[],by:new Map()};
function _sameTitle(me){
  const from=[state.settings&&state.settings.models,mm.catalog,mb.pulls], key=p=>p.provider+'\n'+p.title;
  if(!_titled.by.size||from.some((list,i)=>list!==_titled.from[i])){
    _titled.from=from; _titled.by=new Map();
    for(const s of _knownModels()){ const k=key(modelParts(s)), got=_titled.by.get(k); if(got) got.push(s); else _titled.by.set(k,[s]); }
  }
  return _titled.by.get(key(me))||[];
}
function modelTitle(spec){
  if(!spec) return '';
  const me=modelParts(spec), bare=mbKey(spec);
  const twins=_sameTitle(me).filter(s=>mbKey(s)!==bare);
  if(!twins.length) return me.title;
  const big=isBig(spec), engine=big?'Magnitude':'Ollama';
  const same=twins.filter(s=>modelParts(s).build===me.build), alike=same.filter(s=>modelParts(s).owner===me.owner);
  // One that was downloaded for both engines read "(LFM2.5-350M-GGUF:Q4_K_M)" and "(LFM2.5-350M-Q4_K_M.gguf)".
  // "qwen3:8b" and a copy of it called "qwen3-8b" are alike in all of that: then it is how they are spelled.
  const apart=twins.every(s=>isBig(s)!==big)?engine
    :alike.some(s=>isBig(s)===big)?spec.split('/').pop().replace(/^(ollama|openai|magnitude:local):|:latest$/g,'')
    :[me.build,same.length>alike.length?me.owner:'',alike.length?engine:''].filter(Boolean).join(', ');
  return apart?me.title+' ('+apart+')':me.title;
}
// Thousands, as Ollama, Hugging Face and LM Studio count, so a file has the size its download page says.
function fmtSize(n){
  n=+n||0;
  if(n>=1e11) return Math.round(n/1e9)+' GB';
  if(n>=1e9) return (n/1e9).toFixed(1).replace('.0','')+' GB';
  if(n>=1e6) return Math.round(n/1e6)+' MB';
  return n>0?Math.max(1,Math.round(n/1e3))+' KB':'';
}
function setModelBadge(){
  paintModelState(); syncModelNeed(); syncCloudNote();
  // Having a model or not changes what the first screen is for.
  if(log.querySelector('.j-empty')&&$('#app').classList.contains('no-model')===!!state.settings.model) showEmpty();
}
// Which model answers is the gateway's to say: an opened chat brings its own along, another window
// or /model changes it, a deleted one is replaced. Every answer that names it ends here, so the
// header, the menu and the settings can't each believe something else. *since* is mm.changes from
// before the request was sent: an answer from before the last change is out of date. *chat* is whose
// model it is, for an answer about the chat that is open in the gateway: another window can have
// opened that one, and its model stood in the header here, over a chat that another one answered.
function adoptModel(spec,since=mm.changes,chat=state.currentId){
  if(typeof spec!=='string'||choosing()||since!==mm.changes||chat!==state.currentId) return;
  const other=spec!==state.settings.model;
  if(other){ mm.changes++; state.standIn?.remove(); } // "X answers from here on" stood above another one's answers
  if(spec&&!state.settings.model) setTimeout(()=>{ sendWaiting(); watchChats(); },0);
  state.settings.model=spec; if(mm.catalog) mm.catalog.active=spec;
  if(other) refreshContextMeter(); // which asks whether there is a model
  setModelBadge(); refreshModelMenu(); syncAttachNote();
  if(other&&tnOpen()) tnLoadStatus();
  const got=mbPull(spec); if(got&&got.state==='done'&&!got.warning) mbDismiss(got.model);
}
// The gateway's settings, as a request sent at *since* got them.
function adoptSettings(settings,since){
  const {model=settings.model,effort}=state.settings||{};
  state.settings={...settings,model,effort:since===mm.changes?settings.effort:effort};
  adoptModel(settings.model,since,settings.chat); paintFree();
}
async function boot(){
  setBootReady(false);
  setConnectionState('loading'); showBootState('loading');
  try{
    const b=await api(forChat('/api/bootstrap',shownBefore()));
    if(!b||!b.current||b.current.error||!b.settings) throw new Error((b&&b.current&&b.current.error)||'The answer from Cagentic was incomplete.');
    state.chats=b.chats||[]; state.settings=b.settings; state.projects=b.projects||[];
    state.userName=b.user_name||''; state.commands=b.commands||[]; paintFree(); setComputer(b.computer);
    const vs=$('#versionSpan'); if(vs) vs.textContent=b.version||'--';
    setBootReady(true); loadComputers();
    setCurrent(b.current); takeBackUnsent(b.current); noteStandIn(b.current); renderSessions(); setConnectionState('online');
    stNoteFileProblem([b.settings.data_problem,b.settings.file_problem].filter(Boolean).join(' '));
    // What the model is doing, and which of the known ones are really installed: the header shows
    // both, so neither can wait until the menu is opened.
    memPoll(); loadModelCatalog(); mbTellInterrupted(); lookAtNotices();
    // Ready to type on launch, like every chat app; the skip link stays first in
    // the tab order for anyone who starts with Tab.
    if(!_visibleDialog()) input.focus();
    // "Use ChatGPT or Claude instead", said the button on the start screen. The page asked for Ollama
    // again, with that as its last line.
    if(IS_DESKTOP&&new URLSearchParams(location.search).get('open')==='keys'){
      history.replaceState(null,'',location.href.replace('&open=keys','')); NO_MODEL[1].run();
    }
  }catch(e){
    console.error('Opening failed:',e);
    setBootReady(false);
    setConnectionState(e.isNetworkError?'offline':'online'); showBootState('error',e);
  }
}
async function newChat(){
  if(!state.bootReady||state.creatingChat) return;
  state.creatingChat=true; setBootReady(true); closeModelMenu(); // asked for from inside it, with the keys
  const from=_draftKey;
  try{
    // What is typed from here on is for the new chat.
    switchDraft({});
    const r=await api('/api/chats/new',{}), current=requireCurrent(r); state.chats=r.chats; setCurrent(current); renderSessions();
    hush(); closeSessions(false,false); if(!movedOn()) input.focus(); setConnectionState('online');
    return true;
  }catch(e){
    state.sendInNewChat=false;
    // Still in the old chat, so its box comes back, unless something has been typed since.
    if(input.value.trim()) _draftKey=from; else if(from&&from!=='new') switchDraft({id:from,messages:[1]});
    noteFailure('Couldn’t start a new chat.',e);
  }finally{
    state.creatingChat=false; setBootReady(state.bootReady);
    if(state.sendInNewChat){ state.sendInNewChat=false; submit(); }
  }
}
// Opening a chat is mostly done to go on with it. On a touch screen that would push the keyboard over
// the conversation, so there the conversation gets the focus.
function focusChat(){ if(!_naming&&!movedOn()) (matchMedia('(hover: hover)').matches?input:log).focus(); }
// A chat takes a moment to arrive. Whoever is in the model menu or in a window by then stays there: the
// menu closed under the pointer, and the rest of a word went into the message box.
function movedOn(){ return modelMenuOpen()||!!_visibleDialog(); }
let _opening=0, _openingId='';
async function loadChat(id,job){
  if(!state.bootReady) return;
  const turn=++_opening; _openingId=id;
  // Its row at once. The one before it stood out until the chat had arrived, as if the click had missed.
  document.querySelectorAll('#sessionList .chat-item-j').forEach(row=>row.classList.toggle('active',row.dataset.id===id));
  try{
    // Already here, and drawing it anew would only interrupt the reply that is being written.
    if(id!==state.currentId||!state.busy){
      const since=mm.changes, r=await api('/api/chats/load',{id,job}), current=requireCurrent(r);
      if(turn!==_opening) return;   // another one was clicked since
      if(mm.taken.chat===id&&mm.taken.at>since) current.model=mm.taken.model; // chosen after this was written
      state.chats=r.chats; hush(); setCurrent(current); renderSessions();
    }
    closeSessions(false,false); setConnectionState('online'); requestAnimationFrame(focusChat);
  }catch(e){ renderSessions(); await switchFailed('Couldn’t open the chat.',e); }
  finally{ if(turn===_opening) _openingId=''; }
}
async function deleteChat(id){
  if(!state.bootReady) return;
  const shown=id===state.currentId;
  try{
    const r=await api('/api/chats/delete',{id,shown}), current=requireCurrent(r); state.chats=r.chats; state.projects=r.projects||state.projects;
    // Only the window that showed it gets another chat, an empty one with the cursor in its box.
    if(shown&&id===state.currentId){ hush(); setCurrent(current); requestAnimationFrame(focusChat); }
    forgetDraft(id); renderSessions(); closeSessions(false,false); setConnectionState('online');
  }catch(e){ await switchFailed('Couldn’t delete the chat.',e); }
}
// The list may be why: a chat deleted in the terminal, or in another window, still stood in it.
async function switchFailed(what,e){
  if(e&&e.status) await refreshChats();
  noteFailure(what,e);
}
async function refreshChats(){
  const since=mm.changes;
  try{
    const b=await api(forChat('/api/bootstrap')), current=requireCurrent(b); state.chats=b.chats||[]; state.projects=b.projects||[];
    if(current.id===state.currentId) adoptModel(b.model,since);
    renderSessions(); setConversationTitle(currentTitle());
    adoptIds(current); setConnectionState('online');
  }catch(e){ setConnectionState('offline'); }
}

// Coming back to the window. It stays open for days in the tray, and the terminal and the side panel
// in Chrome write chats too: "Today" was yesterday, and their chats showed up only after a message.
let _caughtUpAt=0, _catchLater=0;
async function catchUp(){
  // Back again within moments: once they are over. Going to and fro between two windows, the last
  // look was the one that counted for nothing, and the old chat stood there.
  clearTimeout(_catchLater); const soon=_caughtUpAt+3000-Date.now();
  if(soon>0){ _catchLater=setTimeout(()=>{ if(!document.hidden) catchUp(); },soon); return; }
  if(!state.bootReady||state.busy||state.creatingChat) return;
  _caughtUpAt=Date.now();
  let b;
  try{ b=await api(forChat('/api/bootstrap')); requireCurrent(b); }catch(e){ return; }
  if(state.busy||state.creatingChat||!Array.isArray(b.chats)) return;
  if((b.user_name||'')!==state.userName){ state.userName=b.user_name||''; if(log.querySelector('.j-empty')) showEmpty(); }
  const day=new Date().toDateString(), same=JSON.stringify([b.chats,b.projects])===JSON.stringify([state.chats,state.projects]);
  // A message that was sent, asked again or taken back elsewhere, or another version of it. All of
  // them count, not only the last: one that was sent there just before one from here stayed unseen.
  const rows=[...getThread().querySelectorAll('.msg-row.user')], asked=b.current.messages.filter(m=>m.role==='user');
  const changed=b.current.id===state.currentId&&(b.current.reply||rows.length!==asked.length||rows.some((row,i)=>row._id&&row._id!==asked[i].id));
  if(same&&!changed&&day===_listDay) return;   // drawing it again could swallow the click that brought them back
  const listed=chats=>chats.some(c=>c.id===state.currentId);
  if(b.current.id!==state.currentId&&listed(state.chats)&&!listed(b.chats)) return startOver();
  state.chats=b.chats; state.projects=b.projects||[];
  if(changed) setCurrent(b.current);
  setConversationTitle(currentTitle()); renderSessions();
}
// The chat in this window was deleted in another one, or by the terminal. Its messages stood here all
// the same, and every Enter said once more that it is gone. *text* was on its way into it.
async function startOver(text='',presentation={}){
  if(state.busy) finishTurn(false,false);
  const typed={displayText:input.value,attachments:_attachments};
  input.value=''; _attachments=[];
  const began=await newChat();
  restoreComposerDraft('',typed);
  if(!began) return false;
  if(text) restoreComposerDraft(text,presentation);
  addNote('The chat that was open here was deleted in another window. This is a new one'+(somethingToSend()?', with what you wrote in the box.':'.'));
  return true;
}
window.addEventListener('focus',()=>setTimeout(catchUp,300));
// With two windows, what is chosen in this one (a model, a folder) is for the chat it shows.
window.addEventListener('focus',()=>{
  const since=mm.changes;
  if(state.bootReady&&!state.creatingChat) api('/api/chats/shown',shownChat()).then(r=>adoptModel(r.model,since,r.chat)).catch(()=>{});
});

// ---- MODEL SWITCHER ---------------------------------------------------------
// The menu is drawn from the gateway's catalog (groups, sizes, short names). Until that answers,
// and if it ever fails, it is drawn from the plain list in settings, so it never opens empty.
const mm={catalog:null,html:'',seq:0,at:0,rows:[],changes:0,switching:false,chat:'',whose:{},sent:false,others:[],taken:{},settled:null,wish:'',effort:'',why:'',sees:false};
const MM_GROUPS=['local','openai','anthropic'];
function fallbackCatalog(){
  const by={local:[],openai:[],anthropic:[]};
  (state.settings.models||[]).forEach(m=>{
    const p=/^(openai|anthropic):/.exec(m);
    by[p?p[1]:'local'].push({spec:m,name:modelTitle(m),owner:modelParts(m).owner,source:'',size:0,params:'',quant:''});
  });
  return {active:state.settings.model,local_available:true,
    groups:MM_GROUPS.filter(id=>by[id].length).map(id=>({id,label:id==='local'?'On this computer':providerName(id+':'),models:by[id]}))};
}
// Ollama lists its cloud models with the rest, but they aren't "On this computer".
function cloudApart(groups){
  return groups.flatMap(g=>{
    if(g.id!=='local') return [g];
    const [here,away]=[false,true].map(far=>g.models.filter(m=>!!m.remote===far));
    return [{...g,models:here},{...g,id:'ollama-cloud',label:'Ollama cloud',models:away}].filter(x=>x.models.length);
  });
}
async function loadModelCatalog(){
  const seq=++mm.seq, since=mm.changes;
  try{
    const c=await apiNewest('catalog','/api/models/catalog');
    if(seq!==mm.seq||!c||!Array.isArray(c.groups)) return;
    c.groups=cloudApart(c.groups); mm.catalog=c; syncAttachNote();
    if(since===mm.changes) state.settings.effort=c.effort||state.settings.effort;
    adoptModel(c.active,since,c.chat); setModelBadge(); refreshModelMenu(); stFillModels(); drawFirstModel();
    // Before the Models window opens: a moment after it, the number pushed the tabs aside.
    if(c.installed!=null&&!mbIsOpen()) mbCountInstalled(c.installed);
    // Another window gave OpenAI's place to somebody else, and who reads a message is in the settings.
    const there=c.groups.find(g=>g.id==='openai'), at=_stNewest;
    if(there&&there.label!==providerName('openai:')) api('/api/settings').then(s=>{ if(at===_stNewest) adoptSettings(s,since); }).catch(()=>{});
  }catch(e){}
}
// -- what is in memory --
// Ollama keeps a model in memory to answer quickly and frees it when it likes, so the gateway is
// asked again while anything on screen shows it, and every second while one is on its way in or
// out. Rows are painted in place: redrawing them would drop keyboard focus from the button just
// pressed and reset the marked row.
const mem={known:false,ollama:'',problem:'',available:false,big:false,unified:false,rows:new Map(),also:new Map(),since:new Map(),timer:0,seq:0,failed:0,patience:15000,stale:false,slowSince:0};
// "gemma4" and "gemma4:12b" are one file, and in memory once: its row is found by each of its names.
function memKey(name){ const key=mbKey(String(name||'').replace(/^ollama:/,'')); return mem.also.get(key)||key; }
function memRow(name){ return mem.rows.get(memKey(name)); }
// Two engines run local models: Ollama, and Magnitude for the ones bigger than the graphics card.
// Only the start of a model's name tells them apart here.
function isBig(name){ return /^magnitude:/.test(name||''); }
function memCan(name){ return isBig(name)?mem.big:mem.available||mem.ollama==='starting'||!!memRow(name); }
function memSince(name){ return mem.since.get(memKey(name))||0; }
// What a load waits for. The message that waits for it hears of a change before the list does.
function loadHeldBy(spec){
  return wait.told&&wait.phase==='loading'&&wait.spec===spec?wait.waitsFor:(memRow(spec)||{}).waits_for||'';
}
// Since when, for the header and for the message that waits for it: they stood there with 7 and 8 seconds.
// "Waiting for the reply in X 2m 24s" went on as "Loading Y into memory 2m 25s" in its first second.
function loadSince(spec){
  const at=[memSince(spec),wait.phase==='loading'&&wait.spec===spec?wait.since:0].filter(Boolean);
  if(!at.length) return 0;
  return Math.max(Math.min(...at),loadWaits(spec,loadHeldBy(spec))?0:loadWaited.get(memKey(spec))||0);
}
// -- what the model in use is doing --
// The dot beside its name was green whenever this page could reach Cagentic: with the model not
// loaded, during a minute of loading, after it was deleted, and with Ollama stopped. It is about the
// model now, in the same words and colours wherever a model is shown.
function catalogRow(spec){
  for(const g of (mm.catalog&&mm.catalog.groups)||[]){ const hit=g.models.find(m=>m.spec===spec); if(hit) return hit; }
  return null;
}
function isCloudModel(spec){ return !!modelParts(spec).provider||!!(catalogRow(spec)||{}).remote; }
function modelState(spec){
  if(!spec) return {kind:'none'};
  if(isCloudModel(spec)) return {kind:'cloud'};
  if((catalogRow(spec)||{}).missing) return {kind:'missing'};
  const row=memRow(spec), waited=wait.phase==='loading'&&wait.spec===spec;
  // What was in memory when it last answered is no news any more once it has been silent for a while.
  // Nor is a failure while a message has it tried again: "Couldn't load" stood over "Loading".
  const silent=ollamaSilent()&&!isBig(spec)&&!state.busy, old=row&&(row.state==='loaded'?silent:row.state==='error'&&waited);
  // Nothing is wrong with a model that Ollama wasn't there to load.
  if(row&&!old&&row.code==='not_running'&&ollamaOff()&&!isBig(spec)) return {kind:'off'};
  if(row&&!old&&/^(loading|unloading|loaded|error)$/.test(row.state))
    return {kind:row.state,row:row.state==='loading'?{...row,waits_for:loadHeldBy(spec)}:row,since:loadSince(spec)};
  // A message loads its model too, and Ollama says nothing about that until it is done.
  if(waited) return {kind:'loading',row:{waits_for:wait.waitsFor},since:loadSince(spec)};
  if(mem.ollama==='starting'&&!isBig(spec)) return {kind:'starting'};
  if(silent) return {kind:'silent'};
  if(mem.known&&!memCan(spec)) return {kind:'off'};
  return {kind:'idle'};
}
// Who answers for a cloud model. OpenAI's place can be taken by a service with an address of its own,
// and "Your messages are sent to OpenAI" was said of an LM Studio on the same desk. "" for Ollama's.
function providerOf(spec){ return ((state.settings&&state.settings.providers)||{})[modelParts(spec).provider]||{}; }
function providerName(spec){ return providerOf(spec).name||{openai:'OpenAI',anthropic:'Anthropic'}[modelParts(spec).provider]||''; }
// Where their accounts are topped up. A service in OpenAI's place has a page that nobody here knows.
const BILLING={OpenAI:'https://platform.openai.com/settings/organization/billing/overview',Anthropic:'https://platform.claude.com/spending/billing'};
function atHome(spec){ return modelParts(spec).provider==='openai'&&!!providerOf(spec).at_home; }
function describeModel(spec){
  const st=modelState(spec), name=modelTitle(spec), secs=st.since?Math.floor((Date.now()-st.since)/1000):0;
  if(st.kind==='none'){
    const p=comingModel(); if(!p) return {dot:'',text:'',tip:'Choose a model to chat with'};
    return {dot:'busy',text:p.waiting?'Waiting':p.usable||p.state==='done'?'Almost ready':'Downloading'+(p.total?' '+mbPercent(p)+'%':'…'),tip:'It answers your messages as soon as it is here.'};
  }
  if(st.kind==='cloud'){
    const who=providerName(spec)||'Ollama';
    return {dot:'',text:atHome(spec)?who:'Cloud',tip:name+' runs '+(/[.:]/.test(who)?'at '+who:'on '+who+'’s servers')+'. Your messages are sent there.'};
  }
  if(st.kind==='missing') return {dot:'bad',text:'Not installed',tip:name+' isn’t on this computer any more. Choose another model, or download it again.'};
  if(st.kind==='off') return {dot:'bad',text:isBig(spec)?'Can’t run':'Ollama is off',tip:isBig(spec)?name+' needs Magnitude, which isn’t installed.':mem.problem||'Ollama runs the models on this computer, and it isn’t running.'};
  if(st.kind==='silent') return {dot:'bad',text:'Ollama isn’t answering',tip:'Ollama is open but has stopped answering. If it stays like this, quit it and start it again.'};
  if(st.kind==='starting') return {dot:'busy',text:'Starting Ollama…',tip:loadStep(spec,'engine')};
  if(st.kind==='loading'){
    const waits=loadWaits(spec,st.row.waits_for), step=loadStep(spec,st.row.waits_for);
    return {dot:'busy',text:(waits?'Waiting':'Loading')+(secs>=2?' '+fmtSeconds(secs*1000):'…'),tip:waits?waits+'.':name+' is being put into memory.'+(step?' '+step:'')};
  }
  if(st.kind==='unloading') return {dot:'busy',text:memDetail(st.row),tip:name+(st.row.waits_for?' leaves memory as soon as the reply is done.':' is leaving memory.')};
  if(st.kind==='error') return {dot:'bad',text:'Couldn’t load',tip:st.row.error||'Couldn’t load '+name+'.'};
  if(st.kind==='loaded') return {dot:'ready',text:'',tip:name+' is in memory and ready.'};
  return {dot:'idle',text:'',tip:name+' isn’t in memory yet. Your next message loads it.'};
}
// While there is none to answer yet: the download that is taken as soon as it is here. The header said
// "Choose a model" beside "Your model is on its way".
function comingModel(){
  const p=state.settings.model?null:firstPull();
  // Also for the moment between its last byte and its being chosen.
  return p&&!p.stopping&&(p.state==='running'||p.state==='done'&&!p.warning)?p:null;
}
function paintModelState(){
  const sw=$('#modelSwitch'), dot=$('#msDot'), text=$('#msState'); if(!sw||!dot||!text||!state.settings) return;
  const spec=modelNamed(); if(spec===undefined&&!appGone()) return; // it hasn't said yet, and "Choose a model" isn't so
  const now=appGone()?{dot:'bad',text:'',tip:'Cagentic isn’t responding'}:describeModel(spec);
  const named=spec||(comingModel()||{}).model, title=named?modelTitle(named):'Choose a model', name=$('#msName');
  if(name.textContent!==title) name.textContent=title;
  dot.className='ms-dot '+now.dot; dot.classList.toggle('hidden',!now.dot);
  if(text.textContent!==now.text) text.textContent=now.text;
  text.classList.toggle('hidden',!now.text); text.classList.toggle('is-bad',now.dot==='bad');
  sw.title=now.tip+(spec?'\n'+spec.replace(/^ollama:/,''):'');
  sw.setAttribute('aria-label',(named?'Model: '+title:title)+(now.text?', '+now.text:''));
  paintLastEnding();
}
function memPending(){ return [...mem.rows.values()].some(r=>r.state==='loading'||r.state==='unloading'); }
function memWatched(){
  return modelMenuOpen()||(!$('#modelsModal').classList.contains('hidden')&&mb.tab==='installed');
}
function memApply(r){
  if(!r||!Array.isArray(r.models)) return;
  // Older than the words arriving: the gateway tells what it saw last while the engine is too busy
  // to be asked.
  const said=r.models.find(m=>[m.name,...m.also||[]].some(n=>mbKey(n)===lastWord.key));
  mem.stale=Date.now()-lastWord.at<2000&&!(said&&/^(?:loaded|unloading)$/.test(said.state));
  if(mem.stale) return;
  const before=mem.rows, turned=!!mem.ollama&&mem.available!==!!r.available, was=mem.ollama+mem.problem;
  mem.ollama=r.ollama||(r.available?'running':'stopped'); mem.problem=r.problem||''; mem.available=!!r.available; mem.big=!!r.big; mem.unified=!!r.unified; mem.reading=r.reading||null;
  mem.known=mem.available||mem.ollama!=='slow';  // slow to say anything at all isn't off
  mem.slowSince=mem.ollama==='slow'?mem.slowSince||Date.now():0;
  for(const m of r.models) if(m.error) m.error=namedAsHere(m.error);
  mem.rows=new Map(r.models.map(m=>[mbKey(m.name),m]));
  mem.also=new Map(r.models.flatMap(m=>(m.also||[]).map(n=>[mbKey(n),mbKey(m.name)])));
  for(const [key,m] of mem.rows){
    if(m.state==='loading'&&!mem.since.has(key)) mem.since.set(key,Date.now()-(+m.since||0)*1000);
    if(m.state==='loading'&&m.waits_for) noteHeld(m.name,m.waits_for,Date.now());
    if(m.state==='loaded'&&mem.since.has(key)) noteLoadTime(m.name,mem.since.get(key),Date.now());
  }
  // Anything on screen that already shows it needs no message on top of it: they used to land on
  // the menu's own search box, repeating the row below.
  const seen=!$('#modelMenu').classList.contains('hidden')||(!$('#modelsModal').classList.contains('hidden')&&mb.tab==='installed')||!!wait.phase;
  if(!seen) for(const [key,was] of before){
    const now=memRow(was.name);
    if(was.state==='loading'&&now&&now.state==='loaded'){
      // Beside the model's name it says so every time. A notice is for a wait worth looking away for:
      // it came up over the question after every few seconds that a model needs once you write.
      if(!state.busy&&!input.value.trim()&&Date.now()-(mem.since.get(key)||Date.now())>=10000) toast(modelTitle(was.name)+' is ready');
    }
    else if(was.state==='loading'&&now&&now.state==='error'){
      // Some reasons begin with the model's name: "Qwen3 8B couldn't be loaded. Qwen3 8B isn't installed."
      const fix=loadFix(now), name=modelTitle(was.name), why=now.error||'Try again.';
      // The message that waited for it has just said so, with the same button, and the notice lay over it.
      if(memKey(wait.spec)===key&&wait.leftIn===state.currentId&&Date.now()-wait.left<5000) continue;
      toast(why.startsWith(name+' ')?why:name+' couldn’t be loaded. '+why,true,fix?{label:fix[0],run:fix[1]}:null); $('#appToast')._about=key;
    }
    else if(was.state==='unloading'&&now&&now.state==='loaded'&&now.error) toast(modelTitle(was.name)+' is still in memory. '+now.error,true);
    else if(was.state==='unloading'&&!now&&memCan(was.name)) toast(modelTitle(was.name)+' is unloaded');
  }
  for(const key of [...mem.since.keys()]) if((mem.rows.get(key)||{}).state!=='loading') mem.since.delete(key);
  const mine=state.settings.model;
  if((before.get(memKey(mine))||{}).state==='loading'&&(memRow(mine)||{}).state==='loaded') readAhead();
  memPaint(); syncWait(); paintModelState();
  if(mem.ollama+mem.problem!==was) drawFirstModel();
  if(!mb.known&&!mb.listError&&mb.tab==='installed'&&mbIsOpen()&&ollamaSilent()) mbShowInstalled(); // grey bars for as long as it hung
  if(turned) loadModelCatalog();  // Ollama went or came back, and its models with it
}
function memDetail(row){
  if(!row) return '';
  const waits=row.state==='loading'?loadWaits(row.name,row.waits_for):'';
  if(row.state==='loading') return waits?waits+'…':firstLoad(row.name)?'Loading. The first time can take a few minutes.':'Loading into memory…';
  if(row.state==='unloading') return row.waits_for==='reply'?'Unloads after the reply':'Unloading…';
  if(row.state==='error'||row.error) return row.error||'It couldn’t be loaded.';
  if(row.state!=='loaded') return '';
  // One line: how long it stays, or, when part of it is on the processor, why it is slow.
  // Beside the size of the file, "Loaded · 1.5 GB" was a second number for one model.
  return ['Loaded'+(row.size?', using '+fmtSize(row.size):''),memSlow(row)||memStays(row)].filter(Boolean).join(' · ');
}
// Apple silicon has one memory for everything, so a share means nothing there. But a part that found no
// room beside a long context runs on the processor there too, and Ollama only says so in its log.
function memSlow(row){ return mem.unified?(row.spilled?'partly on the processor':''):row.cpu_percent>0?(row.cpu_percent<100?'partly ':'')+'on the processor':''; }
// A mixture of experts is made for a part of it on the processor, and is what we recommend for just that
// ("Best for this computer", "Runs well"). Tuning then said in orange that it is slow.
function memFine(row){ return !mem.unified&&!!row.mixture&&row.cpu_percent<100&&memSet(row)==null; }
// How many layers the person put on the graphics card, if that is what the model was loaded with.
function memSet(row){ return row.reload||isBig(row.name)?null:(state.settings.tuning||{}).num_gpu??null; }
// Why it is slow. With all of it on the processor there may be no graphics card to blame at all.
function memWhy(row){
  const share=row.cpu_percent, set=memSet(row);
  if(mem.unified) return 'Part of it runs on the processor, because there is too little memory for all of it. That makes it much slower.';
  if(set!=null) return (share<100?share+'% of it':'All of it')+' runs on the processor, because “Layers on the graphics card” is '+set+' in Settings > Tuning. That makes it slower.';
  if(memFine(row)) return share+'% of it runs on the processor, which suits this kind of model: it uses only a small part of itself for each word.';
  return share<100?share+'% of it runs on the processor, because the graphics card is too small for all of it. That makes it slower.'
    :'It runs on the processor alone, which makes it slower.';
}
function memStays(row){
  if(row.expires_in==null) return '';
  const min=Math.max(1,Math.round(row.expires_in/60));
  return 'unloads in '+(min>=90?Math.round(min/60)+' h':min+' min');
}
function memTip(row){
  if(!row||row.state!=='loaded') return '';
  const slow=memSlow(row), stays=memStays(row);
  return [slow?memWhy(row):'',
    stays?'It '+stays+' if you don’t use it. The next message loads it again.':row.idle_minutes
      ?'It goes after '+(row.idle_minutes===60?'an hour':row.idle_minutes+' minutes')+' without use, or when memory runs short. The next message loads it again.':'It stays in memory until you unload it.'].filter(Boolean).join('\n');
}
// What helps with a model that couldn’t be loaded, by the `code` of its row: [what the button says,
// what it does], or null when nothing here does. "Try again" stood beside every reason, also beside a
// file that can’t be read, and the way out was a sentence about another window.
function loadFix(row){
  const name=row.name, big=isBig(name), again=()=>memAct('/api/models/load',{model:name});
  if(/^Ollama isn.t installed/.test(row.error)) return ['Get Ollama',getOllama];
  if(row.code==='not_running'&&!big) return mem.problem?null:['Start Ollama',again]; // a load starts it by itself
  if(row.code==='not_installed') return ['Download it',()=>{ closeModelMenu(); findModel(name,true); }];
  if(row.code==='no_memory'&&memOthers(name).length) return ['Unload the others',()=>memAlone(name).then(again)];
  if(row.code==='no_memory'&&!big) return ['Lower the context length',()=>{ closeModelMenu(); closeModels(); openSettings('tuning',{focus:'#tn-num_ctx'}); }];
  if(row.code==='cant_run') return /download it again/.test(row.error)&&!big?['Download it again',()=>fetchAgain(name)]:null;
  return ['Try again',again];
}
function memOthers(name){ return [...mem.rows.values()].filter(r=>/^(?:loaded|loading|unloading)$/.test(r.state)&&mbKey(r.name)!==memKey(name)); }
// Frees every other model, and waits until they are gone or it is clear that one stays.
async function memAlone(name){
  await memAct('/api/models/unload',{all:true});
  for(let i=0;i<40&&memOthers(name).some(r=>r.state==='unloading');i++) await new Promise(r=>setTimeout(r,500));
}
// A download over a damaged file finds that file and leaves it, so it is deleted first.
function fetchAgain(name){
  const row=mbInstalledRow(name)||catalogRow(name)||{}, title=modelTitle(name);
  closeModelMenu();
  showConfirm('Its file on this computer is damaged, so it is deleted first'+(row.size?'. The download is '+fmtSize(row.size):'')+'.',async()=>{
    try{ mbTakeInstalled(await api('/api/models/delete',{model:name})); }catch(e){ mbToast(mbWhy(e),true); return; }
    mbRefreshSettings(); mbStartPull(name,title);
  },{title:'Download '+title+' again?',ok:'Download again',danger:false});
}
function memPaint(){
  const chosen=mbKey(String(state.settings.model||'').replace(/^ollama:/,''));
  document.querySelectorAll('[data-mem]').forEach(b=>{
    const row=memRow(b.dataset.mem), state=row?row.state:'', name=modelTitle(b.dataset.mem);
    const fix=state==='error'?loadFix(row):null;
    const text=state==='loaded'?'Unload':state==='loading'?'Cancel':state==='unloading'?'Unloading':state==='error'?fix?fix[0]:'':'Load';
    // Choosing a model already loads it, so only the one in use offers Load.
    const spare=(!state||state==='error')&&mbKey(b.dataset.mem.replace(/^ollama:/,''))!==chosen;
    b.classList.toggle('hidden',!memCan(b.dataset.mem)&&!fix||spare||!text);
    b.classList.toggle('is-in',!!state&&state!=='error');
    // aria-disabled, not disabled: a disabled button loses the keyboard focus it was pressed with.
    b.setAttribute('aria-disabled',state==='unloading'?'true':'false');
    b.setAttribute('aria-label',text+' '+name);
    b.title=state==='loaded'?'Free the memory this model is using. It loads again when you message it.'
      :state==='loading'?'Stop loading this model':state==='unloading'||fix?'':'Put this model in memory now, so its first reply is quick';
    if(b.textContent!==text) b.textContent=text;
  });
  document.querySelectorAll('[data-mem-detail]').forEach(el=>{
    const has=memRow(el.dataset.memDetail), row=memCan(el.dataset.memDetail)||has&&has.state==='error'?has:null, text=memDetail(row);
    el.textContent=text; el.title=memTip(row)||text; el.classList.toggle('hidden',!text);
    el.classList.toggle('is-bad',!!row&&(row.state==='error'||!!row.error));
    el.classList.toggle('is-in',!!row&&row.state==='loaded');
  });
  const inside=[...mem.rows.values()].filter(r=>r.state==='loaded'), total=inside.reduce((a,r)=>a+r.size,0);
  document.querySelectorAll('[data-mem-total]').forEach(el=>{
    // One model in memory has its own Unload right there; a second button for it is only a puzzle.
    el.classList.toggle('hidden',inside.length<2);
    if(inside.length>1) el.querySelector('span').textContent=inside.length+' models loaded'+(total?' · '+fmtSize(total):'');
  });
  paintOllamaStrip();
  if(tnOpen()) tnPaintStatus();
  // Magnitude says what sizes a model takes only while it runs, which it does now.
  const ofBig=state.settings.model;
  if(tnOpen()&&isBig(ofBig)&&_tuneStatus&&!tnSizes().length&&_tnSizesFor!==ofBig&&modelState(ofBig).kind==='loaded'){ _tnSizesFor=ofBig; tnLoadStatus(); }
  // "Couldn't be loaded" goes when it is loaded again, or gone.
  const said=$('#appToast'); if(said&&said._about&&said._about!=='download'&&(mem.rows.get(said._about)||{}).state!=='error') said.onclick();
}
// -- Ollama itself --
// "Some models may be missing" said nothing about why or what to do. One line, one button, and it
// goes away by itself when Ollama is back.
function ollamaOff(){ return mem.ollama==='stopped'; }
// Open, but it hasn't said a word for a while.
function ollamaSilent(){ return !!mem.slowSince&&Date.now()-Math.max(mem.slowSince,lastWord.at)>8000; }
// What to say while it isn't there, and the one button that helps. "Start Ollama" stood on every
// screen, also on a computer without Ollama, where all it could answer was that it isn't installed.
function ollamaAway(p=mem.problem){
  const does='It downloads and runs the models on this computer', button=(at,text)=>cls=>'<button class="'+cls+'" type="button" '+at+'>'+text+'</button>';
  if(/isn.t installed/.test(p)) return {title:'Ollama isn’t installed yet',text:does+', and it is free. Once it is installed, this goes on by itself.',button:button('data-ollama-get','Get Ollama')};
  if(/^Ollama can.t be reached/.test(p)) return {title:'Ollama can’t be reached',text:p.replace(/^Ollama can.t be reached at (\S+)\. /,(all,at)=>at+' doesn’t answer. '),button:button('data-ollama-address','Change the address')};
  if(p) return {title:'Ollama isn’t running',text:p.replace(/^Ollama isn.t running\. /,''),button:()=>''};
  return {title:'Ollama isn’t running',text:does+'.',button:button('data-ollama-start','Start Ollama')};
}
function paintOllamaStrip(){
  const starting=mem.ollama==='starting', off=ollamaOff()||starting;
  document.querySelectorAll('[data-ollama-off]').forEach(el=>{
    // Settings says it above the button already.
    const words=el.querySelector('span'), text=starting?'Ollama is starting…':mem.problem||'Ollama isn’t running, so the models on this computer can’t answer.';
    if(off&&words&&words.textContent!==text) words.textContent=text;
    // Not where it can't help: Ollama isn't installed, or runs on another computer.
    const start=el.querySelector('[data-ollama-start]'), help=off&&mem.problem?ollamaAway().button(start.className.replace(' hidden','')):'';
    const way=el.closest('.st-provider')&&/data-ollama-address/.test(help)?'':help; // the box is right above it
    start.classList.toggle('hidden',starting||!!mem.problem);
    if((el._way||'')!==way){ el._way=way; el.querySelectorAll('[data-ollama-get],[data-ollama-address]').forEach(b=>b.remove()); start.insertAdjacentHTML('afterend',way); }
    if(el.classList.contains('hidden')===!off) return;
    el.classList.toggle('hidden',!off);
    if(!off){ loadModelCatalog(); if(!$('#modelsModal').classList.contains('hidden')&&mb.tab==='installed') mbRefreshInstalled(); }
  });
  if(!$('#settingsModal').classList.contains('hidden')) stRenderProviders();
}
async function startOllama(){
  const all=document.querySelectorAll('[data-ollama-start]');
  all.forEach(b=>{ b.disabled=true; b.textContent='Starting…'; });
  const asked=api('/api/ollama/start',{});
  memPoll();  // it says "starting" everywhere from now on
  try{ await asked; }
  catch(e){ toast(e.message||'Couldn’t start Ollama. Open it yourself, then try again.',true); }
  all.forEach(b=>{ b.disabled=false; b.textContent='Start Ollama'; });
  await memPoll();
  return mem.available;
}
document.addEventListener('click',e=>{
  const at=what=>e.target.closest&&e.target.closest('[data-ollama-'+what+']');
  if(at('start')) startOllama(); else if(at('get')) getOllama();
  else if(at('address')){ closeModelMenu(); closeModels(); openSettings('models',{focus:'#setOllamaHost'}); }
},true);
// A click on a link, which the desktop window opens in the browser.
function openSite(url){ Object.assign(document.createElement('a'),{href:url,target:'_blank',rel:'noopener noreferrer'}).click(); }
function getOllama(){ openSite('https://ollama.com/download'); }
async function memPoll(){
  clearTimeout(mem.timer); const seq=++mem.seq;
  try{ const r=await apiNewest('loaded','/api/models/loaded',mem.patience); if(seq===mem.seq){ memFound(); memApply(r); } }
  catch(e){ if(seq===mem.seq) memLost(e); }
  if(seq===mem.seq) mem.timer=setTimeout(memPoll,memEvery());
}
// Cagentic itself didn't answer. That says nothing about Ollama or about what is in memory, but the
// header went on saying "ready", or "Ollama is off". One request can get lost when the computer wakes
// up, so it takes two in a row.
function memLost(e){
  const restarted=e.status===403;  // the page's key is from before the restart; sayRestarted() offers the reload
  if(++mem.failed<2&&!restarted) return;
  mem.rows=new Map(); mem.since.clear(); mem.ollama=mem.problem=''; mem.known=mem.available=mem.big=false;
  if(state.bootReady&&(restarted||e.isNetworkError)) setConnectionState(restarted?'restarted':'offline');
  memPaint(); paintModelState();
}
// A reply knows more about its engine than the last look at it, which can be 20 seconds old: a model
// that is writing is in memory. "Ollama is off" stood over an answer being written, and the green dot
// over one that had broken off because Ollama was gone.
const lastWord={key:'',at:0};
function memHeard(){
  const spec=wait.spec; if(!spec||isCloudModel(spec)) return;
  const name=spec.replace(/^ollama:/,''), key=memKey(name);
  lastWord.key=key; lastWord.at=Date.now();
  if(/^(?:loaded|unloading)$/.test(modelState(spec).kind)) return;
  const back=!isBig(name)&&!mem.available;
  if(!isBig(name)){ mem.ollama='running'; mem.available=true; mem.problem=''; mem.slowSince=0; }
  mem.known=true;
  mem.rows.set(key,{name,size:0,cpu_percent:0,context:0,expires_in:null,...mem.rows.get(key),state:'loaded',error:''});
  memPaint(); paintModelState(); memPoll();
  if(back) loadModelCatalog();
}
function memBroke(){ lastWord.at=0; return memPoll(); }
function memFound(){
  const gone=mem.failed>1; mem.failed=0;
  if(state.bootReady&&appGone()) setConnectionState('online');
  if(_saidGone) comeBack();
  if(gone){ loadModelCatalog(); mbPoll(); }
}
// Every second while something is moving, a few seconds while a list of models is open, and now and
// then for the header, so that it notices Ollama stopping or a model timing out by itself.
function memEvery(){
  if(mem.failed) return document.hidden?20000:Math.min(5000,mem.failed*1000);
  if(mem.stale||memPending()||mem.ollama==='starting'||(wait.phase&&!/^(?:thinking|writing)$/.test(wait.phase))) return 1000;
  if(document.hidden) return 120000;  // coming back asks at once, see lookAtModels
  // When a model's time is up it goes by itself, and it was "in memory and ready" for 20 s more.
  const goes=[...mem.rows.values()].filter(r=>r.state==='loaded'&&r.expires_in>0).map(r=>r.expires_in*1000+1500);
  // Whoever reads "Ollama is off" is about to start it, and it stood there for 20 s more.
  const back=ollamaOff()&&/^(off|none)$/.test(modelState(modelNamed()).kind);
  return Math.min(mem.ollama==='slow'||back?3000:memWatched()||!mem.known?4000:20000,...goes);
}
// Back from another window, from the tray or from sleep: models may have come and gone meanwhile.
let _modelsSeen=-1e9, _lookedAt=-1e9;
function lookAtModels(){
  if(document.hidden||!state.bootReady||performance.now()-_lookedAt<300) return; // both events come together
  _lookedAt=performance.now(); memPoll(); mbPoll(); // a download can have been started in another window
  if(performance.now()-_modelsSeen>3000){ _modelsSeen=performance.now(); loadModelCatalog(); }
}
document.addEventListener('visibilitychange',lookAtModels);
window.addEventListener('focus',lookAtModels);
async function memAct(path,body){
  clearTimeout(mem.timer); const seq=++mem.seq;
  // Shown the moment it is pressed. What the engine makes of it follows, and a busy one takes its time.
  const into=path==='/api/models/load', before=new Map(mem.rows), keys=body.all?[...before.keys()]:[memKey(body.model)];
  for(const key of keys){
    const row=before.get(key);
    if(into) mem.rows.set(key,{name:body.model,state:'loading',size:0});
    else if(row&&row.state==='loading') mem.rows.delete(key);
    else if(row&&row.state!=='error') mem.rows.set(key,{...row,state:'unloading',error:''});
  }
  memPaint(); paintModelState();
  try{ const r=await api(path,body); if(seq===mem.seq) memApply(r); }
  catch(e){
    // Nothing came of it, so nothing is on its way: "Unloading" stayed for ever.
    for(const key of keys) if(before.has(key)) mem.rows.set(key,before.get(key)); else mem.rows.delete(key);
    memPaint(); paintModelState(); mbToast(e.message||'That didn’t work. Try again.',true);
  }
  memPoll();
}
// Into memory now, so that the first reply doesn't wait for it. Nothing happens for a cloud model or
// one that is already there.
function loadModel(spec){
  if(/^(idle|error|off|starting|silent)$/.test(modelState(spec).kind)) memAct('/api/models/load',{model:spec.replace(/^ollama:/,'')});
}
// One listener for every Load and Unload button, in the menu and in the Models dialog.
document.addEventListener('click',e=>{
  const b=e.target.closest&&e.target.closest('[data-mem],[data-mem-all]'); if(!b) return;
  // The rest of a double click: by now the button says Cancel, which nobody meant to press.
  if(e.detail>1) return;
  if(b.hasAttribute('data-mem-all')){ memAct('/api/models/unload',{all:true}); return; }
  if(b.getAttribute('aria-disabled')==='true') return;
  const row=memRow(b.dataset.mem), inside=!!row&&(row.state==='loaded'||row.state==='loading');
  const fix=row&&row.state==='error'&&loadFix(row); if(fix){ fix[1](); return; }
  memAct(inside?'/api/models/unload':'/api/models/load',{model:b.dataset.mem.replace(/^ollama:/,'')});
},true);
function modelMenuFilter(catalog,query){
  const terms=(query||'').trim().toLowerCase().split(/\s+/).filter(Boolean);
  if(!terms.length) return catalog.groups;
  return catalog.groups.map(g=>({...g,models:g.models.filter(m=>{
    const hay=[m.spec,m.name,m.owner,g.label,m.params,m.quant,m.source==='huggingface'?'hugging face':''].join(' ').toLowerCase();
    return terms.every(t=>hay.includes(t));
  })})).filter(g=>g.models.length);
}
// The line under a name says what the model asks of this computer, in words. The codes (35B, Q4_K_M)
// stood beside the name and pushed it out of sight ("unsloth/Qwen4-35B-A3…"); they are in the tooltip.
// So is who packed it ("bartowski"), which the name says itself where two would read the same.
const FIT={good:['Runs well','Fits this computer with room to spare.'],
  slow:['Runs slowly','It loads, but part of it runs from ordinary memory, so replies are slow.'],
  no:['Too big','It needs more memory than this computer has.']};
function modelFacts(m){
  if(mb.deleting.has(mbKey(m.spec))) return 'Deleting…';
  if(m.missing) return 'Not installed';
  if(m.unsupported&&mm.why===m.spec) return m.unsupported;
  return [m.remote?'':fmtSize(m.size),m.unsupported?'Can’t run':fitWords(m.fit,m.fit_note,isBig(m.spec)),m.sees&&(!m.remote||mm.sees)?'Sees pictures':''].filter(Boolean).join(' · ');
}
// What Magnitude runs says so: it copes with models that would be too big otherwise.
// `local_models.fit_words` has the same words for the terminal.
function fitName(fit,big){
  if(big&&fit==='unknown') return 'Uses Magnitude';
  return FIT[fit]?FIT[fit][0]+(big&&fit!=='no'?' with Magnitude':''):'';
}
// Where the setting is what makes it too big, a smaller one lets the same model run.
function fitWords(fit,note,big){ return fit==='no'?(/^With a context length/.test(note||'')?'Too big with your context length':'Too big for this computer'):fitName(fit,big); }
// Every model that can be chosen: one list for the menu, the settings and the command palette.
function mmModels(){ return (mm.catalog||fallbackCatalog()).groups.flatMap(g=>g.models); }
// Those of them that can answer. The menu has the others too, with the reason.
function canAnswer(m){ return !m.unsupported&&!m.missing; }
function readyModels(){ return mmModels().filter(canAnswer); }
function showAllModels(){ mm.sees=false; renderModelMenu(); $('#mmSearch').focus(); }
$('#mmOnly button').onclick=showAllModels;
// A list that draws itself again leaves the rows where they are while the pointer is in it, and what is
// new comes last. A download that ended put its model second here and first in the Models window, and
// the click meant for the one that had stood there chose that, or unloaded it.
function inPlace(box,rows,nameOf){
  const was=box.matches(':hover')?[...box.querySelectorAll('[data-m],[data-row]')].map(r=>r.dataset.m||r.dataset.row):[];
  const at=r=>{ const i=was.indexOf(nameOf(r)); return i<0?was.length:i; };
  return rows.sort((a,b)=>at(a)-at(b));
}
function renderModelMenu(again){
  const list=$('#mmList'); if(!list) return;
  const catalog=mm.catalog||fallbackCatalog(), active=state.settings.model, query=$('#mmSearch').value.trim();
  let groups=modelMenuFilter(catalog,query);
  // Opened from a picture: only those that see it, and those nobody knows it of. The upload can know
  // more than the list: "LFM2.5 can't see pictures. Choose one that can" had LFM2.5 on top.
  if(mm.sees) groups=groups.map(g=>({...g,models:g.models.filter(m=>m.sees!==false&&!_attachments.some(a=>a.unseenBy===m.spec)&&canAnswer(m))})).filter(g=>g.models.length);
  let html='', n=0;
  groups.forEach(g=>{
    html+='<div class="mm-group" role="presentation">'+esc(g.label)+'</div>';
    // The one in use leads its group: it is what most visits here are about.
    const rows=[...g.models].sort((a,b)=>(b.spec===active)-(a.spec===active));
    (again===true?inPlace(list,rows,m=>m.spec):rows).forEach(m=>{
      const on=m.spec===active, local=g.id==='local'&&!m.remote, facts=modelFacts(m);
      // Ollama counts all that is in the file, a table of n-grams too: "56B" under Qwen4 35B.
      const size=m.params&&!/\d[BM]\b/.test(modelTitle(m.spec))?m.params+' parameters':'';
      const tip=[m.spec.replace(/^ollama:/,''),size,m.quant,m.unsupported||m.fit_note].filter(Boolean).join('\n');
      html+='<div class="mm-row" role="presentation"><button class="mm-item'+(on?' active':'')+(m.unsupported?' cant':'')+'" type="button" role="option" tabindex="-1" id="mmOpt'+n+'" aria-selected="'+(on?'true':'false')+'" data-i="'+n+'" data-m="'+esc(m.spec)+'" title="'+esc(tip)+'">'+
        '<span class="mm-tick" aria-hidden="true">'+(on?'<svg class="ico sm"><use href="#i-check"/></svg>':'')+'</span>'+
        '<span class="mm-text"><span class="mm-name">'+esc(modelTitle(m.spec))+'</span>'+
        (local&&!m.missing?'<span class="mm-sub mem-detail hidden" data-mem-detail="'+esc(m.spec)+'"></span>':'')+
        (facts?'<span class="mm-sub mm-facts'+(m.missing?' is-bad':'')+'">'+esc(facts)+'</span>':'')+'</span></button>'+
        (m.missing?'<button class="mm-mem" type="button" data-mm-get="'+esc(m.spec)+'">Download</button>'
          :local&&!mb.deleting.has(mbKey(m.spec))?'<button class="mm-mem hidden" type="button" data-mem="'+esc(m.spec)+'"></button>':'')+'</div>';
      n++;
    });
  });
  $('#mmOnly').classList.toggle('hidden',!mm.sees||!n);
  if(!n) html=mm.sees&&query
    ?'<div class="mm-empty">None of these can see pictures<button type="button" class="mm-mem" data-mm-all>Show all</button></div>'
    :mm.sees
    ?'<div class="mm-empty">None of your models can see pictures<button type="button" class="mm-mem" data-mm-first>Get one that can</button></div>'
    :query
    ?'<div class="mm-empty">Not on this computer<button type="button" class="mm-mem" data-mm-find>Search for “'+esc(query)+'” to download</button></div>'
    :'<div class="mm-empty">No models yet<button type="button" class="mm-mem" data-mm-first>See what runs well here</button></div>';
  // Drawn again only when something changed: a click whose row is replaced halfway never arrives.
  if(html!==mm.html){
    const had=list.contains(document.activeElement);
    list.innerHTML=mm.html=html;
    if(had) $('#mmSearch').focus({preventScroll:true}); // or it fell out of the menu, and Esc did nothing
    mm.rows=[...list.querySelectorAll('.mm-item')];
    mm.rows.forEach(it=>{ it.onclick=()=>switchModel(it.dataset.m); it.parentElement.onmousemove=()=>modelMenuMark(+it.dataset.i,false); });
  }
  memPaint();
  const current=mm.rows.findIndex(it=>it.dataset.m===active);
  modelMenuMark(query||current<0?0:current,true);
  const cloud=catalog.groups.some(g=>g.id==='anthropic'||g.id==='openai'&&!atHome('openai:'));
  $('#mmProviders').textContent=cloud?'Cloud models':'Use ChatGPT or Claude';
  stSetRadio($('#mmEffort'),state.settings.effort||'');
}
function modelMenuMark(i,scroll){
  if(!mm.rows.length){ mm.at=-1; $('#mmSearch').removeAttribute('aria-activedescendant'); return; }
  mm.at=(i+mm.rows.length)%mm.rows.length;
  // Not `cursor`: that class is the streaming caret (.cursor > :last-child::after)
  // and drew a stray block on the highlighted row.
  mm.rows.forEach((it,k)=>{ it.classList.toggle('is-marked',k===mm.at); it.parentElement.classList.toggle('is-marked',k===mm.at); });
  $('#mmSearch').setAttribute('aria-activedescendant',mm.rows[mm.at].id);
  if(scroll) mm.rows[mm.at].scrollIntoView({block:'nearest'});
}
// Draws the list again while somebody may be in it: the row they had moved to stays marked.
function refreshModelMenu(){
  if(!modelMenuOpen()) return;
  const at=mm.rows[mm.at], kept=at&&at.getAttribute('aria-selected')!=='true'?at.dataset.m:'', top=$('#mmList').scrollTop;
  renderModelMenu(true);
  const row=kept?mm.rows.findIndex(it=>it.dataset.m===kept):-1;
  if(row>=0) modelMenuMark(row,false);
  $('#mmList').scrollTop=top; // also for whoever scrolled by touch or with the bar, which moves no mark
}
// Asks the gateway for another model and answers with what went wrong, if anything did. The
// header shows the choice at once. One made while another is on its way is sent after it, never
// beside it, so that the last choice is the one that stands.
async function chooseModel(spec){
  const under=mm.switching, before={model:mm.wish,...mm.whose};
  // It is for the chat that was clicked last, else for the one on screen, whichever is there when it is sent.
  mm.whose=state.creatingChat?{}:_openingId?{chat:_openingId}:shownChat(); mm.chat=mm.whose.chat||'';
  // One for another chat that hasn't gone out yet stands as well. With both chats still opening it was lost.
  mm.others=mm.others.filter(o=>o.chat!==mm.chat);
  if(under&&!mm.sent&&before.chat&&before.chat!==mm.chat) mm.others.push(before);
  mm.wish=spec; mm.switching=true; mm.sent=false; setModelBadge();
  if(under) return null;
  let sent, model, error, later, done, here; mm.settled=new Promise(r=>{ done=r; });
  do{
    while(state.creatingChat||_openingId) await new Promise(r=>setTimeout(r,30));
    while(mm.others.length) try{ await api('/api/model',mm.others.shift()); }catch(e){ toast(e.message||'Couldn’t switch the model. Try again.',true); }
    mm.sent=true; sent=mm.wish; error=null; here=mm.whose.chat?mm.whose:shownChat(); mm.chat=here.chat;
    // What somebody chooses is also what their new chats begin with.
    try{ const r=await api('/api/model',{model:sent,...here}); model=state.settings.default_model=r.model; later=!!r.after_reply; setConnectionState('online'); }
    catch(e){ error=e; if(e.isNetworkError) setConnectionState('offline'); }
  }while(mm.wish!==sent||mm.chat!==here.chat);
  if(error) try{ const s=await api('/api/settings'); if(s.chat===here.chat) model=s.model; }catch(e){}
  mm.switching=false; mm.changes++;
  if(!error) mm.taken={chat:here.chat,model,at:mm.changes};
  adoptModel(model===undefined?state.settings.model:model,mm.changes,here.chat);
  // The gateway takes the chat of a choice for the one on screen, and new windows open with that.
  if(here.chat!==state.currentId&&!_openingId) api('/api/chats/shown',shownChat()).catch(()=>{});
  done(!error);
  return {error,later,left:here.chat!==state.currentId};
}
// Is the gateway still taking a choice for the chat on screen? Another chat can be opened meanwhile, and
// that one had the name of the choice in its header while its own model answered.
function choosing(){ return mm.switching&&(!mm.chat||mm.chat===state.currentId||mm.chat===_openingId); }
// The model the header names: the one just chosen, also while the gateway is still taking the choice.
function modelNamed(){ return choosing()?mm.wish:state.settings.model; }
// A message sent right after a choice is for the model just chosen, so the gateway learns of that first.
// False when it can't be had: the one before it may be another company's, and it wasn't asked.
async function choiceTaken(){ return !choosing()||mm.settled; }
// Reading a model from the disk is the longest wait there is, and it only began when a message was
// sent. It begins with the first words typed now, so much of it is over by then. Once per model and
// message: someone who cancels or unloads it while writing doesn't get it back at the next key.
let _warmed='';
function warmModel(){
  const spec=state.settings.model, text=input.value.trim();
  // Not while another one is being chosen: whoever typed right after the click loaded the model they had
  // just left, and the one they wanted had to wait until that was in memory.
  if(!text) _readFor='';
  if(mm.switching||!spec||!text||text.startsWith('/')||state.busy) return;
  const kind=modelState(spec).kind;
  if(kind==='loaded'){ if(_readFor!==state.currentId+' '+spec) readAhead(); return; }
  if(_warmed===spec||!/^(idle|starting)$/.test(kind)||!mem.known) return;
  _warmed=spec; loadModel(spec);
}
// Before its first word a model reads all that it is sent: its instructions, the tools and the chat so far.
// On a slow computer that took longer than the answer did, and it only began with Send. It keeps what it has
// read, so it begins as soon as the model is in memory, and with the first words of every message: another
// chat, or a tool switched on in Settings, and it has other things to read. Whether the model is free for
// that is for the gateway to know.
let _readFor='';
function readAhead(){
  const spec=state.settings.model;
  if(mm.switching||!spec||state.busy||modelState(spec).kind!=='loaded') return;
  _readFor=state.currentId+' '+spec;
  api('/api/models/ahead',shownChat()).catch(()=>{});
}
// Choosing a model means wanting to use it, so it goes into memory at once and the first message
// doesn't wait for it. (It took two clicks, Use and then Load, and the difference was a riddle.)
// Null when another choice came after this one, else {error} with what went wrong, if anything did.
// *again*: the message that is being answered is answered again by this one, so nothing is for later.
async function takeModel(m,again=false){
  const before=state.settings.model; let later=false;
  if(m!==before||mm.switching){ const r=await chooseModel(m); if(!r||r.error||r.left) return r; later=r.later&&!again; }
  // Two models at once would fight over the memory in the middle of a reply. A message that still waits
  // for its model gets this one, and the gateway loads it.
  if(state.busy){ if(later) toast(modelTitle(state.settings.model)+' will answer your next message'); return {}; }
  // The one before isn't loaded to the end for nobody. A message in another chat may wait for it, though.
  if(m!==before&&modelState(before).kind==='loading') await memAct('/api/models/unload',{model:before.replace(/^ollama:/,''),unless_needed:true});
  loadModel(state.settings.model);
  return {};
}
async function switchModel(m){
  if(!state.bootReady||mb.deleting.has(mbKey(m))) return;
  // The gateway would refuse it. Why is said in its row, and the menu stays open for another one.
  if((catalogRow(m)||{}).unsupported&&modelMenuOpen()&&m!==state.settings.model){ mm.why=m; refreshModelMenu(); return; }
  const then=mm.then;
  closeModelMenu(); input.focus();
  const r=await takeModel(m,!!then);
  if(r&&r.error) toast(r.error.message||'Couldn’t switch the model. Try again.',true);
  else if(r&&!r.left&&then) then();
}
// As with a model, the last of several quick choices is the one that stands, and a list that was asked
// for before it doesn't put the old one back (the menu asks for one each time it opens).
async function setMenuEffort(level){
  const first=!mm.effort; let is=state.settings.effort||'', sent, error;
  const show=now=>{ mm.changes++; state.settings.effort=now; stSetRadio($('#mmEffort'),now); };
  mm.effort=level; show(level);
  if(!first) return;
  do{
    sent=mm.effort; error=null;
    try{ is=(await api('/api/effort',{effort:sent})).effort; }catch(e){ error=e; }
  }while(mm.effort!==sent);
  mm.effort=''; show(is); loadModelCatalog();  // the list on its way was from before this, also about the model
  if(error) toast(error.message||'Couldn’t change the effort. Try again.',true);
}
function toggleModelMenu(open,sees=false){
  if(!state.bootReady) return;
  const menu=$('#modelMenu'), opening=open===true||menu.classList.contains('hidden');
  if(!opening){ closeModelMenu(); return; }
  closeHeaderMenu();
  mm.from=document.activeElement===input?input:$('#modelSwitch'); // where Esc goes back to
  $('#mmSearch').value=''; mm.why=''; mm.sees=sees;
  menu.classList.remove('hidden');
  $('#modelSwitch').setAttribute('aria-expanded','true');
  renderModelMenu();
  $('#mmSearch').focus();
  loadModelCatalog(); memPoll();
}
// From inside a click: the same click, on its way up, would close the menu again.
// *then* runs once a model has been chosen in it ("Try another model" under a failed reply), and
// *sees* leaves out the models that can't see pictures.
function toggleModelMenuSoon(ms=0,then=null,sees=false){ setTimeout(()=>{ toggleModelMenu(true,sees); mm.then=then; },ms); }
// "/model qwen3": the one that is meant is chosen as if it had been clicked. With several, or none,
// the menu opens on what was typed. (It was looked up in a list of its own, with models that can't
// chat, and "llama" fitted every model of Ollama.)
async function findInModelMenu(words){
  if(words&&!mm.catalog) await loadModelCatalog();
  const key=mbKey(words.replace(/^ollama:/,'')), found=words?modelMenuFilter(mm.catalog||fallbackCatalog(),words).flatMap(g=>g.models):[];
  const m=found.find(m=>mbKey(m.spec.replace(/^ollama:/,''))===key)||(found.length===1?found[0]:null);
  if(m&&!m.missing){ switchModel(m.spec); return; }
  toggleModelMenu(true); $('#mmSearch').value=words; renderModelMenu();
}
function modelMenuOpen(){ return !$('#modelMenu').classList.contains('hidden'); }
function closeModelMenu(){
  mm.then=null;
  $('#modelMenu').classList.add('hidden');
  $('#modelSwitch').setAttribute('aria-expanded','false');
}
// Many people double-click everything. Where the first click had put something else under the pointer,
// the second one pressed that: Download became Cancel, and the download was gone before it began. The
// same for a switch or a menu that says the opposite now, and for what lay under a menu that closed.
// The words alone don't tell two buttons apart: the menu's "Delete" and the one in the question after
// it, or the crosses of two rows. A number in a button with a name of its own may change by itself.
const PRESSABLE='button,a,summary,label,input,[role="button"]';
function pressOf(el){
  const b=el.closest&&el.closest(PRESSABLE); if(!b) return '';
  const says=b.getAttribute('aria-label')||b.textContent.trim()||b.title, box=b.control||b;
  return [b.closest('[id]')?.id,b.closest('[data-row]')?.dataset.row,b.id?says.replace(/ ?\d+/g,''):says,box.checked,b.parentElement.open,
    ...['expanded','pressed','checked'].map(is=>b.getAttribute('aria-'+is))].join('\n');
}
let _firstPress='', _begun=null;
for(const type of ['mousedown','click']) document.addEventListener(type,e=>{
  const is=pressOf(e.target), other=e.detail>1&&is!==_firstPress;
  if(other){ e.preventDefault(); e.stopPropagation(); } // nor does it take the focus
  if(type==='click') return;
  if(e.detail<2) _firstPress=is;
  _begun=e.button||other||!is?null:{is,b:e.target.closest(PRESSABLE)};
},true);
// A list can be drawn again between the press and the release. The browser drops such a click, and
// people press again: the same button in the same row has it after all.
document.addEventListener('mouseup',e=>{
  const was=_begun; _begun=null;
  if(!was||was.b.isConnected||e.button||pressOf(e.target)!==was.is) return;
  e.target.closest(PRESSABLE).dispatchEvent(new MouseEvent('click',{bubbles:true,cancelable:true,view:window,detail:1,clientX:e.clientX,clientY:e.clientY}));
},true);
// And Enter held a moment too long is one press.
document.addEventListener('keydown',e=>{ if(e.repeat&&e.key==='Enter'&&e.target.closest('button,a')) e.preventDefault(); },true);
// The menu belongs to whoever is in it: Tab past its end, or a shortcut leading elsewhere, closes it.
document.addEventListener('focusin',e=>{
  if(modelMenuOpen()&&!e.target.closest('#modelMenu,#modelSwitch')) closeModelMenu();
});
$('#modelSwitch').onclick=e=>{ e.stopPropagation(); toggleModelMenu(); };
$('#modelSwitch').addEventListener('keydown',e=>{
  if(e.target!==e.currentTarget) return;
  if(e.key==='ArrowDown'){
    e.preventDefault(); if($('#modelMenu').classList.contains('hidden')) toggleModelMenu();
  }
});
document.addEventListener('click',closeModelMenu);
$('#modelMenu').onclick=e=>e.stopPropagation();
$('#mmSearch').addEventListener('input',renderModelMenu);
$('#mmSearch').addEventListener('keydown',e=>{
  if(e.isComposing) return;
  if(e.key==='ArrowDown'||e.key==='ArrowUp'){ e.preventDefault(); modelMenuMark(mm.at+(e.key==='ArrowDown'?1:-1),true); }
  // Home and End belong to the words, when there are any.
  else if(LIST_KEYS[e.key]&&(/^Page/.test(e.key)||!e.currentTarget.value)){ e.preventDefault(); modelMenuMark(Math.max(0,Math.min(mm.rows.length-1,mm.at+LIST_KEYS[e.key])),true); }
  else if(e.key==='Enter'){
    e.preventDefault();
    const it=mm.rows[mm.at]||$('#mmList .mm-empty button'); if(it) it.click();
  }
});
$('#modelMenu').addEventListener('keydown',e=>{
  if(e.key==='Escape'){ e.preventDefault(); e.stopPropagation(); closeModelMenu(); refocus(mm.from); return; }
  // A click on Unload leaves the keyboard on it: a word went nowhere, and the space after it pressed
  // the button again. It looks for a model, and the arrows go through the list.
  if(inUse(e.target,FIELDS)) return;
  const by={ArrowDown:1,ArrowUp:-1}[e.key];
  if(by||typesText(e)) $('#mmSearch').focus({keyboard:true});
  if(by){ e.preventDefault(); modelMenuMark(mm.at+by,true); }
});
$('#mmEffort').addEventListener('click',e=>{
  const b=e.target.closest('[data-effort]'); if(b&&b.getAttribute('aria-checked')!=='true') setMenuEffort(b.dataset.effort);
});
$('#mmEffort').addEventListener('keydown',e=>{
  if(e.key!=='ArrowRight'&&e.key!=='ArrowLeft') return;
  const all=[...e.currentTarget.querySelectorAll('[data-effort]')], at=Math.max(0,all.indexOf(document.activeElement));
  const next=all[(at+(e.key==='ArrowRight'?1:-1)+all.length)%all.length];
  e.preventDefault(); next.focus(); setMenuEffort(next.dataset.effort);
});
$('#mmList').addEventListener('click',e=>{
  const get=e.target.closest('[data-mm-get]'), first=e.target.closest('[data-mm-first]'), find=e.target.closest('[data-mm-find]');
  if(e.target.closest('[data-mm-all]')){ showAllModels(); return; }
  if(!get&&!first&&!find) return;
  const query=$('#mmSearch').value.trim();
  closeModelMenu();
  // The recommendations are for everything. Only some of them see pictures.
  if(first&&!mm.sees) openModels('recommended'); else if(first) findModel('vision'); else findModel(get?get.dataset.mmGet:query,!!get);
});
$('#mmBrowse').onclick=()=>{ closeModelMenu(); openModels('recommended'); };
$('#mmTuning').onclick=()=>{ closeModelMenu(); openSettings('tuning'); };
$('#mmProviders').onclick=()=>{ closeModelMenu(); openSettings('models',{focus:'#stProviders'}); };

// ---- COMPACT HEADER ACTIONS -------------------------------------------------
function closeHeaderMenu(restoreFocus=false){
  const menu=$('#headerMenu'), trigger=$('#headerMenuBtn'); if(!menu||!trigger) return;
  const wasOpen=!menu.classList.contains('hidden');
  menu.classList.add('hidden'); trigger.setAttribute('aria-expanded','false');
  if(wasOpen&&restoreFocus) requestAnimationFrame(()=>refocus(trigger));
}
function toggleHeaderMenu(){
  const menu=$('#headerMenu'), trigger=$('#headerMenuBtn');
  const opening=menu.classList.contains('hidden');
  closeModelMenu();
  if(opening) syncHeaderMenu();
  menu.classList.toggle('hidden',!opening);
  trigger.setAttribute('aria-expanded',opening?'true':'false');
  if(opening) requestAnimationFrame(()=>menu.querySelector('.ctx-item:not([disabled]):not([hidden])')?.focus());
}
$('#headerMenuBtn').addEventListener('click',e=>{ e.stopPropagation(); toggleHeaderMenu(); });
$('#headerMenu').addEventListener('click',e=>e.stopPropagation());
$('#headerMenu').addEventListener('keydown',e=>{
  const items=[...e.currentTarget.querySelectorAll('.ctx-item:not([disabled]):not([hidden])')]; if(!items.length) return;
  const at=Math.max(0,items.indexOf(document.activeElement));
  if(e.key==='ArrowDown'||e.key==='ArrowUp'){
    e.preventDefault(); items[(at+(e.key==='ArrowDown'?1:-1)+items.length)%items.length].focus();
  } else if(e.key==='Home'){ e.preventDefault(); items[0].focus(); }
  else if(e.key==='End'){ e.preventDefault(); items[items.length-1].focus(); }
  else if(e.key==='Escape'){ e.preventDefault(); e.stopPropagation(); closeHeaderMenu(true); }
  else if(e.key==='Tab'){
    e.preventDefault(); closeHeaderMenu();
    (e.shiftKey?$('#headerMenuBtn'):log).focus();
  }
});
document.addEventListener('click',e=>{
  if(!e.target.closest('.header-actions')) closeHeaderMenu();
});

// ---- NOTICES ----------------------------------------------------------------
// A reminder that is due, an event about to start, a routine's result. They were a message of the
// system and nothing else: gone after five seconds, with nothing to press and nowhere to find them.
const notices={timer:0,seq:0,seen:null};
async function lookAtNotices(){
  clearTimeout(notices.timer); const seq=++notices.seq; let next=30;
  try{
    const r=await api('/api/notices'); if(seq!==notices.seq) return; paintNotices(r); next=r.next+1;
    if(state.settings&&!!state.settings.yolo!==r.free&&!_stSaving){ state.settings.yolo=r.free; paintFree(); }   // changed in another window
    // There is news in another chat, and the list doesn't say so yet.
    if(state.chats.some(c=>!c.mark&&c.id!==state.currentId&&r.chats.includes(c.id))) lookAtChats();
  }
  catch(e){ if(seq!==notices.seq) return; }  // no answer: the bell stays as it is
  notices.timer=setTimeout(lookAtNotices,1000*Math.max(1,Math.min(next,document.hidden?300:30)));
}
function noticeRow(n){
  const act=(name,label,until)=>'<button class="st-btn'+(name==='later'?' quiet':'')+'" type="button" data-act="'+name+'"'+(until?' data-until="'+until+'"':'')+'>'+label+'</button>';
  return '<li class="notice" data-id="'+esc(n.id)+'"><div class="notice-text"><strong>'+esc(n.title)+'</strong>'+(n.detail?'<small>'+esc(n.detail)+'</small>':'')+'</div>'+
    '<button class="icon-btn sm" type="button" data-act="dismiss" title="Hide" aria-label="Hide: '+esc(n.title)+'"><svg class="ico sm" aria-hidden="true"><use href="#i-close"/></svg></button>'+
    (n.kind==='reminder'?'<div class="notice-acts">'+act('done','Done')+act('later','In 1 hour','in 1 hour')+act('later','Tomorrow','tomorrow at 9:00')+'</div>':'')+
    (n.failed?'<div class="notice-acts">'+act('again','Try again')+'</div>':n.chat?'<div class="notice-acts">'+act('open','Open')+'</div>':'')+'</li>';
}
function paintNotices(r){
  const list=$('#noticeList'), html=r.items.map(noticeRow).join('');
  const inside=$('#noticePanel').contains(document.activeElement);
  // At the start as well, for what fell due while Cagentic was closed.
  const fresh=r.items.filter(n=>n.unread&&!(notices.seen?notices.seen.has(n.id):n.announced));
  notices.seen=new Set(r.items.map(n=>n.id)); notices.items=r.items;
  if(!r.items.length) closeNotices();
  $('#noticeWrap').hidden=!r.items.length;
  $('#noticeCount').textContent=r.unread>9?'9+':r.unread||'';
  $('#noticeBtn').setAttribute('aria-label',r.unread?'Notifications, '+r.unread+' new':'Notifications');
  if(notices.html!==html){
    // Not on every look: the button under the pointer would be a new one each time.
    notices.html=list.innerHTML=html;
    if(inside) (r.items.length?$('#noticePanel'):input).focus();
  }
  if(!$('#noticePanel').classList.contains('hidden')&&r.unread) noticeAct({action:'read_all'});
  if(!fresh.length) return;
  // The system has shown it already, unless that is switched off or this window was in front.
  const quiet=fresh.filter(n=>!n.announced), say=list=>list.length>1?list.length+' new notifications':list[0].title;
  if(quiet.length) toast(say(quiet),false,{label:'Show',run:openNotices});
  else $('#noticeStatus').textContent=say(fresh);
}
async function noticeAct(body){
  const seq=++notices.seq;
  try{ const r=await api('/api/notices',body); if(seq===notices.seq) paintNotices(r); if(r.said) toast(r.said); }
  catch(e){ toast(e.message||'That didn\u2019t work. Try again.',true); }
  if(seq===notices.seq) lookAtNotices();
}
function openNotices(){
  if($('#noticeWrap').hidden) return;
  closeModelMenu(); closeHeaderMenu();
  $('#noticePanel').classList.remove('hidden'); $('#noticeBtn').setAttribute('aria-expanded','true');
  $('#noticePanel').focus();
  noticeAct({action:'read_all'});
}
function closeNotices(restoreFocus=false){
  const panel=$('#noticePanel'); if(panel.classList.contains('hidden')) return;
  const inside=panel.contains(document.activeElement);
  panel.classList.add('hidden'); $('#noticeBtn').setAttribute('aria-expanded','false');
  if(inside&&restoreFocus) refocus($('#noticeBtn'));
}
$('#noticeBtn').addEventListener('click',()=>{ $('#noticePanel').classList.contains('hidden')?openNotices():closeNotices(true); });
$('#noticeList').addEventListener('click',e=>{
  // The second half of a double click lands on the notice that moved up.
  const b=e.target.closest('[data-act]'); if(!b||e.detail===2) return;
  const id=b.closest('.notice').dataset.id, open=b.dataset.act==='open';
  if(open){ const n=notices.items.find(n=>n.id===id); closeNotices(); loadChat(n.chat,n.job); }
  noticeAct({id,action:open?'dismiss':b.dataset.act,until:b.dataset.until||''});
});
document.addEventListener('click',e=>{ if(!e.target.closest('#noticeWrap,#appToast')) closeNotices(); });
document.addEventListener('visibilitychange',()=>{ if(!document.hidden&&state.bootReady) lookAtNotices(); });
window.addEventListener('focus',()=>{ if(state.bootReady) lookAtNotices(); });

// ---- IN THE BACKGROUND ------------------------------------------------------
/* What this chat has running beside the conversation: a helper, or a command such as a server. It was
   nowhere to be seen, so nobody knew why the computer was busy, or could end it. And what a helper had
   found was only there after the next message. */
const beside={timer:0,seq:0,chat:'',busy:false,jobs:'',told:new Set(),named:-1};
// It is also how the gateway knows that somebody looks at this chat, and the system needn't say that a
// reply is done or waits for them. In a frame it is Chrome's side panel, in view beside a web page.
async function lookBeside(answer){
  clearTimeout(beside.timer); const seq=++beside.seq, chat=state.currentId;
  if(chat!==beside.chat){
    // From here on the bell says how the work in the chat before this one ends.
    if(beside.busy) lookAtNotices();
    beside.chat=chat; beside.busy=false; paintBeside([]);
  }
  const looking=!document.hidden&&(document.hasFocus()||window.top!==window); let r;
  try{ r=await (answer||api('/api/background?chat='+encodeURIComponent(chat)+(looking?'&looking=1':''))); }
  catch(e){ if(answer) toast(e.message||'That didn\u2019t work. Try again.',true); r=null; }
  if(seq!==beside.seq||chat!==state.currentId) return;
  if(r){
    paintBeside(r.running); beside.busy=!!r.running.length||r.more||r.naming;
    // A slow model names a new chat after its reply, and no event of a reply says so any more.
    if(!state.busy&&r.named!==beside.named){ if(beside.named>=0) refreshChats(); beside.named=r.named; }
    // The bell has nothing to say any more about what is on the screen now.
    if(looking&&(notices.items||[]).some(n=>n.kind==='background'&&n.chat===chat)) lookAtNotices();
    // Not into the middle of a reply: its end looks again.
    const news=state.busy?[]:r.ended.filter(m=>!beside.told.has(m.tool_details[0].job));
    if(news.length){
      drawSaved(news); scrollDown(); refreshContextMeter(); refreshChats();
      $('#responseStatus').textContent=news.map(m=>m.tool_details[0].step+': '+m.tool_details[0].summary).join('. ');
    }
  }
  if(beside.busy) beside.timer=setTimeout(lookBeside,2000);
}
function paintBeside(jobs){
  const box=$('#besideBox'), list=$('#besideList'), now=jobs.map(j=>j.id).join();
  box.classList.toggle('hidden',!jobs.length);
  // Only what changes is written again: the Stop button under the pointer would be a new one each time.
  if(now!==beside.jobs){
    beside.jobs=now;
    list.innerHTML=jobs.map(j=>'<li class="queue-row" data-job="'+esc(j.id)+'"><span class="tool-spin" aria-hidden="true"></span><span class="queue-text'+(j.command?' code':'')+'" title="'+esc(j.title)+'">'+esc(j.title)+'<span class="queue-now"></span></span><span class="queue-files"></span>'+
      '<button class="icon-btn sm" type="button" title="Stop" aria-label="Stop: '+esc(j.title)+'"><svg class="ico" aria-hidden="true"><use href="#i-stop"/></svg></button></li>').join('');
  }
  jobs.forEach((j,i)=>{
    const row=list.children[i];
    row.querySelector('.queue-files').textContent=fmtSeconds(j.seconds*1000);
    row.querySelector('.queue-now').textContent=j.now||'';
  });
}
$('#besideList').addEventListener('click',e=>{
  const b=e.target.closest('button'); if(!b||b.disabled) return;
  b.disabled=true; lookBeside(api('/api/background',{stop:b.closest('li').dataset.job,chat:state.currentId}));
  input.focus({preventScroll:true});
});
// Somebody who comes back to the window has seen it now, and then the bell needn't say it.
window.addEventListener('focus',()=>{ if(state.bootReady) lookBeside(); });

// ---- DRAWER / MODAL ---------------------------------------------------------
// A phone: small, and touched. The same question as the last part of app.css asks.
const PHONE_MEDIA=window.matchMedia('(max-width: 640px) and (pointer: coarse)');
const SIDEBAR_MEDIA=window.matchMedia('(min-width: 901px)');
let _sidebarCollapsed=false;
let _sidebarReturnFocus=null;
try{ _sidebarCollapsed=localStorage.getItem('cagentic_sidebar_collapsed')==='1'; }catch(e){}
function _saveSidebarState(){ keepLook('cagentic_sidebar_collapsed',_sidebarCollapsed?'1':'0'); }
function syncSidebarUI(){
  const panel=$('#sessionsPanel'), backdrop=$('#backdrop'), app=$('#app');
  if(!panel||!backdrop||!app) return;
  const desktop=SIDEBAR_MEDIA.matches;
  document.body.classList.toggle('sidebar-collapsed',desktop&&_sidebarCollapsed);
  if(desktop){ panel.classList.remove('open'); backdrop.classList.add('hidden'); }
  const open=desktop?!_sidebarCollapsed:panel.classList.contains('open');
  $('#logsBtn').setAttribute('aria-expanded',open?'true':'false');
  const dialogOpen=!!_visibleDialog();
  const drawerOpen=!desktop&&open;
  panel.inert=dialogOpen||!open;
  app.inert=dialogOpen||drawerOpen;
  $('#ctxMenu').inert=dialogOpen&&_ctxMode!=='model'; // the Models window has one of its own
  if(!desktop) backdrop.classList.toggle('hidden',!open);
}
function openSessions(){
  loadComputers();
  if(SIDEBAR_MEDIA.matches){ _sidebarCollapsed=false; _saveSidebarState(); }
  else {
    _sidebarReturnFocus=document.activeElement;
    $('#sessionsPanel').classList.add('open');
  }
  syncSidebarUI();
  if(!SIDEBAR_MEDIA.matches) requestAnimationFrame(()=>{
    const panel=$('#sessionsPanel');
    if(panel.classList.contains('open')&&!panel.contains(document.activeElement)) $('#closeSessionsBtn').focus();
  });
}
function closeSessions(collapseDesktop=false,restoreFocus=true){
  const wasMobileOpen=!SIDEBAR_MEDIA.matches&&$('#sessionsPanel').classList.contains('open');
  const returnFocus=_sidebarReturnFocus;
  if(SIDEBAR_MEDIA.matches){
    if(collapseDesktop){ _sidebarCollapsed=true; _saveSidebarState(); }
  } else $('#sessionsPanel').classList.remove('open');
  syncSidebarUI();
  // Collapsing hides the button that had focus; hand it to the one that reopens.
  if(collapseDesktop&&restoreFocus&&SIDEBAR_MEDIA.matches&&$('#sessionsPanel').contains(document.activeElement)) $('#logsBtn').focus();
  if(wasMobileOpen){
    _sidebarReturnFocus=null;
    if(restoreFocus&&returnFocus&&returnFocus.isConnected) requestAnimationFrame(()=>returnFocus.focus());
  }
}
function toggleSessions(){
  if(SIDEBAR_MEDIA.matches){
    if(_sidebarCollapsed) openSessions(); else closeSessions(true);
  } else if($('#sessionsPanel').classList.contains('open')) closeSessions(); else openSessions();
}
if(SIDEBAR_MEDIA.addEventListener) SIDEBAR_MEDIA.addEventListener('change',syncSidebarUI);
else SIDEBAR_MEDIA.addListener(syncSidebarUI);
// ---- A PHONE ----------------------------------------------------------------
// The keyboard lies over the page there, and the page kept its height: the message box was under it, or
// the phone pushed everything up and the top row was gone. So the page gets as high as what is seen.
(function(){
  const seen=window.visualViewport, root=document.documentElement;
  if(!TOUCHED||!seen) return;
  // An iPhone doesn't always tell that its keyboard has gone, or still gives the old height (after another
  // app, say), and the message box stayed in mid-screen. There is no keyboard where nobody is writing.
  const writing=()=>(document.activeElement||document.body).matches('textarea,[contenteditable],input:not([type=checkbox],[type=radio],[type=range],[type=file])');
  const fit=()=>{
    const away=innerHeight-seen.height*seen.scale, typing=away>120&&seen.scale<1.05&&writing(), was=root.classList.contains('typing');
    if(!typing&&!was) return;
    root.classList.toggle('typing',typing);
    if(typing){
      root.style.setProperty('--page-h',seen.height+'px'); root.style.setProperty('--seen-h',seen.height+'px');
      if(scrollY||seen.offsetTop) scrollTo(0,0);
    } else { root.style.removeProperty('--page-h'); root.style.removeProperty('--seen-h'); }
    if(_stick) requestAnimationFrame(()=>scrollDown());
  };
  seen.addEventListener('resize',fit); seen.addEventListener('scroll',fit);
  // A moment later, since between two fields nothing has the focus.
  for(const kind of ['focusin','focusout']) document.addEventListener(kind,()=>setTimeout(fit));
  // Coming back, nothing says whether the keyboard came along. So it goes when the page does.
  document.addEventListener('visibilitychange',()=>{ if(document.visibilityState==='hidden'&&writing()) document.activeElement.blur(); });
})();
// The chats come out from the left with the finger, and go back the same way.
(function(){
  const panel=$('#sessionsPanel'), backdrop=$('#backdrop');
  let drag=null;
  const sideways=el=>{
    for(;el&&el!==document.body;el=el.parentElement){
      if(el.matches('input,textarea,select,.seg,.pn-area')) return true;
      if(el.scrollWidth>el.clientWidth+1&&/auto|scroll/.test(getComputedStyle(el).overflowX)) return true;
    }
    return false;
  };
  const paint=()=>{
    panel.style.transform='translateX('+(drag.shown-drag.width)+'px)'; backdrop.style.opacity=String(drag.shown/drag.width);
  };
  function move(e){
    if(e.touches.length>1){ end(); return; }
    const t=e.touches[0], dx=t.clientX-drag.x, dy=t.clientY-drag.y;
    if(!drag.on){
      if(Math.abs(dx)<6&&Math.abs(dy)<6) return;
      if(Math.abs(dx)<Math.abs(dy)*1.4||(dx>0)===drag.open||!getSelection().isCollapsed){ drop(); return; }
      // At once: a browser that has begun to scroll, or to go back a page, isn't stopped any more.
      if(e.cancelable) e.preventDefault();
      if(drag.phones) return;
      drag.on=true; drag.x=t.clientX; [panel,backdrop].forEach(el=>el.classList.add('dragged')); backdrop.classList.remove('hidden');
      if(!drag.open&&TOUCHED) input.blur();
      return;
    }
    if(e.cancelable) e.preventDefault();
    const shown=Math.min(drag.width,Math.max(0,(drag.open?drag.width:0)+dx));
    drag.speed=(shown-drag.shown)/Math.max(1,e.timeStamp-drag.at); drag.at=e.timeStamp; drag.shown=shown; paint();
  }
  function drop(){
    document.removeEventListener('touchmove',move); document.removeEventListener('touchend',end); document.removeEventListener('touchcancel',taken); drag=null;
  }
  // The phone took the finger for itself, to go to another app: all stays as it was.
  function taken(){ if(drag){ drag.speed=0; drag.shown=drag.open?drag.width:0; } end(); }
  function end(){
    const d=drag; drop();
    if(!d||!d.on) return;
    const open=Math.abs(d.speed)>.35?d.speed>0:d.shown>d.width/2;
    [panel,backdrop].forEach(el=>el.classList.remove('dragged')); panel.style.transform=''; backdrop.style.opacity='';
    if(open===d.open) syncSidebarUI(); else if(open) openSessions(); else closeSessions();
  }
  document.addEventListener('touchstart',e=>{
    if(drag) end();
    if(SIDEBAR_MEDIA.matches||e.touches.length>1||_visibleDialog()||menuOpen()||!state.bootReady) return;
    const open=panel.classList.contains('open'), t=e.touches[0];
    // The edge of the screen is the phone's own, for going back.
    if(sideways(e.target)||(!open&&t.clientX<16)) return;
    // So is the bottom, for going to another app. That swipe often begins a little higher, on the message box.
    // It moves nothing here, but isn't let go either, or a browser goes back a page with it.
    const phones=t.clientY>innerHeight-40||!!e.target.closest('.cmd-area');
    drag={phones,x:t.clientX,y:t.clientY,open,width:panel.offsetWidth,shown:open?panel.offsetWidth:0,speed:0,at:e.timeStamp,on:false};
    document.addEventListener('touchmove',move,{passive:false}); document.addEventListener('touchend',end); document.addEventListener('touchcancel',taken);
  },{passive:true});
})();
// Copy and edit of an older message of yours come with a tap on it.
log.addEventListener('click',e=>{
  if(!PHONE_MEDIA.matches||e.target.closest('button,a,textarea,img')||!getSelection().isCollapsed) return;
  const row=e.target.closest('.msg-row.user'), had=log.querySelector('.msg-row.tapped');
  if(had) had.classList.remove('tapped');
  if(row&&row!==had&&e.target.closest('.bubble')) row.classList.add('tapped');
});
// ---- VOICE OUT TOGGLE -------------------------------------------------------
function toggleVoiceOut(){
  state.voiceOut=!state.voiceOut;
  const vb=$('#voiceOutBtn');
  vb.setAttribute('aria-checked', state.voiceOut?'true':'false');
  const pref=$('#prefVoiceOut'); if(pref) pref.checked=state.voiceOut;
  if(!state.voiceOut) hush();
  keepLook('cagentic_voiceout',state.voiceOut?'1':'0');
}

// ---- SEND -------------------------------------------------------------------
function somethingToSend(){ return !!input.value.trim()||_attachments.length>0; }
function syncComposerState(){
  // Then Enter sends it, and the card above must not claim the key.
  log.classList.toggle('to-send',somethingToSend());
  const ready=_attachments.some(a=>a.path&&!a.error&&!a.pending), uploading=_attachments.some(a=>a.pending);
  const typed=input.value.trim(), something=!!typed||ready;
  // The next message can be written, given files and sent while a reply is still coming; it waits its
  // turn above the box. Only a command can't wait, because it acts on the chat as it is now.
  const next=state.busy&&something&&!commandIn(typed);
  input.disabled=!state.bootReady;
  $('#attachBtn').disabled=!state.bootReady; $('#researchBtn').disabled=!state.bootReady;
  $('#researchBtn').setAttribute('aria-pressed',String(researchIn(input.value)!==null));
  $('#micBtn').disabled=state.busy||!state.bootReady; $('#voiceBtn').disabled=!state.bootReady;
  sendBtn.classList.toggle('hidden',state.busy&&!next);
  $('#stopBtn').classList.toggle('hidden',!state.busy); $('#stopBtn').classList.toggle('aside',next);
  sendBtn.disabled=!state.bootReady||uploading||!something;
  sendBtn.title=uploading?'Your file is still being added':(state.busy?'Send when this reply is done':'Send')+' ('+sendKey()+')';
}
function setBusy(on){
  state.busy=on; log.setAttribute('aria-busy',on?'true':'false');
  if(!on) log.querySelectorAll('.msg-row.live').forEach(closeReply);
  // The in-thread indicator already says "Thinking…" with a timer; saying it a
  // second time under the composer was noise. The label stays for screen readers.
  const bl=$('#busyLabel');
  if(bl){ bl.textContent=on&&live.thinking?waitLabel()+'…':''; }
  syncHint(); syncComposerState(); renderQueue(); syncCloudNote();
}
// A turn that ends early (Stop, an error, a dropped connection) can leave a tool row that says
// "Running…" for ever, and a card with live buttons that nobody is waiting for any more.
function settleStaleTurnUI(){
  [...live.toolRows.values()].forEach(row=>{ if(row.classList.contains('pending')) finishToolRow(row,{}); });
}
// At the end of a reply the cursor is for the next message, unless something is selected (it was
// gone before Ctrl+C) or being used.
function takeBackCursor(){
  if(_visibleDialog()||menuOpen()) return;
  if(inUse(document.activeElement)||!getSelection().isCollapsed) return;
  input.focus({preventScroll:true});
}
function finishTurn(announce=true, refresh=true){
  settleStaleTurnUI(); _warmed=_readFor='';
  // What is said from here on is not part of this reply.
  setBusy(false); resetLive(); refreshContextMeter();
  lookBeside();
  const status=$('#responseStatus');
  if(status&&announce){ status.textContent='Response complete'; setTimeout(()=>{ if(status.textContent==='Response complete') status.textContent=''; },1800); }
  else if(status) status.textContent='';
  takeBackCursor();
  _abortCtrl=null;
  // `announce` is true only for a reply that completed normally.
  if(!announce) unqueue(true);
  else if(_queue.length){ setTimeout(sendWaiting,0); return; }
  // The next message may have been typed by now, and only a key had the model begin on it. Not after a
  // Stop: that may have been for the model that was being loaded.
  else warmModel();
  if(refresh) refreshChats();
}
let _abortCtrl=null;
const LAST_WORDS_MS=500;   // a reply that takes longer than this to end is not waited for
async function abortGeneration(){
  if(!state.busy||live.stopping) return;
  const mine=live, which={chat:state.currentId,reply:mine.id}; mine.stopping=true;
  // Let go of the stream before telling the gateway. The other way round, a reply that ended by
  // itself in between sent the waiting message, and this Stop then cut off its answer.
  hangUp(); clearThinking();
  try{ await fetch('/api/abort',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(which)}); }catch(e){}
  memPoll(); // the load that the message began ends with it, and the header went on counting its seconds
  const end=await Promise.race([hearTheEnd(which,mine),new Promise(go=>setTimeout(go,LAST_WORDS_MS))]);
  if(live!==mine) return;   // another chat was opened while the gateway answered
  // The half-written reply stays on screen, so it has to stop looking live:
  // without this its block cursor kept blinking until the page was reloaded.
  clearThinking(); settleLiveBody(); settleStaleTurnUI();
  const undone=(!end||end.undone)&&undoEmptyEdit();
  if(!undone&&!end) addEnding({how:'stopped',text:'This reply was stopped.'});
  finishTurn(false,!undone);
  if(undone){ undone.reopen(); if(undone.answer) toast('Stopped. The old reply is still here.'); }
  else if(end&&end.undone) await reconcileCurrent();
}
// What was on its way when Stop was pressed: the last words, how a step ended, and the arrows that
// lead to the reply before this one. The page has let go of the stream by then. It went without: a
// reply asked for again and then stopped seemed to have replaced the old one for good, a file that
// was written in that moment stood there as "Stopped". Tells how the reply ended.
async function hearTheEnd({chat,reply},mine){
  let end=null;
  try{
    await readSSE(await fetch('/api/chat/events?chat='+encodeURIComponent(chat)+'&reply='+encodeURIComponent(reply)+'&after='+mine.seen),ev=>{
      if(ev.kind==='end') end=ev.data;
      if(live===mine){ takeEvent(ev); return; }
      // It took its time, and the page has gone on: only what belongs to something drawn already.
      const row=ev.kind==='tool_result'&&mine.toolRows.get(ev.data.id);
      if(ev.kind==='versions') placeVersions(ev.data);
      if(!row||!row.isConnected) return;
      const box=row.closest('.msg-row'); finishToolRow(row,ev.data);
      box.querySelector('.made-files')?.remove(); closeReply(box);
    });
  }catch(e){}   // another message has been sent since, say
  return end;
}
function restoreComposerDraft(text,presentation={}){
  const display=presentation.displayText!==undefined?presentation.displayText:_splitUserPayload(text).text;
  // What was typed since stays, below it: one of the two used to be dropped without a word.
  input.value=[display||'',input.value].filter(t=>t.trim()).join('\n\n');
  const returning=(presentation.attachments||[]).filter(a=>a.path).map(a=>({...a,pending:false,error:null}));
  const existing=new Set(_attachments.map(a=>a.path).filter(Boolean));
  _attachments=[...returning.filter(a=>!existing.has(a.path)),..._attachments];
  renderAttachments(); autoGrow(); syncComposerState(); saveDraft();
}
// Deep research is a message that begins with "/research". The button only writes that or takes it
// away, so a draft, a waiting message and an edited one stay what they were without a word about it.
function researchIn(text){
  const m=/^\s*\/research(?:\s+|$)/i.exec(text||'');
  // A command of that name in the folder's .cagentic/commands goes first.
  if(!m||(state.commands||[]).some(c=>c.name==='research'&&/\(this folder\)$/.test(c.hint||''))) return null;
  return text.slice(m[0].length);
}
$('#researchBtn').onclick=()=>{
  const question=researchIn(input.value), at=input.selectionStart, was=input.value.length;
  input.value=question===null?'/research '+input.value:question;
  const now=Math.max(0,at+input.value.length-was);
  input.focus(); input.setSelectionRange(now,now);
  slashClose(); autoGrow(); syncComposerState(); saveDraft();
};
function removeOptimisticTurn(row){
  if(row&&row.isConnected) row.remove();
  _userMsgIdx=getThread().querySelectorAll('.msg-row.user').length;
  if(!_userMsgIdx) _draftKey='new';
}
// The command a message is, or ''. "/etc/hosts explained" and "/home is full" are messages; they
// were answered with "Unknown command" and their text was gone. One unknown word on its own is
// more likely a slip, and the gateway says so.
function commandIn(text){
  const m=/^\/([a-z?]+)(?=\s|$)/i.exec(text); if(!m) return '';
  const name=m[1].toLowerCase(), known=(state.commands||[]).find(c=>c.name===name);
  // One from the folder's .cagentic/commands is a message: the gateway fills in what it stands for.
  if(known&&known.message) return '';
  return m[0]===text.trim()||name==='?'||known?name:'';
}
// Messages on their way that the gateway hasn't taken yet. A page that goes away then keeps them:
// "What you typed is kept" stood beside Reload before the message was back in the box. They may
// arrive all the same, so the next page looks first.
const UNSENT_KEY='cagentic_unsent', _underway=new Map();
window.addEventListener('pagehide',()=>{
  if(_underway.size) try{ sessionStorage.setItem(UNSENT_KEY,JSON.stringify([..._underway.values()])); }catch(e){}
});
function takeBackUnsent(cur){
  let kept=[]; try{ kept=JSON.parse(sessionStorage.getItem(UNSENT_KEY))||[]; sessionStorage.removeItem(UNSENT_KEY); }catch(e){}
  const last=(cur.messages||[]).filter(m=>m.role==='user').pop();
  kept.forEach(([shown,text,presentation])=>{
    if(shown.chat!==cur.id||!last||String(last.content||'').trim()!==text.trim()) giveBack(shown,text,presentation);
  });
}
async function send(text,presentation={}){
  if(state.busy||!state.bootReady) return;
  // Slash commands → /api/cmd instead of /api/chat
  const cmd=commandIn(text);
  if(cmd==='clear'&&!presentation.sure&&getThread().querySelector('.msg-row')){
    showConfirm('Every message in this chat will be removed.',()=>send(text,{...presentation,sure:true}),{title:'Clear this chat?',ok:'Clear'});
    return;
  }
  if(cmd){
    const parts=text.split(/\s+/);
    // It printed the model's tag into the chat; the menu shows it and can change it.
    if(/^models?$/.test(cmd)){ findInModelMenu(parts.slice(1).join(' ')); return; }
    const arg1=parts[1]||'';
    const arg2=parts.slice(2).join(' ')||'';
    setBusy(true); _abortCtrl=new AbortController();
    let done=false;
    try{
      const r=await fetch('/api/cmd',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({cmd,arg1,arg2,...shownChat()}),signal:_abortCtrl.signal});
      const d=await r.json();
      if(!r.ok||d.error) throw new Error(d.error||('Cagentic answered with an error ('+r.status+').'));
      if(d.current){ if(d.current.error) throw new Error(d.current.error); setCurrent(d.current); }
      if(d.model) adoptModel(d.model);
      if(d.ok && d.action && d.action.type==='retry'){
        clearThinking(); setBusy(false);
        const rows=[...getThread().querySelectorAll('.msg-row.user')];
        const idx=rows.length-1, row=rows[idx];
        if(!row){ addNote('There is nothing to try again in this chat.',true); return; }
        row._id=d.action.id||row._id;
        streamEdit(idx,String(d.action.message||''));
        return;
      }
      // What a command changes (effort, the model, a name) also shows elsewhere on the page.
      if(d.ok) mbRefreshSettings(); else restoreComposerDraft(text,presentation);
      // Columns are lined up with spaces, for the terminal's fixed-width letters.
      addNote(String(d.text||'Done').replace(/(\S) {2,}/g,'$1\t'),!d.ok); done=true;
    }catch(e){
      if(e&&e.name==='AbortError') return;   // stopped: the page has already moved on
      restoreComposerDraft(text,presentation); noteFailure('Couldn’t run the command.',e);
    }
    clearThinking(); finishTurn(done);
    return;
  }
  const shown=shownChat(), said=$('#appToast');
  if(said&&said._about&&said._about!=='download') said.onclick(); // that a model couldn't be loaded: the chat says it from here on
  if(log.querySelector('.j-empty')) clearLog();
  const optimistic=addUser(text,presentation);
  // The first message gives a chat its id. What is typed from here on is filed under it: under
  // "new" it came back in the next new chat.
  if(_draftKey==='new') _draftKey=state.currentId;
  const ctrl=beginReply(optimistic,null,presentation.reply), mine=live;
  let res=null, no={};
  _underway.set(mine.id,[shown,text,presentation]);
  const chosen=await choiceTaken();   // the model that was just chosen answers, so the gateway knows of it first
  if(chosen) try{
    res=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text,reply:mine.id,...shown,...(presentation.spoken?{spoken:true}:{})}),signal:ctrl.signal});
    if(!res.ok||!res.body) no=await res.json().catch(()=>({}));
  }catch(e){}
  mine.sending=false; _underway.delete(mine.id);
  const taken=!!(res&&res.ok&&res.body), why=chosen?no.error||'Cagentic isn\u2019t responding.':'';
  if(live!==mine){   // stopped, or the chat was left, while the message was on its way
    if(taken) goOnAlone(ctrl); else await notSent(shown,text,presentation,why);
    return;
  }
  if(!taken){
    setConnectionState(res||!chosen?'online':'offline'); clearThinking(); removeOptimisticTurn(optimistic);
    // Another window has asked something in this chat. Its reply is shown, and this message waits
    // for it like one that is sent while a reply is being written.
    if(no.code==='busy'&&await reconcileCurrent()&&state.busy){ _queue.unshift({id:mine.id,message:text,presentation}); saveDraft(); renderQueue(); syncHint(); return; }
    if(no.code==='sent'&&await reconcileCurrent()) return;   // by another window, where it waited too
    if(no.code==='gone'&&await startOver(text,presentation)) return;
    restoreComposerDraft(text,presentation);
    if(chosen&&(!res||res.status!==403)) addNote('Couldn’t send your message. '+why+' What you wrote is back in the box.',true);
    if(state.busy) finishTurn(false);
    return;
  }
  setConnectionState('online'); live.began=Date.now();
  try{
    const outcome=await followReply(res,ctrl);
    if(live!==mine) return;
    clearThinking();
    if(outcome.refused){ removeOptimisticTurn(optimistic); restoreComposerDraft(text,presentation); }
    if(state.busy) finishTurn(outcome.ok,!outcome.refused);
    if(outcome.refused) await reconcileCurrent('Couldn’t send your message. '+outcome.errorText+fullStop(outcome.errorText)+' What you wrote is back in the box.');
  }catch(e){ await replyLost(ctrl,mine); }
}

// ---- ATTACHMENTS ------------------------------------------------------------
// Uploads land inside the workspace and are referenced with @path, which is the
// same mention pipeline the terminal uses — so PDF/DOCX text extraction and
// image-to-vision plumbing come for free instead of being reimplemented here.
const MAX_ATTACH_BYTES=16*1024*1024;
let _attachments=[];
// A photo straight from a phone was refused for its size, and no model sees more than four
// megapixels of it. No model knows HEIC or BMP either. Where this window can read a picture like
// that, it goes along as a JPEG that is large enough to see everything a model can.
const OTHER_PICTURE=/\.(heic|heif|avif|tiff?|bmp|jfif)$/i, BIG_PICTURE=4*1024*1024, SEEN_PIXELS=3.75e6;
const isPicture=file=>/\.(jpe?g|png|webp|gif)$/i.test(file.name)||OTHER_PICTURE.test(file.name);
async function fitPicture(file){
  if(!isPicture(file)) return file;
  const other=OTHER_PICTURE.test(file.name), img=new Image(), url=URL.createObjectURL(file);
  try{
    img.src=url; await img.decode().catch(e=>{
      // One of a kind that every window can read. It went along unseen, or was "larger than 8 MB".
      if(!img.naturalWidth&&!other) throw Object.assign(new Error('This picture can\u2019t be opened. The file is damaged, or it isn\u2019t a picture.'),{status:415});
      throw e;
    });
    if(file.size<=BIG_PICTURE&&!other) return file;
    const {naturalWidth:w,naturalHeight:h}=img, scale=Math.min(1,Math.sqrt(SEEN_PIXELS/(w*h)));
    const c=document.createElement('canvas'), g=c.getContext('2d');
    c.width=Math.ceil(w*scale); c.height=Math.ceil(h*scale);
    g.fillStyle='#fff'; g.fillRect(0,0,c.width,c.height); g.imageSmoothingQuality='high';
    g.drawImage(img,0,0,c.width,c.height);   // the way up that the photo says, which a JPEG from here can't
    const blob=await new Promise(done=>c.toBlob(done,'image/jpeg',.9));
    return blob?new File([blob],file.name.replace(/\.\w+$/,'.jpg'),{type:'image/jpeg'}):file;
  }catch(e){ if(e.status) throw e; return file; }   // the gateway says what is wrong with it, and what to do
  finally{ URL.revokeObjectURL(url); }
}
function fmtBytes(n){
  if(n<1024) return '';   // "340 B" helps nobody
  if(n<1024*1024) return (n/1024).toFixed(0)+' KB';
  return (n/(1024*1024)).toFixed(1)+' MB';
}
function _attachIcon(kind){
  if(kind==='image') return '<svg viewBox="0 0 24 24" width="13" height="13"><path fill="none" stroke="currentColor" stroke-width="1.7" d="M3 5h18v14H3zM3 16l5-5 4 4 3-3 6 6"/></svg>';
  if(kind==='document') return '<svg viewBox="0 0 24 24" width="13" height="13"><path fill="none" stroke="currentColor" stroke-width="1.7" stroke-linejoin="round" d="M14 3H6v18h12V7z M14 3v4h4"/></svg>';
  return '<svg viewBox="0 0 24 24" width="13" height="13"><path fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" d="M9 9h6M9 13h6M9 17h4M6 3h8l4 4v14H6z"/></svg>';
}
// A file that goes with a message, in the message box and in a message that is being edited.
function attachChip(a,remove){
  const chip=document.createElement('div'), thumb=a.thumb||_pictures.get(a.path);
  chip.className='attach-chip'+(a.pending?' pending':'')+(a.error?' failed':'');
  chip.innerHTML=(thumb?'<img class="ac-thumb" src="'+esc(thumb)+'" alt="">':_attachIcon(a.kind))+'<span class="ac-name">'+esc(a.name)+'</span>'+
    '<span class="ac-meta">'+(a.error?esc(a.error):a.pending?'adding…':a.size?fmtBytes(a.size):'')+'</span>'+
    '<button type="button" class="ac-x" title="Remove" aria-label="Remove '+esc(a.name)+'"><svg class="ico sm" aria-hidden="true"><use href="#i-close"/></svg></button>';
  chip.querySelector('.ac-x').onclick=remove;
  return chip;
}
function renderAttachments(){
  const bar=$('#attachBar');
  bar.classList.toggle('hidden', !_attachments.length);
  bar.innerHTML='';
  _attachments.forEach(a=>bar.append(attachChip(a,()=>{ a.removed=true; _attachments=_attachments.filter(x=>x!==a); renderAttachments(); input.focus({preventScroll:true}); })));
  syncAttachNote(); syncComposerState(); scheduleDraftSave();
}
// A picture for a model that can't see one. It was said once, in red at the top of the window, and
// was gone after three seconds. It stands under the picture now for as long as it is true.
function blindTo(a){
  const spec=state.settings.model, row=catalogRow(spec);
  return a.kind==='image'&&!a.error&&(row&&typeof row.sees==='boolean'?!row.sees:a.unseenBy===spec);
}
function syncAttachNote(){
  const note=$('#attachNote'), blind=!!(state.settings&&state.settings.model)&&_attachments.some(blindTo);
  if(blind) note.firstElementChild.textContent=modelTitle(state.settings.model)+' can\u2019t see pictures.';
  note.classList.toggle('hidden',!blind);
}
$('#attachNote button').onclick=()=>toggleModelMenuSoon(0,null,true);
// Each message goes to the model with everything before it. So the first one after a change to a cloud
// model sends a chat away that was only on this computer until then, and all that said so was "Cloud"
// at the top. It is said here before that happens, with the way back, and never of a chat it knows.
let _chatWith='';   // who the open chat was with when it was opened, for replies that don't say it
function syncCloudNote(){
  const last=[...getThread().querySelectorAll('.msg-row.assistant')].pop(), now=modelNamed(), away=m=>!!m&&isCloudModel(m)&&!atHome(m);
  const was=state.busy&&live.with||(last?last._model||_chatWith:''), goes=!!was&&away(now)&&!away(was)&&!(state.standIn&&state.standIn.isConnected);
  const note=$('#cloudNote'), back=note.querySelector('button'), row=catalogRow(was);
  if(goes){
    note.firstElementChild.textContent='With your next message, all of this chat goes to '+(providerName(now)||'Ollama\u2019s cloud')+'.';
    back.textContent='Stay with '+modelTitle(was); back.hidden=!row||!!row.missing; back.onclick=()=>switchModel(row.spec);
  }
  note.classList.toggle('hidden',!goes);
}
function _readAsBase64(file){
  return new Promise((resolve,reject)=>{
    const fr=new FileReader();
    fr.onerror=()=>reject(new Error('read failed'));
    fr.onload=()=>{ const s=String(fr.result||''); resolve(s.slice(s.indexOf(',')+1)); };
    fr.readAsDataURL(file);
  });
}
async function addFiles(files){
  // Every file at once: they appeared one by one, each after the one before it had been read.
  const tooLarge='This file is larger than '+MAX_ATTACH_BYTES/1048576+' MB.';
  const home=_draftKey, shown=shownChat(), added=Array.from(files||[]).map(file=>{
    const entry={file,name:file.name,size:file.size,kind:'text',pending:true,path:null,thumb:null};
    if(file.size>MAX_ATTACH_BYTES&&!isPicture(file)){ entry.pending=false; entry.error=tooLarge; }
    else if(/^image\//.test(file.type)){
      entry.kind='image';
      try{ entry.thumb=URL.createObjectURL(file); }catch(e){}
    }
    return entry;
  });
  _attachments.push(...added); renderAttachments();
  for(const entry of added){
    if(!entry.error&&!entry.removed) await _added(entry,home,async()=>{
      const file=await fitPicture(entry.file);
      if(file!==entry.file){ if(entry.thumb) URL.revokeObjectURL(entry.thumb); entry.thumb=URL.createObjectURL(file); }
      if(file.size>MAX_ATTACH_BYTES) throw Object.assign(new Error(tooLarge),{status:413});
      return api('/api/upload',{name:file.name,data:await _readAsBase64(file),...shown});
    });
  }
}
async function _added(entry,home,send){
  try{
    const r=await send();
    Object.assign(entry,{name:r.name||entry.name,path:r.path,kind:r.kind||entry.kind,size:r.size,chars:r.chars||0,pending:false});
    if(_draftKey!==home){ if(!entry.removed) addToDraft(home,{files:[entry]}); return; }
    if(r.unseen) entry.unseenBy=state.settings.model;
  }catch(e){
    // The gateway's own words say what is wrong with the file. "upload failed" hid all of them.
    entry.pending=false; entry.thumb=null; entry.error=e&&e.status?e.message:'Couldn’t add this file. Try again.';
  }
  renderAttachments();
}
// "Add page" in the Chrome extension's side panel, which shows this page in a frame: the web page
// beside it goes with the next message, like a file.
window.addEventListener('message',e=>{
  if(window.parent===window||e.source!==window.parent||!e.origin.startsWith('chrome-extension://')) return;
  const page=e.data&&e.data.addPage; if(!page) return;
  const entry={name:page.title||page.url,size:0,kind:'document',pending:!page.problem,error:page.problem||null,path:null,thumb:null};
  _attachments.push(entry); renderAttachments(); input.focus({preventScroll:true});
  if(entry.pending) _added(entry,_draftKey,()=>api('/api/context/page',{...page,...shownChat()}));
});
// Turn ready attachments into @path mentions appended to the outgoing message.
function consumeAttachments(text){
  const ready=_attachments.filter(a=>a.path&&!a.error);
  if(!ready.length&&!text) return {message:'',attachments:[]};
  const attachments=ready.map(a=>({name:a.name,path:a.path,size:a.size,kind:a.kind,chars:a.chars}));
  ready.forEach(a=>{ if(a.thumb) _pictures.set(a.path,a.thumb); });
  if(_attachments.length){ _attachments=[]; renderAttachments(); }
  return {message:withMentions(text,attachments),attachments};
}
function withMentions(text,attachments){
  // Quoted unless it is plain, so the mention regex takes the whole path.
  const mentions=attachments.map(a=>/^[~\w./\\-]+$/.test(a.path)?'@'+a.path:'@"'+a.path+'"').join(' ');
  return [text,mentions].filter(Boolean).join('\n\n');
}
// The keyboard goes back to where it was before the file window: on the paper clip, Enter opened that
// window once more instead of sending.
$('#attachBtn').onclick=()=>{ input.focus({preventScroll:true}); $('#fileInput').click(); };
$('#fileInput').addEventListener('change',e=>{
  // Selected, so that a question of one's own takes its place, and Enter sends it as it is.
  if(_fileQuestion&&e.target.files.length&&!input.value.trim()){ startWith('Summarize this file'); input.select(); }
  _fileQuestion=false; addFiles(e.target.files); e.target.value='';
});
input.addEventListener('paste',e=>{
  const items=[...(e.clipboardData&&e.clipboardData.items||[])];
  const files=items.filter(it=>it.kind==='file').map(it=>it.getAsFile()).filter(Boolean);
  // Excel and Word put a picture of what was copied beside its words. A table pasted from there came
  // as a picture that most local models can't see. A picture copied by itself brings no words.
  const words=e.clipboardData&&e.clipboardData.getData('text/html')&&e.clipboardData.getData('text/plain').trim();
  if(words&&files.every(f=>f.type.startsWith('image/')&&/^image\.\w+$/.test(f.name))) return;
  if(files.length){ e.preventDefault(); addFiles(files); }
});
// Drag/drop over the whole page, with a counter so nested dragleave events
// (every child element fires one) don't flicker the overlay off.
let _dragDepth=0;
const dropOverlay=$('#dropOverlay');
window.addEventListener('dragenter',e=>{
  if(!e.dataTransfer||![...e.dataTransfer.types].includes('Files')) return;
  e.preventDefault(); _dragDepth++; dropOverlay.classList.remove('hidden');
});
window.addEventListener('dragover',e=>{ if(e.dataTransfer&&[...e.dataTransfer.types].includes('Files')) e.preventDefault(); });
window.addEventListener('dragleave',e=>{ if(--_dragDepth<=0){ _dragDepth=0; dropOverlay.classList.add('hidden'); } });
window.addEventListener('drop',e=>{
  if(!e.dataTransfer||!e.dataTransfer.files.length) return;
  e.preventDefault(); _dragDepth=0; dropOverlay.classList.add('hidden');
  // A folder looks like a file until it is read, and then it only says "failed".
  const folders=[...e.dataTransfer.items].map(i=>i.webkitGetAsEntry&&i.webkitGetAsEntry()).filter(x=>x&&x.isDirectory).map(x=>x.name);
  if(folders.length) toast('Folders can\u2019t be added. Open \u201c'+folders[0]+'\u201d and add the files you need.',true);
  addFiles([...e.dataTransfer.files].filter(f=>!folders.includes(f.name)));
});
// A link or a piece of text from another program is part of the message too, wherever on the page it
// is let go. Beside the box, a link opened in a new tab and text was gone.
let _ownDrag=false;
window.addEventListener('dragstart',()=>{ _ownDrag=true; }); window.addEventListener('dragend',()=>{ _ownDrag=false; });
function _dropsText(e){
  const kinds=e.dataTransfer?[...e.dataTransfer.types]:[];
  return !_ownDrag&&!kinds.includes('Files')&&(kinds.includes('text/uri-list')||kinds.includes('text/plain'))&&!(e.target.closest&&e.target.closest('input,textarea'));
}
// Behind a dialog there is no message to add it to, and the browser would open the link over the app.
window.addEventListener('dragover',e=>{ if(_dropsText(e)){ e.preventDefault(); e.dataTransfer.dropEffect=_visibleDialog()?'none':'copy'; } });
window.addEventListener('drop',e=>{
  if(!_dropsText(e)) return; e.preventDefault(); if(_visibleDialog()) return;
  const link=e.dataTransfer.getData('text/uri-list').split(/\r?\n/).find(l=>l&&!l.startsWith('#')), text=(link||e.dataTransfer.getData('text/plain')).trim();
  input.focus(); const before=input.value.slice(0,input.selectionStart);
  // Typed in, so that Ctrl+Z takes it back.
  if(text) document.execCommand('insertText',false,(before&&!/\s$/.test(before)?' ':'')+text);
});

// ---- THEME ------------------------------------------------------------------
// Three states so "follow the OS" stays reachable after an explicit choice.
const THEMES=['auto','dark','light'];
const THEME_MEDIA=window.matchMedia('(prefers-color-scheme: dark)');
function syncThemeChrome(t){
  const dark=t==='dark'||(t==='auto'&&THEME_MEDIA.matches);
  const meta=document.querySelector('meta[name="theme-color"]');
  if(meta) meta.content=dark?'#000000':'#ffffff';
  // The favicon linked in the markup follows the OS, which is the right default before this
  // runs — but the page's theme is its own setting, so once it is known the tab follows that
  // instead. Point at the explicit file rather than redrawing the mark here: one generator owns
  // the artwork, and a second copy in JS would be free to drift from it.
  const icon=document.querySelector('link[rel="icon"]');
  if(icon) icon.href=dark?'/favicon-dark.svg':'/favicon-light.svg';
  desktopThemeChanged(dark);
}
// ---- DESKTOP SHELL ------------------------------------------------------------
// Inside the desktop app (cagentic/desktop.py) the page sits in a native window whose title bar
// is drawn by the OS. Reporting the resolved theme lets the shell darken that bar with the page,
// and open the next launch in the same theme. A no-op in a browser tab.
const IS_DESKTOP=new URLSearchParams(location.search).get('shell')==='desktop';
if(IS_DESKTOP) document.documentElement.classList.add('shell-desktop');
// On a Mac the window has no bar of its own: its three buttons sit in the top row (desktop_assets/mac_bar.js).
if(IS_DESKTOP&&new URLSearchParams(location.search).get('bar')==='mac') document.documentElement.classList.add('mac-bar');
let _desktopDark=null;
function desktopThemeChanged(dark){
  if(!IS_DESKTOP) return;
  _desktopDark=dark;
  const send=()=>{
    const api=window.pywebview&&window.pywebview.api;
    if(api&&api.theme_changed) api.theme_changed(_desktopDark?'dark':'light');
  };
  if(window.pywebview&&window.pywebview.api) send();
  else window.addEventListener('pywebviewready',send,{once:true});
}
function applyTheme(t){
  document.documentElement.setAttribute('data-theme',t);
  syncThemeChrome(t);
  const btn=$('#themeBtn');
  if(btn){
    const label=t==='auto'?'Theme: follow system':t==='dark'?'Theme: dark':'Theme: light';
    btn.title=label+' \u2014 click to change'; btn.setAttribute('aria-label',label);
    btn.classList.toggle('active', t!=='auto');
  }
  const stateLabel=$('#themeState');
  if(stateLabel) stateLabel.textContent=t==='auto'?'System':t.charAt(0).toUpperCase()+t.slice(1);
  const tiles=document.querySelector('.theme-tiles'); if(tiles&&typeof stSetRadio==='function') stSetRadio(tiles,t);
  keepLook('cagentic_theme',t);
}
// White on black is grey on paper. The choice itself stays as it is.
let _themeOnScreen='';
window.addEventListener('beforeprint',()=>{ _themeOnScreen=document.documentElement.dataset.theme; document.documentElement.dataset.theme='light'; });
window.addEventListener('afterprint',()=>{ if(_themeOnScreen) document.documentElement.dataset.theme=_themeOnScreen; _themeOnScreen=''; });
(function initTheme(){
  let saved='auto';
  try{ saved=localStorage.getItem('cagentic_theme')||'auto'; }catch(e){}
  applyTheme(THEMES.includes(saved)?saved:'auto');
})();
if(THEME_MEDIA.addEventListener){
  THEME_MEDIA.addEventListener('change',()=>{
    if((document.documentElement.dataset.theme||'auto')==='auto') syncThemeChrome('auto');
  });
}

// ---- COMPOSER + WIRING ------------------------------------------------------
// Up to two fifths of the window: at five lines the box began to scroll, so a longer message or a
// pasted one was written through a slot.
// One line stands beside the buttons. More than that has the width of the box, and the buttons a row
// of their own under it. Always measured beside them: in the wider box the same text could fit on one
// line again, and it would jump to and fro.
function autoGrow(){
  const box=$('#cmdBox'), look=getComputedStyle(input);
  keepView(()=>{
    box.classList.remove('tall'); input.style.height='auto';
    box.classList.toggle('tall',!!input.value&&input.scrollHeight>parseFloat(look.lineHeight)*1.6+parseFloat(look.paddingTop)+parseFloat(look.paddingBottom));
    input.style.height=Math.min(input.scrollHeight,Math.max(130,Math.round(window.innerHeight*.4)))+'px';
  });
  scrollDown();
}
// ---- QUEUED MESSAGES --------------------------------------------------------
// Enter while a reply is written puts the message here, above the box, and it goes out when the reply
// is done. There used to be room for one: a second replaced the first without a word, and the only
// way to change it was to cancel it. Stopping the reply, or a failed turn, sends nothing, since the
// conversation didn't go the way the message assumed: the first goes back into the box and the rest
// wait for the next reply. Each has an `id`, which will be the name of its reply: two windows can
// know of the same waiting message and both send it, and it is answered once.
let _queue=[], _queueAt=null;   // _queueAt: the place of the one being edited in the box
function renderQueue(){
  const box=$('#queueBox'); if(!box) return;
  box.classList.toggle('hidden',!_queue.length);
  if($('#firstModel')){ drawFirstModel(); syncModelNeed(); } // what it says to do next is done by now
  if(!_queue.length){ $('#queueList').innerHTML=''; return; }
  const first=!state.settings.model&&firstPull();
  $('#queueHead').textContent=state.busy?'Sent when this reply is done':first&&first.state==='running'?'Sent when '+modelTitle(first.model)+' is ready'
    :state.settings.model?'Sent after your next message':'Sent when you have a model';
  $('#queueList').innerHTML=_queue.map((q,i)=>{
    const files=(q.presentation.attachments||[]).map(a=>a.name), text=q.presentation.displayText||files.join(', ');
    return '<li class="queue-row"><span class="queue-text" title="'+esc(text)+'">'+esc(text)+'</span>'+
      (files.length&&q.presentation.displayText?'<span class="queue-files">'+files.length+(files.length===1?' file':' files')+'</span>':'')+
      '<button class="icon-btn sm" type="button" data-q-edit="'+i+'" title="Edit" aria-label="Edit this message"><svg class="ico" aria-hidden="true"><use href="#i-edit"/></svg></button>'+
      '<button class="icon-btn sm" type="button" data-q-drop="'+i+'" title="Don’t send" aria-label="Don’t send this message"><svg class="ico" aria-hidden="true"><use href="#i-close"/></svg></button></li>';
  }).join('');
}
function fromComposer(){
  const typed=input.value.trim();
  // Files wait for a message: a command has no use for them.
  const outgoing=commandIn(typed)?{message:typed,attachments:[]}:consumeAttachments(typed);
  if(!outgoing.message) return null;
  dropDictation();
  input.value=''; autoGrow(); syncComposerState(); saveDraft();
  return {message:outgoing.message,presentation:{displayText:typed,attachments:outgoing.attachments}};
}
function enqueue(q){
  _queue.splice(_queueAt==null?_queue.length:_queueAt,0,q); _queueAt=null; q.id=q.id||newReplyId();
  saveDraft(); renderQueue(); syncHint();
  const status=$('#responseStatus'); if(status) status.textContent='Message queued. '+$('#queueHead').textContent+'.';
}
function queueMessage(){
  if(commandIn(input.value.trim())) return false;
  const q=fromComposer(); if(!q) return false;
  enqueue(q);
  return true;
}
// The next message to send or, after a stop or a failure (`restore`), the first one back in the box.
function unqueue(restore){
  if(!_queue.length||(restore&&(input.value.trim()||_attachments.length))){ renderQueue(); return null; }
  const q=_queue.shift(); if(_queueAt) _queueAt--;
  if(restore){
    restoreComposerDraft(q.message,q.presentation);
    // To be changed or sent, so the keyboard goes there too: Enter folded the thoughts clicked last.
    if(!_visibleDialog()&&!menuOpen()&&!inUse(document.activeElement,FIELDS)) input.focus({preventScroll:true});
  } else saveDraft();
  renderQueue(); syncHint();
  return q;
}
$('#queueList').addEventListener('click',e=>{
  const edit=e.target.closest('[data-q-edit]'), drop=e.target.closest('[data-q-drop]'); if(!edit&&!drop) return;
  const i=+(edit||drop).dataset[edit?'qEdit':'qDrop'];
  if(drop){
    const [q]=_queue.splice(i,1), changed=()=>{ saveDraft(); renderQueue(); syncHint(); };
    changed(); input.focus();
    const chat=_draftKey;
    toast('Message removed',false,{label:'Undo',run:()=>{ if(_draftKey!==chat) return; _queue.splice(Math.min(i,_queue.length),0,q); changed(); }});
    return;
  }
  // Whatever is in the box takes the place of the one being edited, so neither is lost.
  const mine=fromComposer(), [q]=_queue.splice(i,1,...(mine?[{...mine,id:newReplyId()}]:[]));
  _queueAt=mine?null:i;
  restoreComposerDraft(q.message,q.presentation); renderQueue(); syncHint();
  input.focus(); input.setSelectionRange(input.value.length,input.value.length);
});
// The one line under the composer: which key sends, or what Enter does right now.
function syncHint(){
  const el=$('#hintText'); if(!el) return;
  const mod=prefs.sendKey==='mod', key=sendKey(), other=keyText(mod?'Enter':'Shift Enter');
  const card=openCard(), field=card&&card.querySelector('.ask-input'), at=document.activeElement;
  let text='';
  if(field) text=at===field?'Enter to answer'+(field.value.trim()?'':' \u00b7 Esc to skip'):(somethingToSend()?key+' to send next \u00b7 ':'')+'Esc to skip';
  else if(card) text=key+(somethingToSend()?' to send next':' to approve')+' \u00b7 Esc to '+(card.querySelector('.perm-plan')?'keep planning':'deny');
  else if(state.busy) text=input.value.trim().startsWith('/')?'Commands work when the reply is done \u00b7 Esc to stop':key+' to send next \u00b7 Esc to stop';
  else if(document.activeElement===input&&!input.value) text=key+' to send \u00b7 '+other+' for a new line';
  el.textContent=text; el.classList.toggle('show',!!text);
}
// A paste many times longer than the model can read went out without a word, and the answer was
// about what was left of it. Four characters to a token is close enough to tell.
async function tooLong(chars){
  let d; try{ d=await api(forChat('/api/context')); }catch(e){ return ''; }
  const parts=d.parts||{}, room=(d.limit||0)-(parts.instructions||0)-(parts.tools||0), size=Math.round(chars/4);
  if(room<=0||size<room*.9) return '';
  return 'It is about '+fmtTokens(size)+' tokens long and the model has room for '+fmtTokens(room)+', so it would miss part of it. Shorten it, or '+
    (d.adjustable?'raise the context length in Settings > Tuning.':'choose a model with a longer context.');
}
function submit(checked){
  if(!state.bootReady) return;
  if(state.creatingChat){ state.sendInNewChat=true; return; }
  if(_attachments.some(a=>a.pending)){ toast('Your file is still being added. Send again in a moment.'); return; }
  const chars=input.value.length+_attachments.reduce((n,a)=>n+(a.chars||0),0);
  if(checked!==true&&chars>8000){
    tooLong(chars).then(why=>{
      if(why) showConfirm(why,()=>submit(true),{title:'This is too long for the model',ok:'Send anyway',danger:false}); else submit(true);
    });
    return;
  }
  if(state.busy){
    if(!queueMessage()){
      // Nothing to queue (empty, or a command that can't wait): draw the eye to
      // the control that is live instead of failing silently.
      const stop=$('#stopBtn'); stop.classList.remove('nudge'); void stop.offsetWidth; stop.classList.add('nudge');
    }
    return;
  }
  if(!state.settings.model&&!commandIn(input.value.trim())){
    // It waits above the message box, where it says for what, and goes out by itself. Enter only moved
    // the focus to the Download button, as if the message had been lost.
    queueMessage(); if(mb.pulls.some(p=>p.state==='running')) return;
    const get=$('#firstModel button'); if(get) get.focus(); else toggleModelMenuSoon();
    return;
  }
  const q=fromComposer(); if(q) send(q.message,q.presentation);
}
input.addEventListener('input',()=>{ autoGrow(); syncComposerState(); scheduleDraftSave(); syncHint(); warmModel(); });
input.addEventListener('focus',()=>syncHint());
input.addEventListener('blur',()=>syncHint());
// Settings > General > Send messages with: Enter, or Ctrl/Cmd+Enter for people who write long.
// Enter that picks a word in an input method (Japanese, Chinese, an accent) never sends.
function sendsMessage(e){
  // A phone's keyboard has no Shift+Enter, so Return is a new line there, and the button sends.
  if(TOUCHED) return e.key==='Enter'&&!e.isComposing&&(e.ctrlKey||e.metaKey);
  return e.key==='Enter'&&!e.isComposing&&(prefs.sendKey==='mod'?(e.ctrlKey||e.metaKey):!e.shiftKey);
}
// Held down since it chose a model in the menu, it sent what stood here, half written.
input.addEventListener('keydown', e=>{ if(sendsMessage(e)){ e.preventDefault(); if(!approveByKey(e)&&!e.repeat) submit(); } });
// Up in an empty composer edits your last message, as in the other chat apps.
input.addEventListener('keydown',e=>{
  if(e.key!=='ArrowUp'||input.value||state.busy||e.shiftKey||e.ctrlKey||e.altKey||e.metaKey) return;
  const rows=getThread().querySelectorAll('.msg-row.user'), last=rows[rows.length-1];
  const edit=last&&last.querySelector('[data-act="edit"]');
  if(edit){ e.preventDefault(); edit.click(); }
});
function copyLastReply(){
  const rows=getThread().querySelectorAll('.msg-row.assistant:not(.live)'), last=rows[rows.length-1];
  const btn=last&&last.querySelector('.msg-actions.reply [data-act="copy"]');
  if(btn){ btn.click(); toast('Reply copied'); } else toast('There is no reply to copy yet.',true);
}
// Back to the box: Send hides while a reply is written, and what was typed next went nowhere.
// On a phone the keyboard goes instead: it hid the answer.
sendBtn.onclick=()=>{ submit(); if(TOUCHED) input.blur(); else if(!_visibleDialog()) input.focus({preventScroll:true}); };
// Stop takes the place of Send, so a double click on Send stopped the reply it had just asked for.
$('#stopBtn').onclick=e=>{ if(e.detail<2) abortGeneration(); };
$('#micBtn').onclick=toggleMic;
$('#logsBtn').onclick=toggleSessions;
$('#newMissionBtn').onclick=newChat;
// The header menu acts on the open chat: rename, file, copy, delete. It used to
// hold app-wide things (theme, models, settings) that already live in the
// sidebar and the palette, and nothing for the conversation it sat on.
function syncHeaderMenu(){
  const chat=state.chats.find(c=>c.id===state.currentId);
  const saved=!!chat, has=!!getThread().querySelector('.msg-row');
  const filed=!!(chat&&chat.project_id&&state.projects.some(p=>p.id===chat.project_id));
  $('#hmRename').disabled=!saved; $('#hmProject').disabled=!saved; $('#hmDelete').disabled=!saved;
  $('#hmCopy').disabled=!has;
  $('#hmProjectLabel').textContent=filed?'Move to another project':'Add to project';
  $('#hmUnfile').hidden=!filed;
  // Under the box the meter shows only once it matters on a phone.
  const meter=$('#tokenStats'); $('#hmContext').hidden=!PHONE_MEDIA.matches||meter.classList.contains('hidden');
  $('#hmContext span').textContent=$('#ctxText').textContent;
}
// The whole chat, also what was trimmed from the top of a long one: once as text, once formatted.
function wholeChat(){
  const note=getThread().querySelector('.thread-trimmed'), text=[], html=[];
  [...(note?note._rows:[]),...getThread().children].filter(el=>el.matches('.msg-row')).forEach(row=>{
    const mine=row.matches('.user'), said=mine?(row._displayMessage||row.querySelector('.bubble').textContent||'').trim():replyText(row); if(!said) return;
    text.push((mine?'You':'Cagentic')+':\n'+said);
    html.push('<p><b>'+(mine?'You':'Cagentic')+'</b></p>'+(mine?'<p>'+esc(said).replace(/\n/g,'<br>')+'</p>':replyHTML(row)));
  });
  return [text.join('\n\n'),html.join('')];
}
$('#hmRename').onclick=()=>{ closeHeaderMenu(); startNaming('chat',state.currentId,true); };
$('#hmProject').onclick=()=>{ closeHeaderMenu(); showProjectPicker(state.currentId); };
$('#hmUnfile').onclick=()=>{ closeHeaderMenu(true); removeFromProject(state.currentId); };
$('#hmCopy').onclick=()=>{
  closeHeaderMenu(true);
  copyText(...wholeChat()).then(()=>toast('Chat copied')).catch(()=>toast('Couldn’t copy the chat.',true));
};
$('#hmDelete').onclick=()=>{ closeHeaderMenu(); confirmDeleteChat(state.currentId); };
// The title is the chat's name; clicking it renames, as a file name would.
$('#conversationTitle').onclick=()=>startNaming('chat',state.currentId,true);
$('#jumpBtn').onclick=()=>{
  const card=openCard();
  scrollDown(true); input.focus({preventScroll:true});
  if(card){ showCard(card); offerCursor(card); }
};
$('#voiceOutBtn').onclick=()=>{ toggleVoiceOut(); closeHeaderMenu(true); };

$('#closeSessionsBtn').onclick=()=>closeSessions(true);
$('#sidebarNewChatBtn').onclick=newChat;
$('#sidebarSettingsBtn').onclick=()=>openSettings();
$('#sidebarConnectionsBtn').onclick=()=>openSettings('connections');
$('#newProjectModalClose').onclick=closeNewProjectModal;
$('#newProjectCancel').onclick=closeNewProjectModal;
$('#newProjectOk').onclick=async()=>{
  const ok=$('#newProjectOk'), name=$('#newProjectInput').value.trim(); if(!name||ok.disabled) return;
  ok.disabled=true;
  let r;
  // The window waits for the answer: closed at once, it took the name along when that was refused.
  try{ r=await api('/api/projects/create',{name}); }
  catch(e){ ok.disabled=false; newProjectSays(e.message||'Couldn’t create the project. Try again.'); $('#newProjectInput').select(); return; }
  const forChat=_newProjectForChat; _newProjectForChat=null;
  closeNewProjectModal();
  try{
    state.projects=r.projects; state._openProjectsRoot=true;
    // The new project by its id: the list is newest-first, so its last entry was
    // the oldest project, which is the one that used to be opened.
    const made=r.project||{};
    if(made.id) state._openProjects.add(made.id);
    if(forChat&&made.id){
      const moved=await api('/api/projects/add_chat',{project_id:made.id,chat_id:forChat});
      state.projects=moved.projects; state.chats=moved.chats;
      toast('Moved to '+(made.name||name));
    }
    renderSessions();
  }catch(e){ toast(e.message||'Couldn’t create the project. Try again.',true); }
};
$('#newProjectInput').addEventListener('keydown',e=>{ if(e.key==='Enter'&&!e.isComposing) $('#newProjectOk').click(); });
$('#backdrop').onclick=()=>{closeSessions();};
$('#closeSettings').onclick=closeSettings;
$('#settingsModal').addEventListener('click',e=>{if(e.target.id==='settingsModal')closeSettings();});
/* Whatever you type goes into the message box, wherever you clicked last. After a click on a reply,
   Copy, a closed menu or a deleted chat the letters went nowhere, and you noticed at the end of the
   sentence. Moving the cursor while the key goes down is enough: the letter lands there. */
function typesText(e){
  // A letter with AltGr counts as Ctrl+Alt on Windows; Option writes letters on a Mac.
  const writes=e.getModifierState&&e.getModifierState('AltGraph')||(!e.ctrlKey&&!e.metaKey&&(!e.altKey||IS_MAC));
  if(withMod(e)&&!e.altKey&&!e.shiftKey&&shortcutKey(e)==='v') return true;
  // Space presses the button it is on, and turns the page while there is nothing to go on with.
  return writes&&e.key.length===1&&(e.key!==' '||!!input.value&&!inUse(e.target));
}
function cursorForTyping(){
  const card=openCard(), field=card&&!somethingToSend()&&card.querySelector('.ask-input');
  if(!input.disabled) (field||input).focus({preventScroll:true});
}
// Page Up and Page Down turn the pages of the chat, also from the message box, where they did
// nothing. A message longer than its box keeps them for itself.
function scrollsChat(e){
  const own=inUse(e.target,FIELDS)&&e.target!==input, long=e.target===input&&input.scrollHeight>input.clientHeight+2;
  if(own||long||e.altKey||e.shiftKey) return false;
  const page=log.clientHeight*.9;
  if(!e.ctrlKey&&!e.metaKey&&(e.key==='PageUp'||e.key==='PageDown')){ if(e.key==='PageUp') goUp(log.scrollTop-page); else log.scrollBy({top:page}); return true; }
  // A small Mac has no Home and End, and goes there with Cmd and an arrow.
  const cmd=IS_MAC&&e.metaKey, top=e.key==='Home'||cmd&&e.key==='ArrowUp', end=e.key==='End'||cmd&&e.key==='ArrowDown';
  if((e.ctrlKey||e.metaKey)&&!input.value&&(top||end)){ if(end) scrollDown(true); else goUp(0); return true; }
  return false;
}
// When Esc last found something open. A window takes a moment to fade away, and many press Esc twice:
// the second one threw away the answer somebody had been waiting for.
let _escClosed=-1e4;
document.addEventListener('keydown',e=>{
  if(e.key==='Escape'&&(_visibleDialog()||menuOpen()||findIsOpen()||document.querySelector('#noticePanel:not(.hidden),#ctxPanel:not(.hidden)'))) _escClosed=performance.now();
},true);
document.addEventListener('keydown',e=>{
  if(e.isComposing) return;   // Esc drops the word an input method is offering, not the reply
  // Dialogs own the keyboard while open; global chat shortcuts must not
  // create a conversation or open another surface behind the modal.
  if(_visibleDialog()&&e.key!=='Escape') return;
  const mod=withMod(e), key=shortcutKey(e);
  if(mod&&key==='k'){ e.preventDefault(); openPalette(); return; }
  if(mod&&e.shiftKey&&key==='o'){ e.preventDefault(); newChat(); return; }
  // By Shift, not by the case of the letter: with Caps Lock on, the one opened the other.
  if(mod&&e.shiftKey&&key==='m'){ e.preventDefault(); if(!_visibleDialog()) toggleModelMenu(); return; }
  // Ctrl on a Mac too, where Cmd+M puts a window away into the Dock.
  if(e.ctrlKey&&!e.metaKey&&!e.shiftKey&&key==='m'){ e.preventDefault(); toggleMic(); return; }
  // Ctrl+S used to open Settings too; it means "save" everywhere else, and
  // Ctrl+, is the settings key people already know.
  if(mod&&key===','){ e.preventDefault(); openSettings(); return; }
  // In this chat, or over everything while there is no chat to look in.
  if(mod&&!e.shiftKey&&key==='f'){ e.preventDefault(); if(getThread().querySelector('.msg-row')) findOpen(); else openPalette(); return; }
  if(e.key==='F2'&&!_visibleDialog()&&!menuOpen()){ e.preventDefault(); nameByKey(); return; }
  // F3 and Ctrl/Cmd+G go on from match to match, as they do in a browser.
  if(findIsOpen()&&(e.key==='F3'||mod&&key==='g')){ e.preventDefault(); findGo(e.shiftKey?-1:1); return; }
  if(mod&&!e.shiftKey&&key==='b'){ e.preventDefault(); toggleSessions(); return; }
  if(mod&&e.shiftKey&&key==='c'){ e.preventDefault(); copyLastReply(); return; }
  if(!_visibleDialog()&&!menuOpen()&&!inUse(e.target,FIELDS)){
    if(sendsMessage(e)&&!inUse(e.target)&&approveByKey(e)){ e.preventDefault(); return; }
    if(typesText(e)) return cursorForTyping();
  }
  if(!e.defaultPrevented&&!_visibleDialog()&&!menuOpen()&&scrollsChat(e)){ e.preventDefault(); return; }
  if(e.key==='Escape'){
    // Whatever is open on top closes first. Stop used to win outright, so Esc in
    // Settings during a reply threw the reply away and left the dialog open.
    if(!$('#confirmModal').classList.contains('hidden')){ closeDialog('#confirmModal'); _confirmCb=null; }
    else if(!$('#pictureModal').classList.contains('hidden')) closeDialog('#pictureModal');
    else if(!$('#ctxMenu').classList.contains('hidden')) hideCtx(true);
    else if(!$('#newProjectModal').classList.contains('hidden')) closeNewProjectModal();
    else if(!$('#projectModal').classList.contains('hidden')) closeProjectPicker();
    else if(!$('#projConfigModal').classList.contains('hidden')) closeProjectConfig();
    else if(!$('#paletteModal').classList.contains('hidden')) closePalette();
    else if(!$('#settingsModal').classList.contains('hidden')) closeSettings();
    else if(!$('#modelsModal').classList.contains('hidden')) mbEsc();
    else if(!$('#headerMenu').classList.contains('hidden')) closeHeaderMenu(true);
    else if(!$('#noticePanel').classList.contains('hidden')) closeNotices(true);
    else if(!$('#modelMenu').classList.contains('hidden')) closeModelMenu();
    else if(!$('#ctxPanel').classList.contains('hidden')) closeContextPanel(true);
    else if($('#sessionsPanel').classList.contains('open')) closeSessions();
    else if(findIsOpen()) findClose();
    // With nothing open, Escape ends the reading aloud and, mid-reply, means "stop", as it does in
    // the other chat apps, unless the reply is waiting for a yes or a no. Held down, the no must
    // not become a stop.
    else if(performance.now()-_escClosed>700&&!refuseByKey(e)){
      if(vc.on||vc.dictating){ if(!e.repeat) voiceEsc(); return; }
      hush(); if(state.busy&&!e.repeat) abortGeneration(); }
  }
});

// ---- SETTINGS -----------------------------------------------------------------
// Sections on the left, one pane at a time, and no Save button: each control
// applies as it changes and the header says "Saved". The one-form dialog this
// replaces sent every field on Save, so a single rejected value (a bad port)
// held back the nine that were fine.
const ST_PANES={general:'General',appearance:'Appearance',personalization:'Personalization',models:'Models',
  tuning:'Tuning',tools:'Tools',connections:'Connections',voice:'Voice',notifications:'Notifications',devices:'Devices',shortcuts:'Shortcuts',data:'Data',about:'About'};
let _stPane='general', _stStatusTimer=null, _stPairTimer=null;
function stStatus(text,isErr){
  const el=$('#settingsStatus'); if(!el) return;
  // Custom instructions are saved on closing too, when nobody can see this line any more.
  if(isErr&&text&&$('#settingsModal').classList.contains('hidden')){ toast((/^Not saved/.test(text)?'':'Your last change is not saved. ')+text,true); return; }
  clearTimeout(_stStatusTimer);
  el.textContent=text||''; el.classList.toggle('error',!!isErr);
  if(text&&!isErr&&!/…$/.test(text)) _stStatusTimer=setTimeout(()=>{ el.textContent=''; },1800);
}
// On a phone the sections are a page of their own, and a section has a way back to it.
function stShowAll(all){
  const on=all&&PHONE_MEDIA.matches;
  $('.st-card').classList.toggle('all',on); $('#stBack').hidden=!!all||!PHONE_MEDIA.matches;
  $('#stPaneTitle').textContent=on?'Settings'+(IS_REMOTE&&theComputer.name?' on '+theComputer.name:''):ST_PANES[_stPane];
}
$('#stBack').onclick=()=>{ stShowAll(true); refocus($('.st-tab.active')); };
PHONE_MEDIA.addEventListener('change',()=>stShowAll(false));
function stSelectPane(name,{focus=false}={}){
  if(!ST_PANES[name]||$('#stTab-'+name).hidden) name='general';
  _stPane=name; stShowAll(false);
  document.querySelectorAll('.st-tab').forEach(t=>{
    const on=t.dataset.pane===name;
    t.classList.toggle('active',on); t.setAttribute('aria-selected',on?'true':'false'); t.tabIndex=on?0:-1;
    if(on&&focus) t.focus();
  });
  document.querySelectorAll('.st-pane').forEach(p=>{ p.hidden=p.dataset.pane!==name; });
  $('#stPaneTitle').textContent=ST_PANES[name];
  $('#stBody').scrollTop=0;
  // In the strip on a phone the chosen section could be out of sight.
  requestAnimationFrame(()=>$('.st-tab.active').scrollIntoView({block:'nearest',inline:'center'}));
  if(name==='tuning') tnLoadStatus();
  if(name==='notifications') stLoadPlanned();
  if(name==='models') stCheckUnknown();
  stWatchChrome();
  try{ sessionStorage.setItem('cagentic_settings_pane',name); }catch(e){}
}
function stFieldError(field,message){
  const row=field.closest('.st-row'); if(!row) return;
  let note=row.querySelector('.st-field-error');
  if(!message){ field.removeAttribute('aria-invalid'); field.removeAttribute('aria-describedby'); if(note) note.remove(); return; }
  if(!note){
    note=document.createElement('small'); note.className='st-field-error'; note.id=field.id+'Error'; note.setAttribute('role','alert');
    (row.querySelector('.st-label')||row).appendChild(note);
  }
  note.textContent=message; field.setAttribute('aria-invalid','true'); field.setAttribute('aria-describedby',note.id);
}
// config.json or the database could not be read (a hand edit, a power cut), so what is on screen
// may not be what the person had. Said once per window, until it is clicked: the app may have
// started with the computer, long before anyone looks. Settings > Data keeps the whole text.
function stNoteFileProblem(text){
  if(!text) return;
  try{
    if(sessionStorage.getItem('cagentic_file_problem')===text) return;
    sessionStorage.setItem('cagentic_file_problem',text);
  }catch(e){}
  toast(text.replace(/^(.+?\.) .*$/s,'$1'),true,{label:'Details',run:()=>openSettings('data'),stays:true});
}
// One request per change. On failure the control goes back to what the gateway
// last confirmed, so the page never shows a value that was not saved.
let _stNewest=0, _stSaving=0, _stPromptUnsaved=null;
async function saveSetting(patch,refused){
  const mine=++_stNewest, since=mm.changes; _stSaving++;
  // Instructions someone wrote stay in the box until they are really saved, also when the
  // dialog was closed in between: a failed save used to throw the text away.
  if('system_prompt' in patch) _stPromptUnsaved=patch.system_prompt;
  stStatus('Saving…');
  try{
    let saved;
    try{ saved=await api('/api/settings',patch); }finally{ _stSaving--; }
    if(_stPromptUnsaved===patch.system_prompt) _stPromptUnsaved=null;
    if(mine!==_stNewest){
      // Something else was changed meanwhile. This answer may be older than that change, and
      // filling the page from it put the control back; the last one to arrive settles it.
      // What a service said is this one's alone, and its row waits for it.
      if(_stSaving){ state.settings.providers=saved.providers; return true; }
      saved=await api('/api/settings');
    }
    adoptSettings(saved,since); _readFor='';
    stAfterSave(); stStatus('Saved'); setConnectionState('online');
    return true;
  }catch(e){
    // *refused* says it where it was typed, and then the header says nothing.
    stStatus(refused&&e.status===400&&refused(e.message)?'':e.message||'Couldn’t save your settings. Try again.',true);
    try{ const at=mm.changes; adoptSettings(await api('/api/settings'),at); }catch(_){}
    stFill();
    return false;
  }
}
// What "always allow" has let through, with the way back. It was nowhere to be seen, and
// a click too many could only be undone by restarting the app.
function stFillApprovals(list){
  const box=$('#stApprovals'); if(!box) return;
  box.hidden=!list.length; box.replaceChildren();
  list.forEach(a=>{
    const row=document.createElement('div'); row.className='st-row';
    const label=document.createElement('div'); label.className='st-label';
    const what=document.createElement('label'); what.textContent=(a.allowed?'Runs without asking: ':'Never runs: ');
    const code=document.createElement('code'); code.textContent=a.text; what.append(code);
    const when=document.createElement('small'); when.textContent=a.saved?'A saved rule.':'Until you close Cagentic.';
    label.append(what,when);
    const b=document.createElement('button'); b.type='button'; b.className='btn-ghost'; b.textContent=a.saved?'Remove':'Ask again';
    b.setAttribute('aria-label',b.textContent+': '+a.text);
    b.onclick=async()=>{ if(await saveSetting({ask_again:a.key})) stFillApprovals(state.settings.approvals||[]); };
    row.append(label,b); box.append(row);
  });
}
function stAfterSave(){
  const s=state.settings;
  state.userName=s.user_name||'';
  refreshModelMenu(); refreshContextMeter();
  const title=document.querySelector('.j-empty-title');
  if(title&&s.model){ title.textContent=emptyTitle(); drawCards(quickNow()); }
  stFill();
}
function stSetRadio(group,value){
  group.querySelectorAll('[role="radio"]').forEach(b=>{
    const on=b.dataset.value===String(value);
    b.setAttribute('aria-checked',on?'true':'false'); b.tabIndex=on?0:-1;
  });
  if(!group.querySelector('[role="radio"][tabindex="0"]')){ const first=group.querySelector('[role="radio"]'); if(first) first.tabIndex=0; }
}
// With none chosen a model gets the temperature it came with, and the slider stands there.
function stFillTemp(){
  const t=(state.settings||{}).temperature, auto=t===null||t===undefined, own=(((_tuneStatus||{}).limits||{}).parameters||{}).temperature;
  const shown=auto?'Auto'+(own===undefined?'':' ('+own+')'):(+t).toFixed(2);
  $('#setTemp').value=auto?(own===undefined?0.6:own):t; $('#setTemp').setAttribute('aria-valuetext',shown);
  $('#tempVal').textContent=shown; $('#tempAuto').hidden=auto;
}
// Fill every control from what is known. Skips the field being typed in, so a
// save triggered elsewhere cannot overwrite a half-written name or prompt.
function stFill(){
  const s=state.settings||{}, active=document.activeElement;
  const set=(id,value)=>{ const el=$('#'+id); if(el&&el!==active) el.value=value; };
  const check=(id,on)=>{ const el=$('#'+id); if(el) el.checked=!!on; };
  set('setName',s.user_name||'');
  stFillModels();
  if($('#setTemp')!==active) stFillTemp();
  check('setStream',s.stream); stFillFree();
  stFillApprovals(s.approvals||[]);
  check('setProactive',s.proactive_enabled!==false);
  check('setDesktopNotifications',s.desktop_notifications!==false);
  $('#stNotifyNote').hidden=s.proactive_enabled===false||(s.tool_groups||[]).some(g=>g.enabled&&(g.name==='reminders'||g.name==='life'));
  check('setMemory',s.memory_enabled!==false); check('setMemoryLearn',s.memory_learn!==false);
  set('setGwPort',s.gateway_port||8700);
  const portNow=s.gateway_port_active, portMoved=portNow&&portNow!==(s.gateway_port||8700);
  $('#stPortHint').textContent='Applies the next time Cagentic starts.'+(portMoved?' It is using '+portNow+' now.':'');
  set('setSysPrompt',_stPromptUnsaved===null?s.system_prompt||'':_stPromptUnsaved); stPromptCount();
  check('setLan',s.lan);
  document.querySelectorAll('#settingsModal [role="radiogroup"][data-setting]').forEach(g=>stSetRadio(g,s[g.dataset.setting]||'default'));
  document.querySelectorAll('#settingsModal [role="radiogroup"][data-pref]').forEach(g=>{
    stSetRadio(g,g.dataset.pref==='theme'?(document.documentElement.dataset.theme||'auto'):prefs[g.dataset.pref]);
  });
  document.querySelectorAll('#settingsModal input[type="checkbox"][data-pref]').forEach(c=>{ c.checked=!!prefs[c.dataset.pref]; });
  check('prefVoiceOut',state.voiceOut);
  stFillFolder();
  $('#stVersion').textContent=s.version||'--';
  $('#stFileProblem').hidden=!s.file_problem; $('#stFileProblemText').textContent=s.file_problem||'';
  $('#stDataProblem').hidden=!s.data_problem; $('#stDataProblemText').textContent=s.data_problem||'';
  // Network access is read once, when the app starts listening. The app no
  // longer offers to turn it on (it isn't encrypted), so the group shows only
  // while it is on or still listening, which is someone's hand-set config.
  $('#stLanGroup').hidden=!(s.lan||s.lan_active);
  $('#stWinSandboxRow').hidden=!s.windows_sandbox_available;
  const pending=!!s.lan!==!!s.lan_active;
  $('#stLanHint').textContent=pending
    ? 'Quit and reopen Cagentic to stop listening on your network.'
    : 'Not encrypted: anyone on the same Wi-Fi could read the key. Turn this off unless you need it.';
  $('#stLanAddressRow').hidden=!s.lan_active;
  $('#stLanAddress').textContent=s.lan_url||'';
  const tail=s.tailscale||{};
  check('setTailscale',tail.on); $('#setTailscale').disabled=IS_REMOTE;   // off would shut out the phone that did it
  if(IS_REMOTE) $('#stTailHint').textContent='This is how you are connected now. It can be turned off on the computer.';
  $('#stTailProblemRow').hidden=!tail.problem;
  $('#stTailProblem').textContent=tail.problem?tail.problem+' Cagentic looks again about once a minute.':'';
  $('#stTailAddressRow').hidden=!tail.url; $('#stTailAddress').textContent=tail.url||'';
  $('#stPairGroup').hidden=IS_REMOTE||!(tail.url||s.lan_active);
  if(!_stPairTimer) $('#stPairHint').textContent='Shows a one-time code to enter on the device.';
  stLoadDevices(); stRenderPlanned();
  stRenderProviders(); stRenderToolGroups(); stRenderMemory(); tnFill(); stFoldNote();
}
// ---- the folder ----
// The system's own folder window belongs to the desktop shell. A page in a browser can only say
// where the folder is.
function shellCall(name){ const a=IS_DESKTOP&&window.pywebview&&window.pywebview.api; return a&&a[name]?(...args)=>a[name](...args):null; }
function stFillFolder(){
  const s=state.settings||{}, folder=s.workspace_folder||s.workspace||'', picks=!!shellCall('choose_workspace');
  $('#stWorkspace').textContent=folder;
  $('#stWorkspaceCopy').hidden=!folder||picks; $('#stFolderElsewhere').hidden=picks;
  $('#stWorkspaceOpen').hidden=$('#stWorkspaceChange').hidden=!picks;
}
// ---- acting without asking ----
// What it reaches, in the words the question, the switch and the badge share. A command that isn't
// confined can change any file, so "in this folder" would be a promise nobody keeps.
function freeReach(){
  const s=state.settings||{}, where=s.workspace_words||'its folder';
  return s.commands_confined?'changes files and runs commands in '+where:'changes files in '+where+' and runs commands';
}
function stFillFree(){
  const s=state.settings||{};
  $('#setYolo').checked=!!s.yolo; $('#setYolo').closest('.st-row').classList.toggle('on',!!s.yolo);
  $('#setYoloHint').textContent='Cagentic '+freeReach()+' without asking you first.'+(s.commands_confined?'':' Commands can change any of your files.')+' It ends when you quit Cagentic.';
}
// One switch lets a small local model change files, and nothing outside Settings said that it was
// on. Whoever turned it on for one job had it on for months.
function paintFree(){ $('#freeBadge').classList.toggle('hidden',!(state.settings&&state.settings.yolo)); }
async function setFree(on){
  if(!await saveSetting({yolo:on})||on) return;
  if($('#settingsModal').classList.contains('hidden')) toast('Cagentic asks again before it changes files or runs commands');
}
// What was changed in there still counts while Advanced is closed, so its line says so.
function stFoldNote(){
  const now=state.settings.tuning||{}, was=state.settings.tuning_defaults||{};
  const n=[...document.querySelectorAll('#tnMore [data-tune]')].filter(el=>(now[el.dataset.tune]??null)!==(was[el.dataset.tune]??null)).length;
  const kept=_tuneStatus&&_tuneStatus.context_memory, all=n+(kept&&kept.kind&&!kept.why_not?1:0);
  $('#tnChanged').textContent=all?all+' changed':'';
}
function stFillModels(){
  const s=state.settings||{}, sel=$('#setModel'); if(!sel||sel===document.activeElement) return;
  // Always among them, also when it is gone or none is chosen: a list without it would show its
  // first model as the default.
  const chosen=s.default_model||'', groups=((mm.catalog||fallbackCatalog()).groups||[]).map(g=>[g.label,g.models.filter(canAnswer).map(m=>m.spec)]).filter(g=>g[1].length);
  sel.innerHTML='';
  const add=(to,m)=>{ const o=document.createElement('option'); o.value=m; o.textContent=m?modelTitle(m):'None chosen yet'; if(m===chosen) o.selected=true; to.appendChild(o); };
  if(!groups.some(g=>g[1].includes(chosen))) add(sel,chosen);
  // The same model can be here and at a service, where the messages go somewhere else.
  groups.forEach(([label,all])=>{
    const box=groups.length>1?sel.appendChild(document.createElement('optgroup')):sel;
    if(box!==sel) box.label=label;
    all.forEach(m=>add(box,m));
  });
}
function stPromptCount(){
  const ta=$('#setSysPrompt'), out=$('#sysPromptCount'); if(!ta||!out) return;
  const n=ta.value.length, full=n>=ta.maxLength;  // the box cuts a longer paste without a word
  out.textContent=n?n.toLocaleString(UI_LANG)+' / 8,000'+(full?'. Anything longer is cut off here.':''):'';
}
// What a provider's row says beside its name: only what is known about the key. "Connected, 7 models"
// used to stand beside any made-up key without internet, from a list of names Cagentic knew.
const ST_CLOUD={works:'Connected',listed:'Key not tried yet',refused:'Key refused',no_credit:'No credit',unreachable:'Can’t be reached',unsuitable:'Wrong address',empty:'No models yet',unchecked:'Not checked yet'};
const _stChecking=new Set();
// An address somebody typed stays in its box until it is saved or Settings is opened again, and what
// is wrong with it (by provider) stands under it. The look at Ollama every few seconds put the saved
// one back as soon as the cursor was elsewhere: in the box for the key that belongs to it, which
// then went to the old address.
const _stTyped=new Set(), _stRefused=new Map(), _stSent=new Map(); // the last: what the save now running was given
function stRenderProviders(){
  const info=(state.settings&&state.settings.providers)||{};
  const keep=(box,saved)=>{ if(box!==document.activeElement&&!_stTyped.has(box.id)) box.value=saved||''; };
  document.querySelectorAll('.st-provider[data-provider]').forEach(card=>{
    const name=card.dataset.provider, p=info[name]||{};
    const stateEl=card.querySelector('.st-provider-state'), dot=card.querySelector('.st-dot');
    const count=p.models?p.models+' model'+(p.models===1?'':'s'):'';
    const wrong=card.querySelector('.st-problem'), refused=_stRefused.get(name)||'';
    let label, on, saved=false;
    if(name==='ollama'){
      const off=ollamaOff(), far=/^Ollama can.t be reached/.test(mem.problem);
      on=p.models>0&&!off;
      // "No models yet" was also said of an address where nothing answers.
      label=_stChecking.has(name)?'Checking…':off?(/isn.t installed/.test(mem.problem)?'Not installed':far?'Can’t be reached':'Not running')
        :on?count.replace(' ',' chat '):mem.available?'No models yet':mem.ollama==='starting'?'Starting…':mem.ollama==='slow'?'Not answering':'Checking…';
      if(label==='Checking…') on=false;
      card.querySelector('.st-provider-kind').textContent=p.elsewhere?'On another computer':'On this computer';
      const host=$('#setOllamaHost'), says=refused||(off&&far&&!_stTyped.has(host.id)?/, because /.test(mem.problem)?mem.problem:(p.host||'').replace(/^https?:\/\//,'')+' doesn’t answer. Ollama has to run there, with “Expose Ollama to the network” turned on in its settings.':'');
      if(wrong.textContent!==says) wrong.textContent=says;
      refused?host.setAttribute('aria-invalid','true'):host.removeAttribute('aria-invalid');
      keep(host,p.host);
      host.disabled=!!p.host_from_env;
      card.querySelector('[data-act="save-host"]').disabled=!!p.host_from_env;
      if(p.host_from_env) label+=' · set by OLLAMA_HOST';
    } else {
      saved=!!p.configured; on=saved&&p.status==='works';
      const good=on||p.status==='listed', checking=_stChecking.has(name);
      const own=name==='openai'&&p.name&&p.name!=='OpenAI';  // LM Studio's address was "OpenAI, Connected"
      label=checking?'Checking…':!saved?'Not connected':[p.status==='refused'&&!p.has_key?'Needs a key':(ST_CLOUD[p.status]||ST_CLOUD.unchecked)+(own&&on?' to '+p.name:''),p.key_hint?'key ending '+p.key_hint:'',good?count:''].filter(Boolean).join(' · ');
      const key=card.querySelector('input[type="password"]'), base=name==='openai'?$('#setOpenaiBase'):null;
      const at=(refused||p.problem_field==='address'||p.status==='empty')&&base?base:key;
      const says=checking?'':refused||p.problem||'';
      let again=card.querySelector('[data-act="check"]');
      if(!again){
        const row=document.createElement('div'); row.className='st-provider-note';
        again=document.createElement('button'); again.type='button'; again.className='st-btn'; again.dataset.act='check'; again.textContent='Check again';
        row.appendChild(again); wrong.after(row);
      }
      if(wrong.previousElementSibling!==at.closest('.st-inline')) at.closest('.st-inline').after(wrong,again.parentElement); // under the box it is about
      if(wrong.textContent!==says) wrong.textContent=says;
      // Asking again says nothing new about credit: only an answered message does.
      const topUp=p.status==='no_credit'&&BILLING[p.name];
      again.textContent=topUp?'Add credit':'Check again';
      again.parentElement.hidden=!saved||!says||!!refused||p.status==='works'||p.status==='no_credit'&&!topUp;
      [key,base].forEach(box=>{ if(box) says&&box===at&&(refused||p.problem_field)?box.setAttribute('aria-invalid','true'):box.removeAttribute('aria-invalid'); });
      key.placeholder=p.from_env?'Set by an environment variable':p.has_key?'Enter a new key to replace it':saved?'None needed so far':name==='openai'?'sk-...':'sk-ant-...';
      key.disabled=!!p.from_env;
      card.querySelector('[data-act="save-key"]').disabled=!!p.from_env;
      const remove=card.querySelector('[data-act="remove-key"]');
      remove.hidden=!p.has_key||!!p.from_env;
      if(base) keep(base,p.base_url);
    }
    stateEl.textContent=label; stateEl.title=label; dot.classList.toggle('on',!!on);
  });
}
// Asks a provider whether the saved key works: when its row is first looked at, and by a click.
async function stCheckProvider(name){
  if(_stChecking.has(name)) return;
  _stChecking.add(name); stRenderProviders();
  const since=mm.changes;
  try{ adoptSettings(await api('/api/providers/check',{provider:name}),since); loadModelCatalog(); }
  catch(e){ stStatus(e.message||'Couldn’t check that. Try again.',true); }
  if(!_stSent.has(name)) _stChecking.delete(name); // or a save that came later is still being asked
  stRenderProviders();
}
function stCheckUnknown(){
  const info=(state.settings&&state.settings.providers)||{};
  // A program of one's own is started and closed all day long: “Connected” was said of one that is off.
  for(const name of ['openai','anthropic']) if(info[name]&&info[name].configured&&(info[name].at_home||/^(unchecked|unreachable|empty)$/.test(info[name].status))) stCheckProvider(name);
}
function stRenderToolGroups(){
  const groups=(state.settings&&state.settings.tool_groups)||[], names=groups.map(g=>g.name+(g.more?'-':'')).join(' ');
  const host=$('#stToolGroups');
  // Built once, then only updated: redrawing the rows after every save dropped the keyboard
  // focus from the switch that had just been used.
  if(host.dataset.names!==names){
    host.dataset.names=names;
    const row=g=>'<div class="st-row"><div class="st-label"><label for="tg-'+esc(g.name)+'">'+esc(g.label)+'</label><small></small></div>'+
      '<label class="toggle"><input id="tg-'+esc(g.name)+'" type="checkbox" data-group="'+esc(g.name)+'" /><span></span></label></div>'+
      (ST_NEEDS[g.name]?'<div class="st-needs" id="needs-'+esc(g.name)+'" hidden></div>':'');
    host.innerHTML=groups.filter(g=>!g.more).map(row).join('');
    $('#stToolGroupsMore').innerHTML=groups.filter(g=>g.more).map(row).join('');
    $('#tgMore').hidden=!groups.some(g=>g.more);
    document.querySelectorAll('#stPane-tools input[data-group]').forEach(c=>{
      c.onchange=()=>saveSetting({tool_groups:{[c.dataset.group]:c.checked}});
    });
  }
  groups.forEach(g=>{
    const c=document.getElementById('tg-'+g.name); if(!c) return;
    c.checked=!!g.enabled; c.closest('.st-row').querySelector('small').textContent=g.hint||'';
  });
  stFillNeeds();
}
// What a tool still needs before it can do anything, under its own switch. Browser, GitHub and MCP
// could be switched on and said "Saved", and nothing told the person that this wasn't all.
const ST_NEEDS={web:stNeedsSearch,browser:stNeedsChrome,github:has=>has.token?'':svLink('GitHub isn\u2019t connected yet.'),life:stNeedsAccounts};
const svLink=text=>'<p class="st-needs-line"><span class="st-dot" aria-hidden="true"></span>'+text+'</p>'+stDo('open-connections','Open Connections');
// Drawn only when something about it changed: a half-typed token would go, and the focus.
function stKeepFill(box,now,draw,other){
  if(box.dataset.now===now) return;
  const was=box.contains(document.activeElement)?document.activeElement:null, of=was&&was.dataset.name&&'[data-name="'+CSS.escape(was.dataset.name)+'"]';
  const same=was&&(was.id?'#'+was.id:'[data-do="'+was.dataset.do+'"]'+(of||'')), typed=[...box.querySelectorAll('[data-keep]')].map(f=>[f.id,f.value]);
  box.dataset.now=now;
  const html=draw();
  box.innerHTML=html; box.hidden=!html;
  // One server's news mustn't cost what is being pasted for the next.
  typed.forEach(([id,text])=>{ const field=document.getElementById(id); if(field) field.value=text; });
  // On the switch of the whole group, the next press of Space would turn it off.
  if(was){ const next=box.querySelector(same)||of&&box.querySelector(of)||box.querySelector('button')||other; if(next) next.focus({preventScroll:true}); }
}
function stFillNeeds(){
  const s=state.settings||{}, has=s.connections||{};
  (s.tool_groups||[]).forEach(g=>{
    const box=ST_NEEDS[g.name]&&document.getElementById('needs-'+g.name); if(!box) return;
    const now=JSON.stringify([g.enabled,has[g.name],g.name==='life'&&[_stJoin,_stAccountAt]]);
    stKeepFill(box,now,()=>g.enabled&&has[g.name]?ST_NEEDS[g.name](has[g.name]):'',document.getElementById('tg-'+g.name));
  });
  svFill(has);
  stWatchChrome();
}
const stDo=(what,label,cls)=>'<button class="st-btn'+(cls?' '+cls:'')+'" type="button" data-do="'+what+'"><span>'+label+'</span></button>';
function stNeedsChrome(has){
  const line=text=>'<p class="st-needs-line"><span class="st-dot'+(has.connected?' on':'')+'" aria-hidden="true"></span>'+text+'</p>';
  const note=text=>text?'<small class="st-provider-note">'+esc(text)+'</small>':'';
  if(has.connected) return line('Connected to Chrome.')+note(has.note);
  if(!has.folder) return line('Chrome isn\u2019t connected.')+note(has.note);
  return line('Chrome isn\u2019t connected yet.')+note(has.note||'It takes an extension, which comes with Cagentic. Add it once, and it connects by itself:')+'<ol class="st-steps">'+
    '<li>Open <code>chrome://extensions</code> in Chrome, or <code>edge://extensions</code> in Edge. '+stDo('copy-page','Copy address')+'</li>'+
    '<li>Switch on \u201cDeveloper mode\u201d, and leave it on.</li>'+
    '<li>Press \u201cLoad unpacked\u201d, '+(theComputer.system==='mac'?'then \u2318 Shift G, and paste':'paste')+' this folder there, and choose it. '+stDo('copy-extension','Copy path')+'<code class="st-path">'+esc(has.folder)+'</code></li></ol>';
}
// Who is asked when the web is searched. What is chosen is tried at once, and what came of it
// stands here: a key with a letter missing only showed as searches that found as little as before.
function stNeedsSearch(has){
  const one=(has.services||[]).find(s=>s.id===has.service), address=one&&one.needs==='address';
  const site=one&&'<a href="'+esc(one.link)+'" target="_blank" rel="noopener noreferrer">';
  const ready=one&&(!one.needs||has.has);
  return '<div class="st-inline st-search"><label for="setSearch">Search with</label><select id="setSearch" class="st-select" data-do="search-service">'+
      '<option value="">DuckDuckGo and Bing</option>'+(has.services||[]).map(s=>'<option value="'+esc(s.id)+'"'+(s.id===has.service?' selected':'')+'>'+esc(s.title)+'</option>').join('')+'</select></div>'+
    (one&&one.needs?'<div class="st-inline"><input id="setSearchKey" class="st-input mono" type="'+(address?'text':'password')+'" spellcheck="false" autocomplete="off" aria-label="'+esc(one.title)+' '+one.needs+'" placeholder="'+
      esc(address?has.address||'http://localhost:8080':has.has?'Saved'+(has.hint?', ends in '+has.hint:'')+'. Paste to replace':'Paste the key')+'" />'+
      stDo('search-save','Save')+(has.has?stDo('search-remove','Remove','quiet'):'')+'</div>':'')+
    (ready&&has.works?'<p class="st-needs-line"><span class="st-dot on" aria-hidden="true"></span>'+esc(one.title)+' works.</p>':'')+
    (has.problem?'<small class="st-provider-note st-problem" role="status">'+esc(has.problem)+' DuckDuckGo and Bing are asked until it works.</small>':'')+
    '<small class="st-provider-note">'+(one?esc(one.about)+' '+site+(one.needs==='key'&&!has.has?'Get a key':'Learn more')+'</a>. What is searched for is sent there.':'Free, and they sometimes turn a program away. A search service is more dependable, above all for deep research.')+'</small>';
}
async function stSearch(patch,done){
  if('search_service' in patch?patch.search_service:patch.search_key) stStatus('Trying it\u2026');
  const ok=await saveSetting(patch), has=((state.settings||{}).connections||{}).web||{};
  if(ok) stStatus(has.problem?'':done);
}
function stNeedsGithub(has){
  const token='Token'+(has.hint?' ending '+has.hint:'')+(has.from_env?' from an environment variable':'');
  const says=!has.token?'No token is saved':has.login?'Signed in as '+has.login+' \u00b7 '+token[0].toLowerCase()+token.slice(1):token+(has.problem||has.from_env?'':' saved');
  const line='<p class="st-needs-line"><span class="st-dot'+(has.token&&!has.problem?' on':'')+'" aria-hidden="true"></span>'+esc(says)+'</p>';
  if(has.from_env) return line;
  return line+
    '<div class="st-inline"><input id="setGithubToken" class="st-input mono" type="password" spellcheck="false" autocomplete="off" aria-label="GitHub access token" placeholder="'+(has.token?'Paste a new token to replace it':'Paste the token')+'" />'+
    stDo('github-save','Save')+(has.token?stDo('github-remove','Remove','quiet'):'')+'</div>'+
    (has.problem?'<small class="st-provider-note st-problem" role="status">'+esc(has.problem)+'</small>':'')+
    (has.login?'':'<small class="st-provider-note"><a href="https://github.com/settings/personal-access-tokens" target="_blank" rel="noopener noreferrer">Create a token on GitHub</a>. You choose there which repositories it may see.</small>');
}
// Which servers there are and how each one is doing. It was a list of names, and one that couldn't
// start said so only in the middle of a chat.
function stNeedsServers(has){
  const all=has.servers||[], of=s=>' data-name="'+esc(s.name)+'"';
  const row=s=>'<div class="st-mem-row"><div class="st-mem-text"><span>'+esc(s.name)+'</span><small'+(/^(failed|sign-in)$/.test(s.state)?' class="pending"':'')+' role="status">'+esc(s.said)+'</small></div><div class="st-mem-acts">'+
    (s.state==='sign-in'?'<button class="st-btn" type="button" data-do="server-sign-in"'+of(s)+'><span>Sign in</span></button>':'')+
    (s.state==='waiting'&&s.open?'<a class="st-btn" href="'+esc(s.open)+'" target="_blank" rel="noopener noreferrer"><span>Open the page</span></a>':'')+
    (s.state==='idle'||s.state==='failed'?'<button class="st-btn" type="button" data-do="server-check"'+of(s)+'><span>'+(s.state==='idle'?'Check':'Try again')+'</span></button>':'')+
    '<label class="toggle"><input type="checkbox" data-do="server-switch"'+of(s)+' aria-label="Use '+esc(s.name)+'"'+(s.state==='off'?'':' checked')+' /><span></span></label>'+
    '<button class="icon-btn" type="button" data-do="server-remove"'+of(s)+' aria-label="Remove '+esc(s.name)+'" title="Remove"><svg class="ico sm" aria-hidden="true"><use href="#i-trash"/></svg></button></div></div>';
  return (all.length?'<div class="st-servers">'+all.map(row).join('')+'</div>':'<p class="st-needs-line"><span class="st-dot" aria-hidden="true"></span>None yet. What isn\u2019t above can be added here, if it has an MCP server.</p>')+
    (has.problem?'<small class="st-provider-note st-problem" role="status">'+esc(has.problem)+'</small>':'')+
    '<div class="st-inline"><textarea id="setServer" data-keep class="st-textarea mono" rows="4" spellcheck="false" autocomplete="off" aria-label="Block, command or address of a server" placeholder="'+esc('{"mcpServers": {"notion": {"command": "npx", \u2026}}}')+'"></textarea>'+stDo('server-add','Add')+'</div>'+
    '<small class="st-provider-note">Paste what the server\u2019s own page shows: its address, the command, such as \u201cclaude mcp add\u201d, or the block, which often begins with \u201cmcpServers\u201d, with your key in it. Many are programs that run on this computer, so only add one you trust. <a href="https://github.com/Darthness2/Cagentic#configuring-mcp-servers" target="_blank" rel="noopener noreferrer">How to add one</a></small>';
}
let _stServerAt=false;
async function stServer(change){
  // Not by disabling the button that was pressed: it would lose the focus.
  if(!_stServerAt){
    _stServerAt=true;
    const since=mm.changes;
    try{ adoptSettings(await api('/api/servers',change),since); if(change.do==='add') $('#setServer').value=''; stStatus(change.do==='check'?'':'Saved'); }
    catch(e){ stStatus(e.message||'That didn\u2019t work. Try again.',true); }
    _stServerAt=false;
  }
  $('#svOwn').dataset.now='';  // a switch that changed nothing goes back
  stRenderToolGroups();
}
// The services that are connected with one click. Each says what it is for, then how it is doing.
const _svBusy=new Set();
function svCard(s){
  const of=' data-name="'+esc(s.id)+'"', busy=_svBusy.has(s.id);
  const act=(what,label,cls)=>'<button class="st-btn'+(cls?' '+cls:'')+'" type="button" data-do="'+what+'"'+of+' aria-label="'+label+' '+esc(s.title)+'"><span>'+label+'</span></button>';
  const on=!!s.state&&s.state!=='waiting', bad=/^(failed|sign-in)$/.test(s.state)||!on&&s.problem&&s.state!=='waiting';
  const said=busy&&s.state!=='waiting'?'Connecting\u2026':s.state==='waiting'?'Waiting for you in your browser\u2026':s.state==='ready'&&s.tools?s.tools+(s.tools===1?' tool':' tools'):on?s.said:'';
  const line=s.state==='waiting'||busy||on?said:s.problem||s.about;
  return '<div class="sv-card'+(on?' on':'')+(bad?' bad':'')+'" role="listitem"><span class="sv-mark" aria-hidden="true">'+esc(s.title[0].toUpperCase())+'</span>'+
    '<div class="sv-text"><strong>'+esc(s.title)+(s.state==='ready'||s.state==='idle'?'<span class="st-dot on" title="Connected"></span>':'')+'</strong><small'+(bad?' class="pending"':'')+' role="status">'+esc(line)+'</small></div>'+
    '<div class="sv-acts">'+(
      s.state==='waiting'?(s.open?'<a class="st-btn" href="'+esc(s.open)+'" target="_blank" rel="noopener noreferrer"><span>Open the page</span></a>':'')+act('service-cancel','Cancel','quiet'):
      busy?'':
      s.state==='sign-in'?act('service-connect','Sign in')+act('service-disconnect','Disconnect','quiet'):
      s.state==='failed'?act('service-check','Try again')+act('service-disconnect','Disconnect','quiet'):
      s.state==='off'?act('service-connect','Switch on')+act('service-disconnect','Disconnect','quiet'):
      on?act('service-disconnect','Disconnect','quiet'):act('service-connect',s.problem?'Try again':'Connect'))+'</div></div>';
}
if(IS_REMOTE){
  $('#stPane-connections').classList.add('look-only');
  $('#svNote').textContent='Connect services on the computer itself: signing in opens a page there. What is connected works from here too.';
}
function svFill(has){
  const all=has.services||[], on=s=>!!s.state;
  stKeepFill($('#svGrid'),JSON.stringify([all,[..._svBusy]]),()=>[...all.filter(on),...all.filter(s=>!on(s))].map(svCard).join(''));
  stKeepFill($('#svGithub'),JSON.stringify(has.github||{}),()=>stNeedsGithub(has.github||{}));
  stKeepFill($('#svOwn'),JSON.stringify(has.mcp||{}),()=>stNeedsServers(has.mcp||{}));
  const own=$('#svOwnFold'), token=$('#svTokenFold'), github=all.find(s=>s.id==='github')||{};
  // What somebody set up, or has to see to, isn't folded away. Once: closing it again is up to them.
  if(!own.dataset.shown&&(has.mcp||{}).servers&&(has.mcp.servers.length||has.mcp.problem)){ own.open=true; own.dataset.shown='1'; }
  if(github.problem&&token.dataset.shown!==github.problem){ token.open=true; token.dataset.shown=github.problem; }
}
async function svChange(what,id,name){
  if(_svBusy.has(id)) return;
  _svBusy.add(id); stStatus(''); stFillNeeds();
  const since=mm.changes;
  try{ adoptSettings(await api('/api/servers',what==='check'?{do:what,name}:{do:what,service:id}),since); }
  catch(e){ stStatus(e.message||'That didn\u2019t work. Try again.',true); }
  _svBusy.delete(id); stRenderToolGroups();
}
// The person's own calendars and mailboxes. A password typed into a chat stays in that chat, and a
// model in the cloud reads it. Typed here it goes to the service it is for, and nowhere else.
const ST_JOIN={
  calendar:{add:'Add a calendar',fields:[['address','Address','https://\u2026'],['username','User name','Only for iCloud, Fastmail and the like'],['password','Password','']],
    help:'<ul class="st-steps st-provider-note"><li>Google: open <a href="https://calendar.google.com/calendar/r/settings" target="_blank" rel="noopener noreferrer">your calendar\u2019s settings</a>, choose the calendar on the left, and copy \u201cSecret address in iCal format\u201d.</li>'+
      '<li>Outlook: in the browser, under Settings, Calendar, Shared calendars, publish the calendar and copy the ICS link.</li>'+
      '<li>iCloud: <code>caldav.icloud.com</code>, with your Apple account and an <a href="https://account.apple.com" target="_blank" rel="noopener noreferrer">app-specific password</a>.</li></ul>'},
  mailbox:{add:'Add a mailbox',fields:[['address','Email','you@example.com'],['password','Password',''],['host','Mail server','Only if it isn\u2019t found']],
    help:'<small class="st-provider-note">Gmail, iCloud and Yahoo want an app password, which you create in your account there (<a href="https://myaccount.google.com/apppasswords" target="_blank" rel="noopener noreferrer">the page for Gmail</a>). Outlook.com and Hotmail can\u2019t be connected. Cagentic reads who wrote, when and about what, and changes nothing in the mailbox.</small>'},
};
let _stJoin={kind:'',error:'',busy:false}, _stAccountAt='';
function stNeedsAccounts(has){
  if(IS_REMOTE) return '<p class="st-needs-line"><span class="st-dot'+((has.all||[]).length?' on':'')+'" aria-hidden="true"></span>'+
    esc((has.all||[]).map(a=>a.name).join(', ')||'Your own calendar and mail aren\u2019t connected yet.')+'</p><small class="st-provider-note">They are connected on the computer itself.</small>';
  const all=has.all||[], of=a=>' data-name="'+esc(a.id)+'" data-kind="'+a.kind+'"', join=ST_JOIN[_stJoin.kind];
  const secret=id=>'<input id="'+id+'" data-keep class="st-input" type="password" autocomplete="off" spellcheck="false"';
  const row=a=>'<div class="st-mem-row"><div class="st-mem-text"><span>'+esc(a.name)+'</span><small'+(a.failed&&_stAccountAt!==a.id?' class="pending"':'')+' role="status">'+(_stAccountAt===a.id?'Reading\u2026':esc(a.said))+'</small>'+
    (a.refused?'<div class="st-inline">'+secret('newPassword-'+esc(a.id))+of(a)+' aria-label="New password for '+esc(a.name)+'" placeholder="New password" /><button class="st-btn" type="button" data-do="account-password"'+of(a)+'><span>Save</span></button></div>':'')+
    '</div><div class="st-mem-acts"><button class="st-btn" type="button" data-do="account-read"'+of(a)+'><span>Read now</span></button>'+
    '<button class="icon-btn" type="button" data-do="account-remove"'+of(a)+' aria-label="Disconnect '+esc(a.name)+'" title="Disconnect"><svg class="ico sm" aria-hidden="true"><use href="#i-trash"/></svg></button></div></div>';
  const field=([key,label,hint])=>'<label class="st-mini-label" for="join-'+key+'">'+label+'</label>'+
    (key==='password'?secret('join-password'):'<input id="join-'+key+'" data-keep class="st-input" type="text" autocomplete="off" spellcheck="false"')+' placeholder="'+esc(hint)+'" />';
  return (all.length?'<div class="st-servers">'+all.map(row).join('')+'</div>':'<p class="st-needs-line"><span class="st-dot" aria-hidden="true"></span>Your own calendar and mail aren\u2019t connected yet.</p>')+
    (join?'<div class="st-provider-body st-join" role="group" aria-label="'+join.add+'">'+join.fields.map(field).join('')+
        '<small class="st-provider-note st-problem" role="alert">'+esc(_stJoin.error)+'</small>'+
        '<div class="st-btns st-provider-note">'+stDo('account-add',_stJoin.busy?'Connecting\u2026':'Connect')+stDo('account-cancel','Cancel','quiet')+'</div>'+join.help+'</div>'
      :'<div class="st-btns">'+Object.keys(ST_JOIN).map(kind=>'<button class="st-btn" type="button" data-do="account-open" data-name="'+kind+'"><span>'+ST_JOIN[kind].add+'</span></button>').join('')+'</div>');
}
function stJoin(kind){
  const was=_stJoin, here=$('#needs-life').contains(document.activeElement); _stJoin={kind,error:'',busy:false};
  if(was.busy) api('/api/accounts',{do:'stop'}).catch(()=>{});
  // What was typed for the other one goes, the password first of all.
  document.querySelectorAll('.st-join [data-keep]').forEach(field=>{ field.value=''; });
  stFillNeeds();
  const at=kind?$('#join-address'):$('[data-do="account-open"][data-name="'+was.kind+'"]');
  if(at&&here) at.focus();  // it can end while somebody is writing a message
}
async function stJoinNow(){
  if(_stJoin.busy) return;
  const change={do:'add',kind:_stJoin.kind};
  ST_JOIN[_stJoin.kind].fields.forEach(([key])=>{ change[key]=$('#join-'+key).value; });
  if(!change.address.trim()){ $('#join-address').focus(); stStatus(change.kind==='mailbox'?'Type the email address first.':'Paste the address first.',true); return; }
  const mine=_stJoin={..._stJoin,error:'',busy:true}, since=mm.changes;
  stStatus(''); stFillNeeds();
  try{
    adoptSettings(await api('/api/accounts',change),since);
    if(_stJoin===mine){ mine.busy=false; stJoin(''); stStatus('Connected'); }
  }catch(e){ if(_stJoin===mine) _stJoin={...mine,error:e.message||'That didn\u2019t work. Try again.',busy:false}; }
  stRenderToolGroups();
}
async function stAccount(change){
  if(_stAccountAt) return;
  _stAccountAt=change.id; stStatus('');
  if(change.do!=='remove') stFillNeeds();  // the question before it gives the focus back to its button first
  const since=mm.changes;
  try{ adoptSettings(await api('/api/accounts',change),since); stStatus(change.do==='read'?'':change.do==='remove'?'Disconnected':'Saved'); }
  catch(e){ stStatus(e.message||'That didn\u2019t work. Try again.',true); }
  _stAccountAt=''; stRenderToolGroups();
}
// Chrome comes and goes while this page is open, and a server takes a while to start. The page says
// so by itself.
let _stChromeTimer=null;
function stWatchChrome(){
  const has=(state.settings||{}).connections||{}, rows=[...((has.mcp||{}).servers||[]),...(has.services||[])];
  const looks=(_stPane==='tools'&&stToolsOn('browser')||_stPane==='connections'&&rows.some(s=>/^(starting|waiting)$/.test(s.state)))&&!$('#settingsModal').classList.contains('hidden');
  clearTimeout(_stChromeTimer); _stChromeTimer=null;
  if(looks) _stChromeTimer=setTimeout(async()=>{
    try{ const now=await api('/api/connections'); if(state.settings) state.settings.connections=now; }catch(e){}
    stFillNeeds();
  },_stPane==='connections'?800:2000);
}
async function stGithub(token,btn){
  btn.disabled=true;
  const ok=await saveSetting({github_token:token}), has=((state.settings||{}).connections||{}).github||{};
  btn.disabled=false;
  if(ok) stStatus(!token?'Token removed':has.problem?'':'Token saved');
}
const ST_BOTH=['#stPane-tools','#stPane-connections'];
const stOn=(kind,act)=>ST_BOTH.forEach(pane=>$(pane).addEventListener(kind,act));
stOn('click',e=>{
  const btn=e.target.closest('button[data-do]'); if(!btn) return;
  const what=btn.dataset.do, has=((state.settings||{}).connections||{}).browser||{};
  const copy=(text,label)=>copyText(text).then(()=>flashBtn(btn,'Copied',label)).catch(()=>flashBtn(btn,'Failed',label));
  if(what==='copy-page') copy('chrome://extensions','Copy address');
  else if(what==='copy-extension') copy(has.folder,'Copy path');
  else if(what==='open-connections') stSelectPane('connections',{focus:true});
  else if(what==='service-connect'||what==='service-cancel') svChange(what.slice(8),btn.dataset.name);
  else if(what==='service-check'){ const one=((state.settings||{}).connections.services||[]).find(s=>s.id===btn.dataset.name); svChange('check',one.id,one.name); }
  else if(what==='service-disconnect') showConfirm(btn.dataset.name==='github'?'Cagentic forgets the key it uses for GitHub.':'Cagentic signs out there and forgets its key. What is in the service stays as it is.',
    ()=>svChange('disconnect',btn.dataset.name),{title:btn.getAttribute('aria-label')+'?',ok:'Disconnect'});
  else if(what==='server-sign-in') stServer({do:'sign-in',name:btn.dataset.name});
  else if(what==='github-remove') stGithub('',btn);
  else if(what==='github-save'){
    const box=$('#setGithubToken');
    if(!box.value.trim()){ box.focus(); stStatus('Paste the token first.',true); return; }
    stGithub(box.value.trim(),btn);
  }
  else if(what==='search-remove') stSearch({search_key:''},'Removed');
  else if(what==='search-save'){
    const box=$('#setSearchKey');
    if(!box.value.trim()){ box.focus(); stStatus(box.type==='text'?'Type the address first.':'Paste the key first.',true); return; }
    stSearch({search_key:box.value.trim()},'Saved');
  }
  else if(what==='server-check') stServer({do:'check',name:btn.dataset.name});
  else if(what==='server-add'){
    const box=$('#setServer');
    if(!box.value.trim()){ box.focus(); stStatus('Paste the block first.',true); return; }
    stServer({do:'add',text:box.value});
  }
  else if(what==='server-remove') showConfirm('Its settings are deleted, and the key in them too.',()=>stServer({do:'remove',name:btn.dataset.name}),{title:'Remove \u201c'+btn.dataset.name+'\u201d?',ok:'Remove server'});
  else if(what==='account-open') stJoin(btn.dataset.name);
  else if(what==='account-cancel') stJoin('');
  else if(what==='account-add') stJoinNow();
  else if(what==='account-read') stAccount({do:'read',kind:btn.dataset.kind,id:btn.dataset.name});
  else if(what==='account-password'){
    const box=$('#newPassword-'+btn.dataset.name);
    if(!box.value.trim()){ box.focus(); stStatus('Type the new password first.',true); return; }
    stAccount({do:'password',kind:btn.dataset.kind,id:btn.dataset.name,password:box.value});
  }
  else if(what==='account-remove'){
    const mail=btn.dataset.kind==='mailbox', name=btn.closest('.st-mem-row').querySelector('span').textContent;
    showConfirm(mail?'Its emails leave the inbox in Cagentic. The mailbox itself stays as it is.':'Its events leave Cagentic. The calendar itself stays as it is.',
      ()=>stAccount({do:'remove',kind:btn.dataset.kind,id:btn.dataset.name}),{title:'Disconnect \u201c'+name+'\u201d?',ok:'Disconnect'});
  }
});
stOn('change',e=>{
  if(e.target.id==='setSearch') stSearch({search_service:e.target.value},'Saved');
  if(e.target.dataset.do==='server-switch') stServer({do:'switch',name:e.target.dataset.name,on:e.target.checked});
});
stOn('keydown',e=>{
  if(e.key!=='Enter'||e.target.tagName!=='INPUT') return;
  const go=e.target.id==='setGithubToken'?$('[data-do="github-save"]'):e.target.id==='setSearchKey'?$('[data-do="search-save"]'):e.target.closest('.st-join')?$('[data-do="account-add"]'):/^newPassword-/.test(e.target.id)?e.target.nextElementSibling:null;
  if(go){ e.preventDefault(); go.click(); }
});
function stRenderKeys(){
  const mod=prefs.sendKey==='mod';
  const keys=[
    ['Send a message',mod?'Mod Enter':'Enter'],
    ['New line',mod?'Enter':'Shift Enter'],
    ['Stop the reply','Esc'],
    ['Search everything','Mod K'],
    ['Find in this chat','Mod F'],
    ['New chat','Mod Shift O'],
    ['Switch model','Mod Shift M'],
    ['Show or hide the sidebar','Mod B'],
    ['See the commands','/'],
    ['Edit your last message','\u2191'],
    ['Rename the chat','F2'],
    ['Copy the last reply','Mod Shift C'],
    ['Open settings','Mod ,'],
    ...(SR||(vc.status&&vc.status.installed)?[['Voice input','Ctrl M']]:[]),   // some windows have none
    ['Close a dialog or menu','Esc'],
  ];
  $('#stKeys').innerHTML=keys.map(([what,combo])=>'<div class="st-row"><div class="st-label"><span>'+esc(what)+'</span></div>'+keyCaps(combo)+'</div>').join('');
  // Not "the other combination": with Enter chosen, Ctrl Enter sends as well.
  $('#stSendHint').textContent=keyText(mod?'Enter':'Shift Enter')+' starts a new line.';
}
let _stAsked=0; // opened twice in a row, the answer to the first may be the last to come
function openSettings(pane,opts={}){
  if(!state.bootReady) return;
  let returnFocus=document.activeElement;
  if($('#headerMenu').contains(returnFocus)) returnFocus=$('#headerMenuBtn');
  if(!SIDEBAR_MEDIA.matches&&$('#sessionsPanel').contains(returnFocus)) returnFocus=$('#logsBtn');
  closeSessions(false,false);
  let remembered='general';
  try{ remembered=sessionStorage.getItem('cagentic_settings_pane')||'general'; }catch(e){}
  stFieldError($('#setGwPort'),'');  // the field shows the saved port again, so its complaint goes too
  _stTyped.clear(); _stRefused.clear(); tnForget();
  stStatus(''); stFill(); stRenderKeys(); populateVoiceSelect(); voiceStatus().catch(()=>{}); stDesktopFill(); stLoadMemory();
  stSelectPane(typeof pane==='string'?pane:remembered);
  if(typeof pane!=='string') stShowAll(true);
  openDialog('#settingsModal',$('#stBack').hidden?'.st-tab.active':'#stBack',returnFocus);
  // A link to one part of a pane ("Manage" on a memory chip) lands on it
  // rather than at the top of a long page.
  const target=opts&&opts.focus&&$(opts.focus), fold=target&&target.closest('details');
  if(fold) fold.open=true;
  if(target) requestAnimationFrame(()=>{
    const field=target.tagName==='INPUT'; // the box to paste a key into: ready to paste
    (field?target.closest('.st-provider,.st-row'):target).scrollIntoView({block:'start',behavior:motionOK()?'smooth':'auto'});
    if(field) target.focus({preventScroll:true});
  });
  // Providers and model counts change outside this page (a download finishing,
  // Ollama starting), so ask again rather than showing what boot saw.
  const since=mm.changes, at=_stNewest, asked=++_stAsked;
  api('/api/settings').then(s=>{ if(at===_stNewest&&asked===_stAsked){ adoptSettings(s,since); stFill(); } loadModelCatalog(); }).catch(()=>{});
}
function closeSettings(){
  // Instructions still inside their typing pause are saved rather than dropped, and ones that
  // could not be saved are tried again.
  if(_stPromptTimer||(_stPromptUnsaved!==null&&!_stSaving)){ clearTimeout(_stPromptTimer); _stPromptTimer=null; saveSetting({system_prompt:$('#setSysPrompt').value}); }
  closeDialog('#settingsModal');
}
function stDesktopFill(){
  const api_=IS_DESKTOP&&window.pywebview&&window.pywebview.api;
  const group=$('#stDesktopGeneral');
  if(!api_||!api_.autostart){ if(group) group.hidden=true; return; }
  api_.autostart().then(r=>{
    group.hidden=!(r&&r.supported);
    $('#setAutostart').checked=!!(r&&r.enabled);
  }).catch(()=>{ group.hidden=true; });
}

// -- wiring --
document.querySelectorAll('.st-tab').forEach(t=>{ t.onclick=()=>stSelectPane(t.dataset.pane); });
$('.st-tabs').addEventListener('keydown',e=>{
  const tabs=[...document.querySelectorAll('.st-tab:not([hidden])')], at=tabs.findIndex(t=>t.dataset.pane===_stPane);
  let next=-1;
  if(e.key==='ArrowDown'||e.key==='ArrowRight') next=(at+1)%tabs.length;
  else if(e.key==='ArrowUp'||e.key==='ArrowLeft') next=(at-1+tabs.length)%tabs.length;
  else if(e.key==='Home') next=0; else if(e.key==='End') next=tabs.length-1;
  if(next<0) return;
  e.preventDefault(); stSelectPane(tabs[next].dataset.pane,{focus:true});
});
// On a narrow window the sections are a strip to scroll, and a mouse wheel did nothing over it.
$('.st-tabs').addEventListener('scroll',e=>{
  const strip=e.target, left=strip.scrollLeft;
  strip.classList.toggle('scrolled',left>4); strip.classList.toggle('at-end',left+strip.clientWidth>strip.scrollWidth-4);
},{passive:true});
$('.st-tabs').addEventListener('wheel',e=>{
  const strip=e.currentTarget; if(e.deltaX||strip.scrollWidth<=strip.clientWidth) return;
  e.preventDefault(); strip.scrollLeft+=e.deltaY;
},{passive:false});
// Segmented controls and the theme tiles are radio groups: click or arrow keys.
function stPickRadio(group,value){
  stSetRadio(group,value);
  if(group.dataset.pref==='theme'){ applyTheme(value); stStatus('Saved'); }
  else if(group.dataset.pref){
    setPref(group.dataset.pref,value); stStatus('Saved');
    if(group.dataset.pref==='sendKey'){ stRenderKeys(); syncComposerState(); }
  }
  else if(group.dataset.setting) saveSetting({[group.dataset.setting]:value});
}
document.querySelectorAll('#settingsModal [role="radiogroup"]').forEach(group=>{
  group.addEventListener('click',e=>{
    const b=e.target.closest('[role="radio"]'); if(b&&group.contains(b)) stPickRadio(group,b.dataset.value);
  });
  group.addEventListener('keydown',e=>{
    const items=[...group.querySelectorAll('[role="radio"]')], at=items.indexOf(document.activeElement);
    if(at<0) return;
    let next=-1;
    if(e.key==='ArrowRight'||e.key==='ArrowDown') next=(at+1)%items.length;
    else if(e.key==='ArrowLeft'||e.key==='ArrowUp') next=(at-1+items.length)%items.length;
    if(next<0) return;
    e.preventDefault(); e.stopPropagation(); stPickRadio(group,items[next].dataset.value); items[next].focus();
  });
});
document.querySelectorAll('#settingsModal input[type="checkbox"][data-pref]').forEach(c=>{
  c.onchange=()=>{ setPref(c.dataset.pref,c.checked); stStatus('Saved'); };
});
document.querySelectorAll('#settingsModal input[type="checkbox"][data-setting]').forEach(c=>{
  c.onchange=()=>saveSetting({[c.dataset.setting]:c.checked});
});
$('#setYolo').onchange=e=>{
  const box=e.target;
  if(!box.checked){ setFree(false); return; }
  box.checked=false;  // until the question is answered
  showConfirm('Cagentic then '+freeReach()+' without a question, until you turn this off or quit Cagentic.'+
    (state.settings.commands_confined?'':' Commands can change any of your files.'),
    ()=>{ box.checked=true; setFree(true); },{title:'Let Cagentic act without asking?',ok:'Turn on',danger:false});
};
$('#freeBadge').onclick=()=>{ setFree(false); input.focus(); };
$('#stRemindersOn').onclick=async()=>{ if(await saveSetting({tool_groups:{reminders:true}})) $('#setProactive').focus(); }; // the button is gone
$('#setName').addEventListener('change',e=>saveSetting({user_name:e.target.value}));
$('#setModel').addEventListener('change',async e=>{
  // For new chats: the open one keeps the model it has, unless nothing was said in it yet.
  await saveSetting({default_model:e.target.value});
  // By hand, because filling the pane leaves the control in use alone.
  e.target.value=state.settings.default_model;
});
$('#setTemp').addEventListener('input',e=>{ $('#tempVal').textContent=(+e.target.value).toFixed(2); });
$('#setTemp').addEventListener('change',e=>saveSetting({temperature:parseFloat(e.target.value)}).then(stFillTemp));
$('#tempAuto').onclick=async()=>{ await saveSetting({temperature:null}); stFillTemp(); $('#setTemp').focus(); };
$('#setGwPort').addEventListener('change',e=>{
  if(!e.target.value&&!e.target.validity.badInput) e.target.value=e.target.placeholder;   // emptied: the usual one
  const port=parseInt(e.target.value,10);
  // Say it under the field and leave what was typed, so it can be corrected.
  // It used to appear in the dialog's header while the field silently reverted.
  if(!(port>=1&&port<=65535)){ stFieldError(e.target,'Enter a port number from 1 to 65535.'); return; }
  stFieldError(e.target,'');
  saveSetting({gateway_port:port});
});
// Custom instructions save themselves after a pause in typing, and on leaving the field.
let _stPromptTimer=null;
$('#setSysPrompt').addEventListener('input',e=>{
  stPromptCount(); clearTimeout(_stPromptTimer);
  _stPromptTimer=setTimeout(()=>{ _stPromptTimer=null; saveSetting({system_prompt:e.target.value}); },900);
});
$('#setSysPrompt').addEventListener('blur',e=>{
  if(!_stPromptTimer) return;
  clearTimeout(_stPromptTimer); _stPromptTimer=null; saveSetting({system_prompt:e.target.value});
});
// A box saves itself when it is left. A window that was closed or reloaded with the cursor still in
// one took what was typed there with it: a name, the last sentence of the instructions.
window.addEventListener('pagehide',()=>{ _leaving=true; document.activeElement?.blur(); });
window.addEventListener('pageshow',()=>{ _leaving=false; });
$('#stProviders').addEventListener('click',async e=>{
  const btn=e.target.closest('button[data-act]'); if(!btn||e.detail>1) return; // the rest of a double click finds an empty box
  const card=btn.closest('.st-provider'), provider=card.dataset.provider, act=btn.dataset.act;
  const key=card.querySelector('input[type="password"]'), base=provider==='openai'?$('#setOpenaiBase'):null;
  const now=()=>(state.settings.providers||{})[provider]||{};
  if(act==='check'){
    const p=((state.settings||{}).providers||{})[provider]||{};
    if(p.status==='no_credit'&&BILLING[p.name]) openSite(BILLING[p.name]); else stCheckProvider(provider);
    return;
  }
  let patch=null;
  if(act==='save-host') patch={ollama_host:$('#setOllamaHost').value.trim()};
  else if(act==='save-base') patch={openai_base_url:base.value.trim()};
  else if(act==='save-key'){
    if(!key.value.trim()){ key.focus(); stStatus('Paste the key first.',true); return; }
    patch={[provider+'_api_key']:key.value.trim()};
  } else if(act==='remove-key') patch={[provider+'_api_key']:''};
  if(!patch) return;
  // A service of its own has an address and a key. Saved one after the other, the new key went to the
  // old address first, or the old key to the new one: to another company, either way.
  if(act==='save-base'&&key.value.trim()) patch.openai_api_key=key.value.trim();
  if(act==='save-key'&&base&&base.value.trim()!==(now().base_url||'')) patch.openai_base_url=base.value.trim();
  const asks=act!=='remove-key', from=document.activeElement, address=provider==='ollama'?$('#setOllamaHost'):base;
  // A service may take ten seconds to answer, and what is typed by then is newer than what was sent.
  // The end of the save put the old address back into the middle of the new one, cleared the right key
  // away with the wrong one, and sent the keyboard here from another row's box.
  const sent=new Map([key,address].filter(Boolean).map(box=>[box,box.value])), same=box=>box.value===sent.get(box);
  const before=_stSent.get(provider);
  if(asks&&before&&_stChecking.has(provider)&&[...before].every(([box,value])=>box.value===value)) return; // it is on its way
  _stSent.set(provider,sent);
  btn.disabled=!asks; _stRefused.delete(provider); if(asks){ _stChecking.add(provider); stRenderProviders(); }
  const ok=await saveSetting(patch,text=>/^That address/.test(text)&&(_stSent.get(provider)!==sent||!!_stRefused.set(provider,text)));
  if(ok&&asks&&address&&same(address)) _stTyped.delete(address.id);
  // Whether anything answers there. It was "Saved", and "Not running" until the next look, up to 20 s later.
  if(ok&&act==='save-host') await memPoll();
  btn.disabled=false;
  if(_stSent.get(provider)!==sent) return;  // a newer one is on its way, and says how it ended
  _stSent.delete(provider); _stChecking.delete(provider);
  const elsewhere=![from,btn,document.body].includes(document.activeElement)||![...sent.keys()].every(same);
  // Clear the field either way: a key is never left sitting in the page.
  if(key&&same(key)&&('openai_api_key' in patch||act==='save-key'||act==='remove-key')) key.value='';
  if(ok&&address&&same(address)&&(base||act==='save-host')) address.value=(base?now().base_url:now().host)||'';  // as it was understood
  stRenderProviders();
  if(_stRefused.has(provider)){ if(!elsewhere) address.focus(); return; }
  // A button that is switched off for a moment drops the keyboard, and the next Tab began at the top.
  if(from===btn&&document.activeElement===document.body) (btn.hidden?key:btn).focus();
  const works=now().models>0&&/^(works|listed)$/.test(now().status);
  if(ok&&base&&asks&&now().configured&&!works){ stStatus(''); if(!elsewhere&&now().status!=='empty') (now().problem_field==='address'?base:key).focus(); } // the line under it says what is wrong
  else if(ok) stStatus(act==='remove-key'?'Key removed':act==='save-key'?'Key saved':'Saved');
  // Somebody without a model came for this one's, so the next step is to choose it.
  if(ok&&base&&asks&&!elsewhere&&!state.settings.model&&works&&!$('#settingsModal').classList.contains('hidden')){
    await loadModelCatalog(); closeSettings();
    requestAnimationFrame(()=>toggleModelMenuSoon()); // after the closing window gave the focus back
  } else if(ok) loadModelCatalog();
});
$('#stProviders').addEventListener('input',e=>{
  _stTyped.add(e.target.id);
  if(_stRefused.delete(e.target.closest('.st-provider').dataset.provider)) stRenderProviders();
});
$('#stProviders').addEventListener('keydown',e=>{
  if(e.key!=='Enter'||e.target.tagName!=='INPUT') return;
  e.preventDefault();
  const row=e.target.closest('.st-inline'); const btn=row&&row.querySelector('button[data-act]'); if(btn) btn.click();
});
$('#stBrowseModels').onclick=()=>{ closeSettings(); openModels('recommended'); };
// Without a voice on the device nothing is spoken and nothing said so.
function stHasVoice(){
  if(!voices.length) loadVoices();
  const some=voices.length&&(state.voiceName||voices.some(v=>!isOnlineVoice(v)));
  if(!some) stStatus(voices.length?'This computer has only online voices. Choose one under Voice to use it.':'This device has no voices to read with.',true);
  return !!some;
}
$('#prefVoiceOut').onchange=()=>{ toggleVoiceOut(); if(!state.voiceOut||stHasVoice()) stStatus('Saved'); };
$('#setVoice').addEventListener('change',e=>{
  state.voiceName=e.target.value||'';
  keepLook('cagentic_voice',state.voiceName);
  stStatus('Saved');
});
$('#stVoiceTest').onclick=()=>stHasVoice()&&speak('This is how Cagentic sounds when it reads a reply aloud.');
$('#setAutostart').onchange=e=>{
  const api_=window.pywebview&&window.pywebview.api; if(!api_||!api_.set_autostart) return;
  api_.set_autostart(e.target.checked).then(r=>{ e.target.checked=!!(r&&r.enabled); stStatus('Saved'); })
    .catch(()=>stStatus('Couldn’t change that. Try again.',true));
};
$('#stWorkspaceCopy').onclick=e=>{
  const btn=e.currentTarget;
  copyText($('#stWorkspace').textContent||'').then(()=>flashBtn(btn,'Copied','Copy path')).catch(()=>flashBtn(btn,'Failed','Copy path'));
};
$('#stWorkspaceOpen').onclick=()=>{ const open=shellCall('open_workspace'); if(open) open(); };
$('#stWorkspaceChange').onclick=async e=>{
  const btn=e.currentTarget, pick=shellCall('choose_workspace'); if(!pick) return;
  btn.disabled=true;  // the system's own window is open until somebody chose or closed it
  try{
    const r=await pick()||{};
    if(r.workspace){ const since=mm.changes; adoptSettings(await api('/api/settings'),since); stFill(); }
    if(r.error) stStatus(r.error,true); else if(r.workspace) stStatus('Saved');
  }catch(err){ stStatus('Couldn’t change the folder. Try again.',true); }
  btn.disabled=false; btn.focus();
};
$('#stOpenData').onclick=()=>{ const open=shellCall('open_data_folder'); if(open) open(); };
$('#stOpenLogs').onclick=()=>{ const open=shellCall('open_logs'); if(open) open(); };
// Pairing: a one-time code, shown with the time it has left.
function stPairStop(){
  clearInterval(_stPairTimer); _stPairTimer=null;
  $('#stPair').classList.add('hidden'); $('#stPairBtn').classList.remove('hidden');
}
$('#stPairBtn').onclick=async()=>{
  try{
    const r=await api('/api/pair/open',{});
    let left=+r.expires_in||120;
    $('#stPairCode').textContent=String(r.code||'').replace(/(\d{3})(\d{3})/,'$1 $2');
    $('#stPair').classList.remove('hidden'); $('#stPairBtn').classList.add('hidden');
    $('#stPairHint').textContent=r.tailscale?'Open '+r.address+' on the device and enter the code.':'On the device, choose "'+(r.name||'this computer')+'" and enter the code.';
    const before=new Set((_devices||[]).map(d=>d.id));
    const tick=()=>{
      if(left%2) stLoadDevices().then(()=>{   // it worked: say so here, too, and put the used code away
        const added=(_devices||[]).find(d=>!before.has(d.id));
        if(added&&_stPairTimer){ stPairStop(); stFill(); toast(added.name+' is paired'); }
      });
      if(left<=0){ stPairStop(); stFill(); return; }
      $('#stPairLeft').textContent='Expires in '+Math.floor(left/60)+':'+String(left%60).padStart(2,'0'); left--;
    };
    clearInterval(_stPairTimer); tick(); _stPairTimer=setInterval(tick,1000);
  }catch(e){ stStatus(e.message||'Couldn’t start pairing. Try again.',true); }
};
$('#stPairCancel').onclick=async()=>{ try{ await api('/api/pair/cancel',{}); }catch(e){} stPairStop(); stFill(); };
// The desktop window asks where to put the file, so "Exported" came too early there, and was
// wrong when that was cancelled. The blob stays until that window can be long gone.
function stSaveFile(kind,data,done){
  const a=document.createElement('a'); a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));
  a.download='cagentic-'+kind+'-'+new Date().toISOString().slice(0,10)+'.json';
  document.body.appendChild(a); a.click(); a.remove(); setTimeout(()=>URL.revokeObjectURL(a.href),600000);
  stStatus(IS_DESKTOP?'Choose where to save the file':done);
}
$('#stExport').onclick=async()=>{
  const btn=$('#stExport'); btn.disabled=true;
  try{
    const data=await api('/api/chats/export'), n=(data.chats||[]).length;
    if(!n) stStatus('There are no chats to export.'); else stSaveFile('chats',data,'Exported '+n+' chat'+(n===1?'':'s'));
  }catch(e){ stStatus(e.message||'Couldn’t make the export. Try again.',true); }
  btn.disabled=false;
};
$('#stExportAll').onclick=async()=>{
  const btn=$('#stExportAll'); btn.disabled=true;
  try{ stSaveFile('everything',await api('/api/export/everything'),'Exported everything'); }
  catch(e){ stStatus(e.message||'Couldn’t make the export. Try again.',true); }
  btn.disabled=false;
};
$('#stEraseAll').onclick=()=>{
  showConfirm('Chats, projects, memories, skills, notes, tasks, goals, calendar, reminders, routines, inbox, paired devices and backups are deleted from this computer. Your settings and keys stay. This can\u2019t be undone.',async()=>{
    const btn=$('#stEraseAll'); btn.disabled=true; stStatus('Erasing\u2026');
    try{
      const r=await api('/api/data/erase',{confirm:true}), current=requireCurrent(r);
      state.chats=r.chats||[]; state.projects=r.projects||[];
      stLoadMemory(); stLoadDevices(); stLoadPlanned(); lookAtNotices();  // or they go on listing what was just erased
      clearDrafts(); hush(); setCurrent(current); renderSessions();
      stStatus((r.left_behind||[]).length?'Erased, but some files were in use: '+r.left_behind.join(', '):'All data erased');
    }catch(e){ stStatus(e.message||'Couldn’t erase the data. Try again.',true); }
    btn.disabled=false;
  },{title:'Erase all Cagentic data?',ok:'Erase everything'});
};
$('#stDeleteAll').onclick=()=>{
  const n=state.chats.length;
  if(!n){ stStatus('There are no chats to delete.'); return; }
  showConfirm('Every chat and the files you attached are deleted. Projects stay, and the daily backups keep a copy for up to 7 days.',async()=>{
    const btn=$('#stDeleteAll'); btn.disabled=true; stStatus('Deleting\u2026');
    try{
      const r=await api('/api/chats/delete-all',{confirm:true}), current=requireCurrent(r);
      state.chats=r.chats||[]; state.projects=r.projects||state.projects;
      clearDrafts(); hush(); setCurrent(current); renderSessions();
      stStatus('Deleted '+(r.removed||0)+' chat'+(r.removed===1?'':'s'));
    }catch(e){ stStatus(e.message||'Couldn’t delete the chats. Try again.',true); }
    btn.disabled=false;
  },{title:'Delete all '+n+' chat'+(n===1?'':'s')+'?',ok:'Delete all chats'});
};

// ---- TUNING (Settings > Tuning) -------------------------------------------------
// Every dial Ollama takes, plus how Cagentic manages the context. A control names its
// dial in data-tune and posts only that one; an empty box is "automatic" (null). What the
// model allows comes from /api/tuning, asked for when the pane opens rather than on every
// settings read, because it talks to Ollama.
let _tuneStatus=null, _tuneAsk=0, _tnMoving=false, _tnSizesFor='';
const TN_CTX=[4096,8192,16384,24576,32768,49152,65536,98304,131072,196608,262144,524288,1048576];
const TN_THINK=$('#tnThinkHint').textContent;
const tnK=n=>n%1024===0||n>=10240?Math.round(n/1024)+'K':n.toLocaleString(UI_LANG);
// The slider stops at what the model supports; the box beside it takes any number.
function tnStops(){
  const max=_tuneStatus&&_tuneStatus.limits&&_tuneStatus.limits.context;
  if(!max) return TN_CTX;
  const stops=TN_CTX.filter(n=>n<max); stops.push(max); return stops;
}
async function tnLoadStatus(){
  const ask=++_tuneAsk;
  let got=null;
  try{ got=await api('/api/tuning'); }catch(e){}
  if(ask!==_tuneAsk) return;  // a newer question is on its way
  _tuneStatus=got; tnFill(); stFoldNote();
}
// What an empty box means for this model. It was read as 0: "0K tokens", the slider at the far left,
// and a warning that so little leaves no room for the chat, on every new installation.
function tnAuto(){ return (_tuneStatus&&_tuneStatus.auto_context)||32768; }
// Whether the chosen model has a context length of its own, which nothing on this page changes.
function tnElsewhere(){ return !!(_tuneStatus&&_tuneStatus.local===false&&_tuneStatus.model); }
// The sizes Magnitude offers for the chosen model. It takes no others, and keeps one for each model.
function tnSizes(){ return isBig(state.settings.model)&&tnElsewhere()&&_tuneStatus.sizes||[]; }
let _tnBigMoving=false, _tnBigSaving=false;
async function tnSetBig(tokens){
  const model=state.settings.model, range=$('#tnBigRange'), kept=document.activeElement===range;
  _tnBigSaving=true; range.disabled=true; stStatus('Saving…');
  try{
    const got=await api('/api/models/context',{model,tokens});
    if(state.settings.model===model){ ++_tuneAsk; _tuneStatus=got; }
    stStatus('Saved'); refreshContextMeter(); memPoll();
  }catch(e){ stStatus(e.message||'Couldn’t change the context length. Try again.',true); }
  _tnBigSaving=_tnBigMoving=false; range.disabled=false; tnFill();
  if(kept&&tnOpen()) range.focus({preventScroll:true});
}
function tnCtxHint(value){
  const el=$('#tnCtxHint'), max=_tuneStatus&&_tuneStatus.limits&&_tuneStatus.limits.context;
  let text='How much of the chat the model can see at once, in tokens. Longer uses more memory.'+(value?'':' Automatic is '+tnK(tnAuto())+'.')+(max?' This model supports up to '+tnK(max)+'.':''), warn=true;
  // What this computer has room for comes first: too much of it is a load that takes minutes and fails.
  const room=(_tuneStatus&&_tuneStatus.longest)||{}, asked=Math.min(value||tnAuto(),max||Infinity);
  if(tnSizes().length>1){
    const at=_tnBigMoving?tnSizes()[+$('#tnBigRange').value]:_tuneStatus.context;
    text='How much of the chat this model can see at once, in tokens. Longer uses more memory. A change loads the model again with your next message, which can take a few minutes.'; warn=false;
    // Measured with a 35B model on a 16 GB card: at 768K half as fast as at 128K, and 15 s to the first word.
    if(at>_tuneStatus.usual){ text='With more than '+tnK(_tuneStatus.usual)+', this model can get a lot slower.'; warn=true; }
  } else if(tnElsewhere()){
    // The number saved for Ollama is told apart from this model's, or it is taken for it.
    const spec=state.settings.model, who=isBig(spec)?'Magnitude':atHome(spec)?providerName(spec):'';
    text=(who?'Set by '+who+' for this model.'+(isBig(spec)&&!tnSizes().length?' Load it to change this.':''):'What this model can read at once, in tokens.')+
      ' For models that run with Ollama you have '+(!value?'automatic':value%1024?value.toLocaleString(UI_LANG):tnK(value))+'.'; warn=false;
  }
  else if(room.slow===0) text='This model needs more memory than this computer has, however short the context.';
  else if(room.slow&&asked>room.slow) text='This computer has room for about '+tnK(room.slow)+' with this model. With more it probably won\u2019t load.';
  // Below 8K there is no room for a chat, so that is no advice.
  else if(room.good>=8192&&asked>room.good) text='On this computer, this model runs well with up to about '+tnK(room.good)+'. With more, its replies are slow.';
  else if(max&&value>max) text='This model only supports up to '+tnK(max)+'. Anything past that is lost.';
  else if(max&&max<16384&&!(value&&value<max)) text='This model supports no more than '+tnK(max)+'. Cagentic\u2019s own instructions and tools take much of that, so long chats don\u2019t fit.';
  else if((value||tnAuto())<16384) text='Cagentic\u2019s own instructions and tools can take around 10K, so this leaves little room for the chat.';
  else warn=false;
  el.textContent=text; el.classList.toggle('pending',warn);
}
// The slider and the words under the label go with the number in the box while it is being typed. They
// kept describing the old one until the keyboard left it.
function tnPaintCtx(){
  const box=$('#tn-num_ctx'), typed=box===document.activeElement&&box.validity.valid, stops=tnStops(), range=$('#tnCtxRange');
  const length=typed?+box.value:state.settings.tuning.num_ctx, tokens=length||tnAuto(), at=stops.findIndex(n=>n>=tokens);
  range.max=stops.length-1;
  if(range!==document.activeElement&&!_tnMoving) range.value=at<0?stops.length-1:at;
  range.setAttribute('aria-valuetext',(length?'':'Automatic, ')+tnK(tokens)+' tokens');
  // The slider stood at Ollama's 64K while the meter under the chat said 128K, and both were right.
  const own=tnElsewhere()&&_tuneStatus.context||0, sizes=tnSizes(), big=sizes.length>1;
  $('#tnCtxOwn').hidden=!!own; $('#tnCtxOther').hidden=!own||big; $('#tnCtxBig').hidden=!big;
  if(big&&!_tnBigMoving){
    const at=sizes.findIndex(n=>n>=own), slide=$('#tnBigRange');
    slide.max=sizes.length-1; slide.value=at<0?sizes.length-1:at;
    slide.setAttribute('aria-valuetext',ctxTokens(own,own)+' tokens'); $('#tnBigVal').textContent=ctxTokens(own,own);
  }
  $('#tnCtxOther').textContent=own?ctxTokens(own,own)+' tokens':'';
  if(!_tnMoving) tnCtxHint(length);
}
// How much memory Ollama keeps the context in. Ollama reads that when it starts, so a change restarts
// it, after a yes. What it frees differs tenfold between models, so the number is the chosen one's.
let _tnKeeping=false;
function tnPaintKeep(){
  const el=$('#tnKeep'), hint=$('#tnKeepHint'), told=_tuneStatus&&_tuneStatus.context_memory, kind=told?told.kind:'';
  if(![...el.options].some(o=>o.value===kind)) el.add(new Option(kind,kind));
  el.value=kind; el.disabled=_tnKeeping||!told||!!told.why_not;
  if(_tnKeeping){ hint.textContent='Ollama is restarting\u2026'; return; }
  let text='Keeps what a model has read of the chat in less memory, for every model that runs with Ollama. About half rarely changes the answers, a quarter can.';
  const limits=(_tuneStatus&&_tuneStatus.limits)||{}, cost=limits.context_cost;
  if(cost){
    const tokens=Math.min(state.settings.tuning.num_ctx||tnAuto(),limits.context||Infinity), full=cost.token*tokens+cost.fixed;
    const share=told.shares[kind], frees=full*(1-(share||told.shares.q8_0));
    text+=' With this model and '+tnK(tokens)+' of context, '+(share?'it frees':'half frees')+' about '+(frees<1e8?'0.1':(frees/1e9).toFixed(1))+' GB.';
  }
  hint.textContent=text+' '+(told&&told.why_not||'Ollama restarts for a change.');
}
async function tnKeep(kind){
  _tnKeeping=true; tnPaintKeep(); stStatus('Saving\u2026');
  try{
    const got=await api('/api/ollama/context-memory',{kind});
    ++_tuneAsk; _tuneStatus=got; stStatus(got.problem||'Saved',!!got.problem); memPoll();
  }catch(e){ stStatus(e.message||'Couldn\u2019t change the context memory. Try again.',true); }
  _tnKeeping=false; tnFill(); stFoldNote();
}
$('#tnKeep').addEventListener('change',e=>{
  const kind=e.target.value; tnPaintKeep();  // as it is, until somebody has said yes
  showConfirm('Ollama restarts for this. Its models leave the memory, and another program that is using one is cut off.',
    ()=>tnKeep(kind),{title:'Restart Ollama?',ok:'Restart Ollama',danger:false});
});
function tnFill(){
  const t=(state.settings&&state.settings.tuning)||null; if(!t) return;
  const active=document.activeElement, st=_tuneStatus, limits=(st&&st.limits)||{}, params=limits.parameters||{};
  document.querySelectorAll('#stPane-tuning [data-tune]').forEach(el=>{
    const name=el.dataset.tune; let v=t[name];
    if(el.type==='checkbox'){ el.checked=name==='think'?v!==false:!!v; return; }
    if(name==='num_predict'&&!(v>0)) v=null;
    if(el.tagName==='SELECT'){
      const s=v===null||v===undefined?'':String(v);
      // A value set by hand in the config file still shows as itself.
      if(![...el.options].some(o=>o.value===s)){ const o=document.createElement('option'); o.value=s; o.textContent=s||'Ollama\u2019s default'; el.appendChild(o); }
      el.value=s; return;
    }
    if(el.type==='number'){ el.placeholder=params[name]!==undefined?'Auto ('+params[name]+')':'Auto'; }
    // A refused number waits to be corrected, with the reason beside it. Both were gone with the next change.
    if(el.type==='number'&&(el===active||el.getAttribute('aria-invalid')||_tnMoving&&name==='num_ctx')) return;
    el.value=v===null||v===undefined?'':v;
  });
  $('#tnCompactVal').textContent=t.compact_at+'%';
  if($('#setTemp')!==active) stFillTemp();
  $('#tn-num_ctx').placeholder='Auto ('+tnK(tnAuto())+')';
  tnPaintCtx(); tnPaintKeep();
  $('#tnThinkHint').textContent=limits.thinks==='never'?'For models that can reason. The one you have chosen answers right away, on or off.'
    :limits.thinks==='always'?'For models that can reason. The one you have chosen always thinks first, on or off.':TN_THINK;
  $('#tnLayersHint').textContent='0 runs the model on the processor only. Automatic fits as many as it can.'+(limits.layers?' This model has '+limits.layers+'.':'');
  tnPaintStatus();
}
// How the model in use is loaded, from the rows the header and the lists go by. /api/tuning was asked
// once, when the page opened: a model that was loaded, freed or chosen after that was still described
// as before, and nothing said that a new context length makes the next message load it again.
function tnPaintStatus(){
  const spec=state.settings.model, st=modelState(spec), row=st.row||{}, now=$('#tnLoaded');
  const cpu=mem.unified?0:row.cpu_percent||0, slow=st.kind==='loaded'&&!!memSlow(row), tuned=state.settings.tuning||{};
  const loaded=()=>!row.size?'Loaded.':'Loaded'+(row.context?' with '+tnK(row.context)+' context':'')+', using '+fmtSize(row.size)+
    // With `spilled` Cagentic has seen it in Ollama's log, and a shorter context that helps is in use
    // already (`_fits_now`). Otherwise it is for the person, but not where little room is left as it is.
    (slow?'. '+memWhy(row)+(row.spilled?(tuned.num_gpu==null&&tuned.num_batch!=null?' With “Batch size” on automatic, Cagentic finds one that fits.':'')
      :cpu<100&&(row.context||Infinity)>16384&&(tuned.num_gpu==null||row.reload)?' A shorter context leaves more room '+(mem.unified?'for it.':'on the card.'):''):mem.unified?' of memory.':', all of it on the graphics card.')+
    (row.context_asked&&!row.reload?' With '+tnK(row.context_asked)+' it would not fit there and get very slow, so Cagentic made the context shorter.':'')+
    (row.reload?' Your next message loads it again, with the settings you have now.':'');
  const text=st.kind==='none'?'No model is chosen yet.'
    :isBig(spec)?'Magnitude runs this one, and manages its memory itself.'
    :st.kind==='cloud'?(atHome(spec)?'This one runs at '+providerName(spec)+', which has settings of its own.':'This is a cloud model.')+' Only thinking, steps, how the chat is shortened and, if it takes one, temperature affect it.'
    :appGone()?'Cagentic isn\u2019t responding, so how it is loaded isn\u2019t known.'
    :!mem.known?(mem.ollama==='slow'?'Ollama isn\u2019t answering right now, so how it is loaded isn\u2019t known.':'Checking how it is loaded\u2026')
    :st.kind==='loaded'?loaded()
    :st.kind==='idle'?'Not loaded right now. Your next message loads it with these settings.'
    :(memDetail(row)||describeModel(spec).tip)+(st.kind==='loading'&&row.reload?' This load still has the settings from before. Your next message loads it again, with the ones you have now.':'');
  $('#tnModel').textContent=spec?modelTitle(spec):'Local model';
  // The rows that don’t count for this model say so themselves, once.
  const other=isBig(spec)||st.kind==='cloud';
  document.querySelectorAll('#stPane-tuning [data-runs]').forEach(el=>{ el.hidden=(el.dataset.runs==='other')!==other; });
  if(now.textContent!==text) now.textContent=text;
  now.classList.toggle('pending',slow&&!memFine(row));
}
function tnFieldOk(el){ stFieldError(el,''); if(el.dataset.tune==='num_ctx') el.setAttribute('aria-describedby','tnCtxHint'); }
function tnForget(){ document.querySelectorAll('#stPane-tuning [aria-invalid]').forEach(tnFieldOk); }
function tnOpen(){ return !$('#settingsModal').classList.contains('hidden')&&!$('#stPane-tuning').hidden; }
async function tnSave(name,value){
  const saved=await saveSetting({tuning:{[name]:value}});
  if(saved) memPoll();  // whether the model has to load again for it
  return saved;
}
document.querySelectorAll('#stPane-tuning [data-tune]').forEach(el=>{
  const name=el.dataset.tune;
  el.addEventListener('change',()=>{
    if(el.type==='checkbox') return tnSave(name,name==='think'&&el.checked?null:el.checked);
    if(el.tagName==='SELECT'){
      const v=el.value;
      return tnSave(name,v===''?null:v==='true'?true:v==='false'?false:/^-?\d+$/.test(v)?+v:v);
    }
    // A number box holding something that isn't a number reads as empty; badInput tells them apart.
    if(el.validity.badInput||(el.value!==''&&!el.validity.valid)){
      const lo=(+el.min).toLocaleString(UI_LANG), hi=+el.max, whole=el.step==='1'?'a whole number':'a number';
      stFieldError(el,'Enter '+whole+(hi>=1048576&&!(+el.value>hi)?', '+lo+' or more.':' from '+lo+' to '+hi.toLocaleString(UI_LANG)+'.'));
      return;
    }
    tnFieldOk(el);
    // Emptying a box goes back to the default: automatic, or Cagentic's own number.
    const fallback=(state.settings.tuning_defaults||{})[name];
    tnSave(name,el.value===''?(fallback===undefined?null:fallback):+el.value).then(()=>{ if(el.value==='') tnFill(); });
  });
});
// A number box changes by itself: the wheel over the one with the keyboard counts it up and down, and so
// do the arrow keys. Scrolling on made an empty “Longest reply” one token, and that was saved.
document.querySelectorAll('#settingsModal input[type=number]').forEach(el=>{
  // While it can't be written to, the wheel passes it by and the page scrolls.
  el.addEventListener('wheel',()=>{ if(el===document.activeElement&&!el.readOnly){ el.readOnly=true; setTimeout(()=>{ el.readOnly=false; }); } },{passive:true});
  if(!el.dataset.tune) return;
  el.addEventListener('keydown',e=>{ if(/^Arrow(Up|Down)$/.test(e.key)&&(el.value===''||el.step==='any')) e.preventDefault(); });
  // An English window drops a comma without a word: “0,1” was saved as 1.
  if(el.step==='any') el.addEventListener('beforeinput',e=>{
    if(!/^[^,]*,[^,]*$/.test(e.data||'')) return;
    e.preventDefault(); document.execCommand('insertText',false,e.data.trim().replace(',','.'));
  });
});
$('#tn-compact_at').addEventListener('input',e=>{ $('#tnCompactVal').textContent=e.target.value+'%'; });
// After a pause: on the way to 32768 there is 3276, which would warn that it is short.
$('#tn-num_ctx').addEventListener('input',()=>{ clearTimeout(tnPaintCtx.soon); tnPaintCtx.soon=setTimeout(tnPaintCtx,350); });
// While the slider is held, an answer to something else doesn't put the saved number back beside it.
for(const type of ['pointerup','change','blur']) $('#tnCtxRange').addEventListener(type,()=>{ _tnMoving=false; });
$('#tnCtxRange').addEventListener('input',e=>{ const n=tnStops()[+e.target.value]; _tnMoving=true; $('#tn-num_ctx').value=n; tnCtxHint(n); });
$('#tnCtxRange').addEventListener('change',e=>tnSave('num_ctx',tnStops()[+e.target.value]));
$('#tnBigRange').addEventListener('input',e=>{
  const n=tnSizes()[+e.target.value]; _tnBigMoving=true;
  $('#tnBigVal').textContent=ctxTokens(n,n); e.target.setAttribute('aria-valuetext',ctxTokens(n,n)+' tokens'); tnCtxHint();
});
$('#tnBigRange').addEventListener('change',e=>{ if(!_tnBigSaving) tnSetBig(tnSizes()[+e.target.value]); });
function tnKept(){ const told=_tuneStatus&&_tuneStatus.context_memory; return !!(told&&told.kind&&!told.why_not); }
$('#tnReset').onclick=()=>showConfirm('Everything on this page goes back to its original value, temperature included.'+(tnKept()?' Ollama restarts for the context memory.':''),
  async()=>{
    tnForget(); const kept=await saveSetting({tuning_reset:true}); memPoll();
    const usual=tnSizes().length>1&&_tuneStatus.usual;
    const full=kept&&tnKept();
    if(kept&&usual&&usual!==_tuneStatus.context) await tnSetBig(usual);
    if(full) tnKeep('');
  },{title:'Reset this page?',ok:'Reset'});
$('#tokenStats').onclick=toggleContextPanel;
$('#hmContext').onclick=e=>{ e.stopPropagation(); toggleContextPanel(); };
$('#ctxLength').onclick=()=>{ closeContextPanel(true); openSettingsAt('tuning',()=>$(isBig(state.settings.model)?'#tnBigRange':'#tn-num_ctx')); };
$('#ctxTools').onclick=()=>{ closeContextPanel(true); openSettings('tools'); };
document.addEventListener('click',e=>{ if(!e.target.closest('#ctxPanel,#tokenStats')) closeContextPanel(); });
$('#ctxPanel').addEventListener('focusout',e=>{ if(e.relatedTarget&&!e.relatedTarget.closest('#ctxPanel,#tokenStats')) closeContextPanel(); });

// ---- PAIRED DEVICES (Settings > Devices) ----------------------------------------
// Each paired device holds a key of its own, so one can be signed out without
// touching the others (paired_devices.py).
let _devices=null;
async function stLoadDevices(){
  try{ _devices=(await api('/api/devices')).devices||[]; }catch(e){ _devices=_devices||[]; }
  stRenderDevices();
}
function stRenderDevices(){
  const list=$('#stDevices'); if(!list) return;
  const all=_devices||[];
  $('#stDevicesRemoveAll').hidden=all.length<2;
  list.innerHTML=all.length?all.map(d=>
    '<div class="st-mem-row" data-id="'+esc(d.id)+'"><div class="st-mem-text"><span>'+esc(d.name)+'</span>'+
    '<small>Paired '+esc(d.paired_at?new Date(d.paired_at*1000).toLocaleDateString(UI_LANG,{year:'numeric',month:'short',day:'numeric'}):'')+'</small></div>'+
    '<div class="st-mem-acts"><button class="icon-btn" type="button" data-act="remove" aria-label="Remove '+esc(d.name)+'" title="Remove"><svg class="ico sm" aria-hidden="true"><use href="#i-trash"/></svg></button></div></div>'
  ).join(''):'<div class="st-mem-empty">No devices are paired with this computer.</div>';
}
$('#stDevices').addEventListener('click',e=>{
  const btn=e.target.closest('button[data-act="remove"]'), row=e.target.closest('.st-mem-row'); if(!btn||!row) return;
  const d=(_devices||[]).find(x=>x.id===row.dataset.id); if(!d) return;
  showConfirm('It is signed out at once and has to pair again with a new code to come back.',async()=>{
    try{ _devices=(await api('/api/devices/remove',{id:d.id})).devices||[]; toast('Device removed'); }
    catch(e){ toast(e.message||'Couldn’t remove that device. Try again.',true); }
    stRenderDevices();
    ($('#stDevices button')||$('#stTab-devices')).focus();  // the button that was used is gone
  },{title:'Remove “'+d.name+'”?',ok:'Remove device'});
});
$('#stDevicesRemoveAll').onclick=()=>{
  const n=(_devices||[]).length;
  showConfirm('Every paired device is signed out at once and has to pair again to come back.',async()=>{
    try{ _devices=(await api('/api/devices/remove',{all:true})).devices||[]; toast('All devices removed'); }
    catch(e){ toast(e.message||'Couldn’t remove the devices. Try again.',true); }
    stRenderDevices();
    ($('#stDevices button')||$('#stTab-devices')).focus();
  },{title:'Remove all '+n+' devices?',ok:'Remove all'});
};

// ---- REMINDERS AND ROUTINES (Settings > Notifications) ---------------------------
// Both are made in a chat, and could only be seen or stopped by asking for that in a chat too.
const planned={data:null,lost:null,timer:0,seq:0};
async function stLoadPlanned(body){
  clearTimeout(planned.timer); const seq=++planned.seq;
  try{
    const r=await api('/api/planned',body);
    if(seq===planned.seq){ planned.data=r; stRenderPlanned(); }
    if(r.said) toast(r.said);
  }catch(e){
    if(body) toast(e.message||'That didn\u2019t work. Try again.',true);
    else if(seq===planned.seq){ planned.lost=e; stRenderPlanned(); }
  }
  if(seq!==planned.seq) return;
  const busy=planned.data&&planned.data.routines.some(r=>r.running);
  planned.timer=setTimeout(()=>{ if(!$('#settingsModal').classList.contains('hidden')&&_stPane==='notifications') stLoadPlanned(); },busy?2000:20000);
}
function stToolsOn(name){ return ((state.settings||{}).tool_groups||[]).some(g=>g.name===name&&g.enabled); }
function stRenderPlanned(){
  const lists={reminder:$('#stReminders'),routine:$('#stRoutines')}, d=planned.data;
  const button=(act,label)=>'<button class="st-btn" type="button" data-act="'+act+'">'+label+'</button>';
  const icon=(act,name,label)=>'<button class="icon-btn" type="button" data-act="'+act+'" aria-label="'+esc(label)+'" title="'+act[0].toUpperCase()+act.slice(1)+'"><svg class="ico sm" aria-hidden="true"><use href="#i-'+name+'"/></svg></button>';
  const row=(x,text,acts)=>'<div class="st-mem-row" data-id="'+esc(x.id)+'"><div class="st-mem-text">'+text+'</div><div class="st-mem-acts">'+acts+'</div></div>';
  const rows={
    reminder:x=>row(x,'<span>'+esc(x.text)+'</span><small>'+esc(x.when)+'</small>',icon('done','check','Done: '+x.text)+icon('delete','trash','Delete: '+x.text)),
    routine:x=>row(x,'<span title="'+esc(x.task)+'">'+esc(x.name)+'</span><small>'+esc(x.when)+'</small><small'+(x.failed?' class="pending"':'')+'>'+esc(x.state)+'</small>'+
        '<span class="st-btn-row">'+(x.running?button('stop','Stop'):button('run','Run now'))+(x.chat?button('open','Open results'):'')+'</span>',
      '<label class="toggle"><input type="checkbox" data-act="toggle" aria-label="Run '+esc(x.name)+' by itself"'+(x.enabled?' checked':'')+' /><span></span></label>'+icon('delete','trash','Delete: '+x.name)),
  };
  const none={
    reminder:stToolsOn('reminders')?'No reminders. Ask for one in a chat, like \u201cremind me tomorrow at 9 to call the dentist\u201d.'
      :'No reminders. To let Cagentic set them, turn on \u201cReminders\u201d under Tools.',
    routine:stToolsOn('life')?'No routines. Ask for one in a chat, like \u201cevery weekday at 8, give me the news about space\u201d.'
      :'No routines. To let Cagentic make them, turn on \u201cCalendar and goals\u201d under Tools.',
  };
  for(const kind in lists){
    const items=d&&d[kind+'s'], list=lists[kind];
    const html=!items?stNotYet(planned.lost):items.map(rows[kind]).join('')||'<div class="st-mem-empty">'+none[kind]+'</div>';
    if(list._html===html) continue;  // the button under the pointer stays the same one
    const at=list.contains(document.activeElement)&&document.activeElement.dataset.act, id=at&&document.activeElement.closest('.st-mem-row').dataset.id;
    list._html=list.innerHTML=html;
    if(!at) continue;
    const same=[...list.querySelectorAll('.st-mem-row')].find(r=>r.dataset.id===id);
    ((same&&(same.querySelector('[data-act="'+at+'"]')||same.querySelector('button')))||list.querySelector('button')||$('#setProactive')).focus();
  }
}
for(const [box,kind] of [['#stReminders','reminder'],['#stRoutines','routine']]){
  $(box).addEventListener('change',e=>{
    const t=e.target.closest('[data-act="toggle"]'); if(!t) return;
    $(box)._html='';  // it stands where it was put, whatever comes back
    stLoadPlanned({kind,id:t.closest('.st-mem-row').dataset.id,action:t.checked?'on':'off'});
  });
  $(box).addEventListener('click',e=>{
    const b=e.target.closest('button[data-act]'); if(!b) return;
    const id=b.closest('.st-mem-row').dataset.id, act=b.dataset.act, x=planned.data[kind+'s'].find(i=>i.id===id);
    if(act==='open'){ closeSettings(); loadChat(x.chat); return; }
    const go=()=>stLoadPlanned({kind,id,action:act});
    if(act!=='delete') return go();
    showConfirm(kind==='reminder'?'It won\u2019t ring any more.':'It won\u2019t run any more. The chat with its results stays.',go,{title:'Delete \u201c'+(x.text||x.name)+'\u201d?'});
  });
}

// ---- MEMORY (Settings > Personalization) ---------------------------------------
// What Cagentic has learned about you, and the skills it wrote for itself. Each
// memory can be edited in place or forgotten; the list is fetched when Settings
// opens because chats add to it in the background.
let _memData=null, _memLost=null;
async function stLoadMemory(){
  try{ _memData=await api('/api/memory'); }catch(e){ _memLost=e; }
  stRenderMemory();
}
// A list that isn't there yet, and one that couldn't be read: that one said "Loading\u2026" for ever.
function stNotYet(lost){
  return '<div class="st-mem-empty">'+(lost?esc(lost.message)+' <button class="j-link" type="button" data-load-again>Try again</button>':'Loading\u2026')+'</div>';
}
$('#stBody').addEventListener('click',e=>{
  if(!e.target.closest('[data-load-again]')) return;
  $('.st-tab.active').focus();   // the button goes
  planned.lost=_memLost=null; stRenderPlanned(); stRenderMemory();
  stLoadPlanned(); stLoadMemory();
});
// What Cagentic noticed on its own is saved while nobody is there, so the first anyone knew of it
// was an answer that brought it up. It is said once, when somebody is back at the window.
const NOTICED_KEY='cagentic_noticed_seen';
let _noticedAsked=0;
async function tellNoticed(){
  if(document.hidden||state.busy||Date.now()-_noticedAsked<60000) return;
  _noticedAsked=Date.now();
  try{
    const d=await api('/api/memory'), seen=+localStorage.getItem(NOTICED_KEY)||0;
    const all=[...(d.memories||[]),...(d.skills||[])].filter(x=>x.source==='noticed');
    localStorage.setItem(NOTICED_KEY,String(Math.max(seen||Date.now()/1000,...all.map(x=>x.updated_at))));
    const news=seen?all.filter(x=>x.updated_at>seen):[]; if(!news.length) return;
    const one=news[0].text||'how to do “'+news[0].name+'”';
    toast(news.length>1?'Noticed '+news.length+' things in your chats':'Noticed in your chats: '+one,false,
      {label:'Look',run:()=>openSettings('personalization',{focus:news[0].text?'#stMemTitle':'#stSkillTitle'})});
  }catch(e){}
}
window.addEventListener('focus',tellNoticed); document.addEventListener('visibilitychange',tellNoticed); tellNoticed();
function stMemMeta(m){
  // "About you, You told it" stood under nearly every one. Only what is out of the ordinary is said.
  const parts=m.source==='noticed'?['Noticed in a chat']:[];
  if(m.folder) parts.push('Only in '+m.folder.split(/[\\/]/).filter(Boolean).pop());
  return parts.join(' · ');
}
function stRenderMemory(){
  const list=$('#stMemList'), skills=$('#stSkillList'); if(!list||!skills) return;
  const s=state.settings||{}, on=s.memory_enabled!==false;
  $('#setMemoryLearn').disabled=!on;
  if(!_memData){ list.innerHTML=skills.innerHTML=stNotYet(_memLost); return; }
  const all=_memData.memories||[], learned=_memData.skills||[];
  if(list.querySelector('.st-mem-row input')) return;  // don't wipe a memory being edited
  $('#stMemForgetAll').hidden=!all.length;
  $('#stMemTitle').textContent='What Cagentic remembers'+(all.length?' ('+all.length+')':'');
  // A filter once the list is longer than a glance; the box is kept across
  // redraws so forgetting one match doesn't throw away what you typed.
  const filt=$('#stMemFilter'), q=foldText(filt&&filt.value).trim();
  if(filt) filt.closest('.st-mem-filter').hidden=all.length<=6&&!q;
  const mems=q?all.filter(m=>foldText(m.text+' '+stMemMeta(m)).includes(q)):all;
  if(q&&!mems.length){ list.innerHTML='<div class="st-mem-empty">No memories match “'+esc(filt.value.trim())+'”.</div>'; }
  else list.innerHTML=mems.length?mems.map(m=>
    '<div class="st-mem-row" data-id="'+esc(m.id)+'"><div class="st-mem-text"><span dir="auto">'+esc(m.text)+'</span><small>'+esc(stMemMeta(m))+'</small></div>'+
    '<div class="st-mem-acts"><button class="icon-btn" type="button" data-act="edit" aria-label="Edit this memory" title="Edit"><svg class="ico sm" aria-hidden="true"><use href="#i-edit"/></svg></button>'+
    '<button class="icon-btn" type="button" data-act="forget" aria-label="Forget this memory" title="Forget"><svg class="ico sm" aria-hidden="true"><use href="#i-trash"/></svg></button></div></div>'
  ).join(''):'<div class="st-mem-empty">'+(on
    ?'Nothing yet. Tell Cagentic about yourself, or start a message with “remember”.'
    :'Memory is off. Turn it on above and Cagentic will remember what you tell it between chats.')+'</div>';
  const openSkill=skills.querySelector('.st-skill-steps:not([hidden])');
  const openName=openSkill&&openSkill.closest('.st-mem-row').dataset.skill;
  skills.innerHTML=learned.length?learned.map((k,i)=>
    '<div class="st-mem-row st-skill-row" data-skill="'+esc(k.name)+'"><div class="st-mem-text"><span><code>'+esc(k.name)+'</code></span><small>'+esc(k.description||'')+(k.updated?' · '+esc(k.updated):'')+'</small>'+
    (k.steps?'<button class="st-skill-toggle" type="button" data-act="steps" aria-expanded="false" aria-controls="stSkillSteps'+i+'"><svg class="ico sm" aria-hidden="true"><use href="#i-chevron-right"/></svg><span>Show steps</span></button>'+
      '<div class="st-skill-steps msg-body" dir="auto" id="stSkillSteps'+i+'" hidden></div>':'')+
    '</div><div class="st-mem-acts"><button class="icon-btn" type="button" data-act="remove" aria-label="Remove skill '+esc(k.name)+'" title="Remove"><svg class="ico sm" aria-hidden="true"><use href="#i-trash"/></svg></button></div></div>'
  ).join(''):'<div class="st-mem-empty">None yet. When Cagentic works out a job you\'re likely to ask for again, it writes the steps down here so next time goes faster.</div>';
  if(openName){ const r=skills.querySelector('.st-mem-row[data-skill="'+CSS.escape(openName)+'"]'); if(r) stSkillSteps(r,true); }
}
// The steps a skill holds, rendered like a reply, opened in place.
function stSkillSteps(row,open){
  const btn=row.querySelector('[data-act="steps"]'), box=row.querySelector('.st-skill-steps'); if(!btn||!box) return;
  const k=((_memData&&_memData.skills)||[]).find(x=>x.name===row.dataset.skill); if(!k) return;
  if(open&&!box.innerHTML) box.innerHTML=md(k.steps||'');
  box.hidden=!open; btn.setAttribute('aria-expanded',open?'true':'false');
  btn.querySelector('span').textContent=open?'Hide steps':'Show steps';
}
// Motion is off if the system asks for less of it *or* the in-app setting
// does; checking only the media query ignored Settings > Appearance.
function motionOK(){
  return !matchMedia('(prefers-reduced-motion: reduce)').matches&&document.documentElement.dataset.motion!=='reduce';
}
// Fade a row out before the list redraws, so a deletion reads as one.
function stMemLeave(row,then){
  if(!row||!motionOK()){ then(); return; }
  row.classList.add('leaving'); setTimeout(then,180);
}
function stMemEdit(row){
  const m=(_memData.memories||[]).find(x=>x.id===row.dataset.id); if(!m) return;
  const box=row.querySelector('.st-mem-text span');
  const input=document.createElement('input');
  input.className='st-input'; input.value=m.text; input.maxLength=400; input.setAttribute('aria-label','Memory text');
  box.replaceWith(input); input.focus(); input.select();
  let done=false;
  const finish=async save=>{
    if(done) return; done=true;
    const text=input.value.trim();
    if(save&&text&&text!==m.text){
      // Refused or not arrived: the box stays open with what was typed, Esc puts the old text back.
      try{ _memData=await api('/api/memory/update',{id:m.id,text}); toast('Memory updated'); }
      catch(e){ toast(e.message||'Couldn’t save that. Try again.',true); done=false; return; }
    }
    input.remove(); stRenderMemory();
    // Back to the row's own Edit button, not to the top of the dialog.
    const again=$('#stMemList .st-mem-row[data-id="'+CSS.escape(m.id)+'"] [data-act="edit"]');
    if(again) again.focus();
  };
  input.addEventListener('keydown',e=>{
    if(e.key==='Enter'){ e.preventDefault(); finish(true); }
    else if(e.key==='Escape'){ e.preventDefault(); e.stopPropagation(); finish(false); }
  });
  input.addEventListener('blur',()=>finish(true));
}
$('#stMemList').addEventListener('click',e=>{
  const btn=e.target.closest('button[data-act]'), row=e.target.closest('.st-mem-row'); if(!btn||!row) return;
  if(btn.dataset.act==='edit'){ stMemEdit(row); return; }
  // No confirmation, as in other assistants: one click forgets, and the
  // toast's Undo puts it back. Focus moves to the next row so the keyboard
  // doesn't fall to the top of the dialog.
  const m=(_memData.memories||[]).find(x=>x.id===row.dataset.id);
  const next=row.nextElementSibling||row.previousElementSibling;
  const nextId=next&&next.dataset.id;
  stMemLeave(row,async()=>{
    try{
      _memData=await api('/api/memory/forget',{id:row.dataset.id});
      toast('Memory forgotten',false,m&&{label:'Undo',run:async()=>{
        try{ _memData=await api('/api/memory/restore',{text:m.text,kind:m.kind,folder:m.folder,source:m.source}); toast('Memory restored'); }
        catch(e){ toast(e.message||'Couldn’t bring that back. Try again.',true); }
        stRenderMemory();
      }});
    }catch(e){ toast(e.message||'Couldn’t forget that. Try again.',true); }
    stRenderMemory();
    const f=nextId&&$('#stMemList .st-mem-row[data-id="'+CSS.escape(nextId)+'"] [data-act="forget"]');
    (f||$('#stMemTitle').closest('.st-section-head').querySelector('button:not([hidden])')||$('#setMemory')).focus();
  });
});
$('#stSkillList').addEventListener('click',e=>{
  const btn=e.target.closest('button[data-act]'), row=e.target.closest('.st-mem-row'); if(!btn||!row) return;
  if(btn.dataset.act==='steps'){ stSkillSteps(row,btn.getAttribute('aria-expanded')!=='true'); return; }
  const name=row.dataset.skill;
  showConfirm('Cagentic will stop using it.',()=>{
    stMemLeave(row,async()=>{
      try{
        _memData=await api('/api/skills/delete',{name});
        toast('Skill removed',false,{label:'Undo',run:async()=>{
          try{ _memData=await api('/api/skills/restore',{name}); toast('Skill restored'); }
          catch(e){ toast(e.message||'Couldn’t bring that back. Try again.',true); }
          stRenderMemory();
        }});
      }catch(e){ toast(e.message||'Couldn’t remove that skill. Try again.',true); }
      stRenderMemory();
      ($('#stSkillList button')||$('#setMemory')).focus();
    });
  },{title:'Remove the skill “'+name+'”?',ok:'Remove skill'});
});
$('#stMemFilter').addEventListener('input',stRenderMemory);
$('#stMemFilter').addEventListener('keydown',e=>{
  // Esc clears the filter first; a second Esc closes Settings as usual.
  if(e.key==='Escape'&&e.target.value){ e.preventDefault(); e.stopPropagation(); e.target.value=''; stRenderMemory(); }
});
$('#stMemForgetAll').onclick=()=>{
  const n=((_memData&&_memData.memories)||[]).length;
  showConfirm('Everything in this list is gone. Your name, your instructions and the skills Cagentic wrote are kept. This can\'t be undone.',async()=>{
    try{ _memData=await api('/api/memory/forget',{all:true}); toast('All memories forgotten'); }
    catch(e){ toast(e.message||'Couldn’t clear the memory. Try again.',true); }
    stRenderMemory();
    $('#setMemory').focus();
  },{title:'Forget all '+n+' memor'+(n===1?'y':'ies')+'?',ok:'Forget all'});
};

// ---- SEARCH -------------------------------------------------------------------
// "Search" in the sidebar and Ctrl/Cmd+K: one box that finds a chat, a project, a setting or
// a model, or runs an action. There were two, a box in the sidebar and this window, and they found
// different things. Names match instantly from what the page already holds; what was said is
// searched on the gateway after a short pause and added at the end, so nothing moves under the pointer.
const pal={items:[],at:0,timer:null,seq:0,looking:false,lost:false,go:false,settings:null};
// What people call it who don't know the name it has here: a section of Settings, or a row by the
// id its label is for. "font", "bigger" and "key" found nothing.
const SEARCH_WORDS={
  general:'preferences options', setName:'nickname me', lblSendKey:'enter return keyboard', prefStarters:'ideas examples start home',
  stFolderTitle:'workspace directory files path project', setAutostart:'startup boot launch login automatically background', setGwPort:'network address',
  appearance:'look design', lblTheme:'dark light night mode colours colors black white', lblTextSize:'font bigger smaller larger letters zoom',
  lblWidth:'wide narrow', lblDensity:'spacing compact tight', prefStats:'tokens speed time model', prefMotion:'animations',
  personalization:'about me tone personality', setSysPrompt:'system prompt language translate tone personality character rules', lblStyle:'tone short long length words answers',
  setMemory:'facts about me', stMemTitle:'memories facts about me forget delete', stSkillTitle:'delete',
  models:'ai provider cloud local chatgpt claude', setModel:'ai llm', lblEffort:'thinking reasoning', setStream:'typing live streaming', setOllamaHost:'server host url',
  setOpenaiKey:'password token secret chatgpt gpt login account', setOpenaiBase:'server host url endpoint', setAnthropicKey:'password token secret claude login account',
  tuning:'advanced speed slow performance memory', 'tn-num_ctx':'memory tokens window', tnKeep:'kv cache quantization q8_0 flash attention compress shrink', 'tn-think':'reasoning', setTemp:'creative random',
  'tn-keep_alive':'ram vram unload', 'tn-num_gpu':'gpu vram', 'tn-num_thread':'cpu cores', 'tn-read_timeout':'timeout wait', 'tn-num_predict':'tokens length',
  tools:'permissions abilities plugins', 'tg-web':'internet online search engine tavily brave searxng ollama key deep research', 'tg-reminders':'alarm schedule', setYolo:'permission ask confirm approve approval allow yolo', setWinSandbox:'sandbox',
  'tg-shell':'terminal shell bash powershell', 'tg-browser':'extension websites', 'tg-github':'token', 'tg-mcp':'connect connectors', 'tg-life':'events appointments email mail mailbox google outlook',
  voice:'speech speak talk sound audio microphone mic dictation', stVcTitle:'talk speak microphone hands free conversation call download', setChatVoice:'speaker man woman', prefVoiceOut:'speak talk sound voice', setVoice:'speaker language', lblRate:'faster slower voice', stVoiceTest:'voice test',
  notifications:'alerts alarm bell', setProactive:'calendar notifications alarm schedule', setDesktopNotifications:'alerts popups bell quiet mute reminders',
  devices:'phone mobile tablet network tailscale vpn remote', setTailscale:'phone tablet remote vpn away anywhere', setLan:'phone wifi wlan', stPairBtn:'phone tablet connect', stDevicesRemoveAll:'phone tablet remove',
  shortcuts:'keyboard keys hotkeys', data:'privacy backup files', stExport:'save download backup', stExportAll:'save download backup',
  stOpenData:'files where backup', stOpenLogs:'problem error debug', stDeleteAll:'clear remove history', stEraseAll:'delete clear remove reset wipe',
  about:'version update licence license help open source bug report feedback', 'cu-settings-text':'version upgrade',
};
// The sections and rows of Settings as they stand in the page, so that a new one is found without
// being listed anywhere. What is hidden here (a switch only Windows has) is left out.
function paletteSettings(){
  const list=[], shown=(el,pane)=>{ for(let n=el;n&&n!==pane;n=n.parentElement) if(getComputedStyle(n).display==='none') return false; return true; };
  stFill();
  for(const pane of document.querySelectorAll('.st-pane')){
    const key=pane.dataset.pane, section=ST_PANES[key], tab=$('#stTab-'+key), icon=tab.querySelector('use').getAttribute('href').slice(1);
    if(tab.hidden) continue;
    list.push({icon,label:section,words:SEARCH_WORDS[key],run:()=>openSettings(key)});
    for(const el of pane.querySelectorAll('h4, .st-block-label, .st-mini-label, .st-row > .st-label > :first-child')){
      const own=[...el.childNodes].filter(n=>n.nodeType===3).map(n=>n.data).join('').trim(), provider=el.closest('.st-provider');
      const row=el.closest('.st-row,.st-provider,.st-block')||el, id=el.htmlFor||el.id||(row.querySelector('button[id]')||{}).id||'';
      const label=id==='cu-settings-text'?'Updates':provider?provider.querySelector('strong').textContent+' '+own.replace(/^[A-Z](?=[a-z])/,c=>c.toLowerCase()):own;
      if(!label||label===section||key==='shortcuts'||!shown(row,pane)) continue;
      // What a tool is for says it in the words people look for: "Chrome", "repositories", "Slack".
      const hint=key==='tools'&&el.parentElement.querySelector('small');
      list.push({icon,label,hint:section,words:[SEARCH_WORDS[id],hint&&hint.textContent].filter(Boolean).join(' '),run:()=>openSettingsAt(key,()=>(id&&document.getElementById(id))||el)});
    }
  }
  return list.map(it=>({group:'Settings',...it}));
}
// Settings, at one row of them, lit up for a moment like a place in a chat.
function openSettingsAt(pane,find){
  openSettings(pane);
  const el=find(), row=el.closest('.st-row,.st-block,.st-provider')||el.closest('.st-section-head')||el, fold=row.closest('details');
  if(fold) fold.open=true;
  requestAnimationFrame(()=>{
    row.scrollIntoView({block:'center'});
    const field=el.matches('input,select,textarea')?el:row.querySelector('[aria-checked="true"]')||row.querySelector('input,select,textarea,button:not([hidden])');
    if(field) field.focus({preventScroll:true});
    lightUp(row);
  });
}
function lightUp(el){ el.classList.add('found'); setTimeout(()=>el.classList.remove('found'),2500); }
// `name` is what an action is about where its label begins with another word.
function paletteActions(){
  const chosen=document.documentElement.dataset.theme||'auto';
  const theme=chosen==='auto'?(THEME_MEDIA.matches?'dark':'light'):chosen;
  const here=state.chats.find(c=>c.id===state.currentId), filed=here&&state.projects.some(p=>p.id===here.project_id);
  const acts=[
    {icon:'i-plus',label:'New chat',keys:'Mod Shift O',words:'start conversation',run:()=>newChat()},
    // Once the palette has closed: closing hands focus back, and the menu's search box wants it.
    {icon:'i-cube',label:'Switch model',name:'model',keys:'Mod Shift M',words:'change ai llm',run:()=>toggleModelMenuSoon(60)},
    {icon:'i-settings',label:'Open settings',name:'settings',keys:'Mod ,',words:'preferences options',run:()=>openSettings()},
    {icon:'i-download',label:'Get models',words:'download install ai llm',run:()=>openModels('recommended')},
    {icon:'i-cube',label:'Installed models',words:'delete remove uninstall free disk space storage size',run:()=>openModels('installed')},
    {icon:'i-theme',label:'Switch to '+(theme==='dark'?'light':'dark')+' theme',name:'theme',words:'dark light night mode colours colors',run:()=>applyTheme(theme==='dark'?'light':'dark')},
    {icon:'i-sidebar',label:'Show or hide the sidebar',name:'sidebar',keys:'Mod B',words:'list panel',run:()=>toggleSessions()},
    {icon:'i-folder',label:'New project',words:'create folder',run:()=>showNewProjectModal()},
    ...($('#voiceBtn').hidden?[]:[{icon:'i-voice',label:vc.on?'End voice chat':'Start voice chat',words:'talk speak microphone hands free call conversation',run:()=>vc.on?voiceEnd():voiceStart()}]),
    {icon:'i-volume',label:(state.voiceOut?'Stop reading':'Read')+' replies aloud',words:'voice speak speech sound',run:()=>toggleVoiceOut()},
  ];
  if(here) acts.push(
    {icon:'i-search',label:'Find in this chat',keys:'Mod F',words:'search',run:()=>findOpen()},
    {icon:'i-edit',label:'Rename this chat',keys:'F2',words:'title name',run:()=>startNaming('chat',here.id,true)},
    {icon:'i-folder',label:filed?'Move this chat to another project':'Add this chat to a project',words:'folder',run:()=>showProjectPicker(here.id)},
    ...(filed?[{icon:'i-close',label:'Remove this chat from its project',words:'folder',run:()=>removeFromProject(here.id)}]:[]),
    {icon:'i-copy',label:'Copy this chat',words:'export text',run:()=>$('#hmCopy').click()},
    {icon:'i-trash',label:'Delete this chat',words:'remove',run:()=>confirmDeleteChat(here.id)});
  mmModels().filter(m=>canAnswer(m)||m.spec===state.settings.model).map(m=>m.spec).forEach(m=>{
    const chosen=m===state.settings.model;
    acts.push({icon:'i-cube',label:(chosen?'':'Use ')+modelTitle(m),name:modelTitle(m),hint:chosen?'Selected':'',group:'Models',run:()=>{ if(!chosen) switchModel(m); }});
  });
  return acts.map(a=>({group:'Actions',...a}));
}
// How well something answers what was typed: 0 it starts with it, 1 its words do, 2 it has it
// somewhere, 3 it is about it in other words. -1 is not at all. `close` forgives a slip.
function paletteRank(it,words,close){
  const flat=foldText(it.label).replace(/[^\p{L}\p{N}]+/gu,' '), also=foldText(it.words).split(' ');
  if(!close&&[it.label,it.name].some(n=>n&&foldText(n).startsWith(words.join(' ')))) return 0;
  let rank=1;
  for(const w of words){
    if((' '+flat).includes(' '+w)) continue;
    if(foldText(it.label).includes(w)) rank=Math.max(rank,2);
    else if(also.some(a=>a.startsWith(w))||(close&&w.length>3&&[...flat.split(' '),...also].some(a=>oneSlip(w,a)))) rank=3;
    else return -1;
  }
  return rank;
}
// Whether what was typed is this word with one letter wrong, missing, too many, or swapped with the
// next (sessions.one_slip does the same with what was said).
function oneSlip(typed,word){
  if(/[^\p{L}]/u.test(typed)) return false;
  const same=(rest,of)=>rest===of||(typed.length>5&&rest.length>2&&of.startsWith(rest));
  let i=0; while(i<typed.length&&i<word.length&&typed[i]===word[i]) i++;
  const a=typed.slice(i), b=word.slice(i);
  return same(a.slice(1),b.slice(1))||same(a,b.slice(1))||same(a.slice(1),b)||(a.length>1&&a[0]===b[1]&&a[1]===b[0]&&same(a.slice(2),b.slice(2)));
}
function paletteCompute(q,found){
  const needle=q.trim(), words=foldText(needle).split(/\s+/).filter(Boolean), projectNames=new Map(state.projects.map(p=>[p.id,p.name]));
  const row=c=>{
    // Its date is written when it is shown: for thousands of chats that took longer than all the rest.
    return {group:'Chats',icon:'i-chat',id:c.id,label:plainTitle(c.title),words:projectNames.get(c.project_id)||'',when:c.updated_at,run:()=>loadChat(c.id)};
  };
  const chats=[...state.chats].sort((a,b)=>(b.updated_at||0)-(a.updated_at||0)), actions=paletteActions();
  if(!needle){
    const [first,...rest]=actions;
    return [{...first,group:''},...chats.slice(0,6).map(c=>({...row(c),group:'Recent chats'})),...rest.slice(0,3)];
  }
  const all=[
    ...projectsInOrder().map(p=>{
      const n=chats.filter(c=>c.project_id===p.id).length;
      return {group:'Projects',icon:'i-folder',label:p.name,hint:n===1?'1 chat':(n||'No')+' chats',run:()=>showProject(p.id)};
    }),
    ...chats.map(row),...actions,
    // Where an action does the same, it is enough.
    ...(pal.settings||(pal.settings=paletteSettings())).filter(it=>!actions.some(a=>a.label===it.label)),
  ];
  const search=close=>all.map(it=>({...it,rank:paletteRank(it,words,close)})).filter(it=>it.rank>=0).sort((a,b)=>a.rank-b.rank);
  // What was meant, to be marked in it.
  const meant=it=>words.map(w=>foldText(it.label+' '+it.words).split(/[^\p{L}\p{N}]+/u).find(a=>a.startsWith(w)||oneSlip(w,a))||w).join(' ');
  let hits=search(false);
  const close=!hits.length&&found&&(found.close||!found.results.length);
  if(close) hits=search(true).map(it=>({...it,mark:meant(it)}));
  // What starts with what was typed comes first, an action before a chat: "new" and Enter used to
  // open an old one with "new" in its name.
  const groups=['Projects','Chats','Actions','Settings','Models'], best={}, many={Chats:40,Settings:8};
  hits.forEach(it=>{ best[it.group]=Math.min(best[it.group]??9,it.rank); });
  const at=g=>best[g]*10+(best[g]===0&&g==='Actions'?-1:groups.indexOf(g));
  const named=groups.filter(g=>g in best).sort((a,b)=>at(a)-at(b)).flatMap(g=>hits.filter(it=>it.group===g).slice(0,many[g]));
  const known=new Set(named.map(it=>it.id));
  const said=!found||(found.close&&!close)?[]:found.results.filter(r=>!known.has(r.id))
    .map(r=>({...row({...r,...chats.find(c=>c.id===r.id)}),group:'In messages',sub:plainWords(r.snippet),mark:r.words,run:()=>openFound(r.id,r.words)}));
  // Nothing has the word as it was typed. That is said, and not only shown.
  return [...named,...said].map(it=>close?{...it,group:'Close matches'}:it);
}
// A project is a place in the sidebar: there, open, with its chats in view.
function showProject(id){
  state._openProjectsRoot=true; state._openProjects.add(id);
  openSessions(); renderSessions();
  const head=[...document.querySelectorAll('#sessionList .sess-project')].find(n=>n.dataset.project===id); if(!head) return;
  head.nextElementSibling.scrollIntoView({block:'nearest'}); head.scrollIntoView({block:'nearest'});
  head.querySelector('.sg-disclosure').focus({preventScroll:true});
}
// The words that stand together in a text, the most of them that do.
function foundRun(text,words){
  for(let n=words.length;n>1;n--) for(let i=0;i+n<=words.length;i++) if(text.includes(words.slice(i,i+n).join(' '))) return words.slice(i,i+n);
  return words.filter(w=>text.includes(w)).sort((a,b)=>b.length-a.length).slice(0,1);
}
// How well a text answers a search: how many of the words it has, those nobody knows from the title
// first, then how many of them stand together. sessions._fit chooses the excerpt the same way.
function foundFit(text,words,known){
  const here=words.filter(w=>text.includes(w));
  return here.filter(w=>!known.includes(w)).length*1e4+here.length*100+foundRun(text,words).length;
}
// A chat opens at its end, and what was found is somewhere above it. It opens there instead: at the
// first message that has all the words, or else the one with most of them, with the paragraph lit
// up for a moment. The longest word used to decide: "garden week 12" went to week 1.
async function openFound(id,q){
  await loadChat(id);
  if(state.currentId!==id) return;
  const words=foldText(q).split(/\s+/).filter(Boolean), chat=state.chats.find(c=>c.id===id)||{};
  const known=foldText(chat.title+' '+(state.projects.find(p=>p.id===chat.project_id)||{}).name);
  const places=[...getThread().querySelectorAll('.user-message-text, .msg-row.assistant :is(p,li,pre,td,th,h1,h2,h3,h4,h5,h6,blockquote)')]
    .filter(el=>!el.closest('details,.msg-actions')).map(el=>({el,row:el.closest('.msg-row'),text:foldText(el.textContent).replace(/\s+/g,' ')}));
  const rows=new Map(); places.forEach(p=>rows.set(p.row,(rows.get(p.row)||'')+' '+p.text));
  let top=0, message=null, place=null;
  rows.forEach((text,row)=>{ const fit=foundFit(text,words,known); if(fit>top){ top=fit; message=row; } });
  top=0;
  // Of several that hold one another it is the innermost.
  for(const p of places) if(p.row===message){ const fit=foundFit(p.text,words,known); if(fit>top||(fit&&fit===top&&place.contains(p.el))){ top=fit; place=p.el; } }
  if(!place) return;
  if(place.classList.contains('folded')) place.parentElement.querySelector('.fold-btn')?.click();
  _stick=false; place.scrollIntoView({block:'center'}); _lastTop=log.scrollTop; syncJump();
  lightUp(place.closest('.bubble')||place);
  // Ctrl/Cmd+F goes on from here with what stands there.
  $('#findInput').value=foundRun(places.find(p=>p.el===place).text,words).join(' '); find.from=place;
}
function paletteRender(){
  const list=$('#paletteList'), q=$('#paletteInput').value;
  // It said "Nothing found" as well when the search itself had failed.
  const lost=pal.lost?'<div class="pal-empty" role="status">What was said in your chats couldn\u2019t be searched. Try again.</div>':'';
  if(!pal.items.length){
    list.innerHTML=lost||'<div class="pal-empty" role="status">'+(pal.looking?'Searching your messages\u2026':'Nothing found for “'+esc(q.trim())+'”')+'</div>';
    $('#paletteInput').removeAttribute('aria-activedescendant'); return;
  }
  pal.at=Math.max(0,Math.min(pal.at,pal.items.length-1));
  let group='', html='';
  pal.items.forEach((it,i)=>{
    if(it.group!==group){ group=it.group; html+='<div class="pal-group">'+esc(group)+'</div>'; }
    const hint=it.when?chatWhen(it.when):it.hint;
    html+='<button class="pal-item'+(i===pal.at?' active':'')+'" type="button" role="option" id="pal-'+i+'" aria-selected="'+(i===pal.at)+'" data-i="'+i+'">'+
      '<svg class="ico sm" aria-hidden="true"><use href="#'+it.icon+'"/></svg>'+
      '<span class="pal-text"><span class="pal-label" dir="auto">'+_highlightSnippet(it.label,it.mark||q.trim())+'</span>'+
      (it.sub?'<span class="pal-sub">'+_highlightSnippet(it.sub,it.mark||q.trim())+'</span>':'')+'</span>'+
      // The project a chat is in, which may be what was looked for.
      (it.keys?keyCaps(it.keys):hint?'<span class="pal-hint">'+(it.id&&it.words?_highlightSnippet(it.words,it.mark||q.trim())+' \u00b7 ':'')+esc(hint)+'</span>':'')+'</button>';
  });
  list.innerHTML=html+lost;
  $('#paletteInput').setAttribute('aria-activedescendant','pal-'+pal.at);
  const active=list.querySelector('.pal-item.active'); if(active) active.scrollIntoView({block:'nearest'});
}
function paletteUpdate(){
  const q=$('#paletteInput').value, seq=++pal.seq;
  clearTimeout(pal.timer);
  pal.go=pal.lost=false; pal.looking=q.trim().length>1;
  pal.items=paletteCompute(q); pal.at=0; paletteRender();
  if(!pal.looking) return;
  pal.timer=setTimeout(async()=>{
    let found={results:[]}, lost=false;
    try{ found=await api('/api/chats/search',{query:q.trim()}); }catch(e){ lost=true; }
    if(seq!==pal.seq) return;   // a newer keystroke already replaced this query
    pal.lost=lost;
    const top=$('#paletteList').scrollTop;
    pal.looking=false; pal.items=paletteCompute(q,found); paletteRender(); $('#paletteList').scrollTop=top;
    if(pal.go) paletteRun(0);   // Enter was pressed while it was still looking
  },220);
}
function openPalette(){
  if(!state.bootReady||!$('#paletteModal').classList.contains('hidden')) return;
  $('#paletteInput').value=''; pal.settings=null;
  openDialog('#paletteModal','#paletteInput');
  paletteUpdate();
}
$('#palClose').onclick=()=>closePalette();
function closePalette(){ clearTimeout(pal.timer); pal.seq++; closeDialog('#paletteModal'); }
function paletteRun(i){
  const it=pal.items[i]; if(!it) return;
  closePalette();
  // After the dialog has closed and handed focus back, so an action that opens
  // its own dialog (settings, the model browser) is not fighting that.
  setTimeout(()=>it.run(),0);
}
$('#paletteInput').addEventListener('input',paletteUpdate);
$('#paletteInput').addEventListener('keydown',e=>{
  if(e.key==='ArrowDown'||e.key==='ArrowUp'){
    e.preventDefault(); if(!pal.items.length) return;
    pal.at=(pal.at+(e.key==='ArrowDown'?1:-1)+pal.items.length)%pal.items.length; paletteRender();
  } else if(e.key==='Enter'){ e.preventDefault(); if(pal.items.length) paletteRun(pal.at); else pal.go=pal.looking; }
  else if(e.key==='Tab'){ e.preventDefault(); }
  else if(withMod(e)&&shortcutKey(e)==='k'){ e.preventDefault(); e.stopPropagation(); closePalette(); }
});
$('#paletteList').addEventListener('click',e=>{ const b=e.target.closest('.pal-item'); if(b) paletteRun(+b.dataset.i); });
$('#paletteList').addEventListener('mousemove',e=>{
  const b=e.target.closest('.pal-item'); if(!b||+b.dataset.i===pal.at) return;
  pal.at=+b.dataset.i;
  $('#paletteList').querySelectorAll('.pal-item').forEach(x=>{ const on=x===b; x.classList.toggle('active',on); x.setAttribute('aria-selected',on); });
});
$('#paletteModal').addEventListener('click',e=>{ if(e.target.id==='paletteModal') closePalette(); });
$('#sidebarSearchBtn').onclick=()=>openPalette();

// ---- FIND IN THIS CHAT --------------------------------------------------------
// Ctrl/Cmd+F with a chat open. Matches are marked with the CSS Custom Highlight API, which paints
// over the text and leaves the page as it is: nothing is wrapped in a tag, so a reply that is still
// being written, the colours of code and what a copy picks up are not touched. WebView2 has it, and
// WKWebView from Safari 17.2 on; an older web view gets a frame around the match one is at.
const FIND_SKIP='.msg-actions,.cb-head,summary,button,svg,input,textarea,.hidden,.sr-only,[hidden],[aria-hidden="true"]:not(.pn-rows)';
const FIND_BLOCKS='p,li,pre,td,th,h1,h2,h3,h4,h5,h6,blockquote,div,details';
const find={list:[],at:-1,text:null,opened:[],back:null,chat:null,timer:null,took:0,from:null};
const _findMarks=typeof Highlight==='function'&&window.CSS&&CSS.highlights;
function findIsOpen(){ return !$('#findBar').classList.contains('hidden'); }
// The chat as one folded string and where each piece of it stands, so that a match may run over a
// bold word or the coloured parts of a line of code. A new block starts a new line in it, which
// nothing typed into the field can match.
function findText(){
  const pieces=[]; let flat='', last=null;
  const walk=document.createTreeWalker(getThread(),NodeFilter.SHOW_ELEMENT|NodeFilter.SHOW_TEXT,{acceptNode:n=>
    n.nodeType===3||n.tagName==='BR'?NodeFilter.FILTER_ACCEPT:n.matches(FIND_SKIP)?NodeFilter.FILTER_REJECT:NodeFilter.FILTER_SKIP});
  for(let n;(n=walk.nextNode());){
    if(n.nodeType!==3){ flat+=' '; continue; }
    const block=n.parentElement.closest(FIND_BLOCKS);
    if(block!==last){ flat+='\n'; last=block; }
    const piece={node:n,at:flat.length,places:null};
    if(/^[\x00-\x7f]*$/.test(n.data)) flat+=n.data.toLowerCase().replace(/\s/g,' ');
    else{
      // Folding makes some letters longer and drops accents, so each one remembers where it was.
      let i=0; piece.places=[];
      for(const c of n.data){ const f=_foldChar(c); flat+=f; for(let k=0;k<f.length;k++) piece.places.push(i); i+=c.length; }
    }
    pieces.push(piece);
  }
  return {flat,pieces};
}
const _foldedChars=new Map();
function _foldChar(c){
  let f=_foldedChars.get(c);
  if(f===undefined) _foldedChars.set(c,f=foldText(c).replace(/\s/g,' '));
  return f;
}
function findMatches(query){
  const wanted=foldText(query).replace(/\s/g,' '), list=[];
  if(!wanted.trim()) return list;
  const {flat,pieces}=find.text||(find.text=findText());
  // The piece a place in the string belongs to; places only go up, so the search goes on from the last.
  let p=0;
  const piece=i=>{ while(p+1<pieces.length&&pieces[p+1].at<=i) p++; return pieces[p]; };
  for(let i=flat.indexOf(wanted);i>=0;i=flat.indexOf(wanted,i+wanted.length)){
    const a=piece(i), from=a.places?a.places[i-a.at]:i-a.at;
    const end=i+wanted.length, b=piece(end-1), k=end-b.at;
    const to=b.places&&k<b.places.length?b.places[k]:b.places?b.node.length:k;
    if(from!==undefined) list.push([a.node,Math.min(from,a.node.length),b.node,Math.min(to,b.node.length)]);
  }
  return list;
}
function findRange(m){ const r=document.createRange(); r.setStart(m[0],m[1]); r.setEnd(m[2],m[3]); return r; }
function findAfter(m,node,offset){
  if(m[0]===node) return m[1]>=offset;
  return !!(node.compareDocumentPosition(m[0])&Node.DOCUMENT_POSITION_FOLLOWING);
}
// Where to begin: at the first match on the screen or below it, as a browser does, else at the top.
function findStart(){
  const {top,bottom}=log.getBoundingClientRect(), from=find.from&&find.from.getBoundingClientRect();
  // Goes on from what the search over everything has just opened, while that is still in view.
  const there=from&&from.height&&from.bottom>top&&from.top<bottom?find.list.findIndex(m=>find.from.contains(m[0])):-1;
  find.from=null; if(there>=0) return there;
  const row=[...getThread().children].find(r=>r.getBoundingClientRect().bottom>top);
  if(!row) return 0;
  const at=find.list.findIndex(m=>{
    if(!row.contains(m[0])) return findAfter(m,row,0);
    const r=findRange(m).getBoundingClientRect(); return r.height>0&&r.bottom>top;
  });
  return Math.max(0,at);
}
// Looks again: what was typed changed, or the chat did (`keep`), and then the view stays where it is.
function findUpdate(keep=false){
  const now=find.list[find.at], was=find.at, began=performance.now();
  find.list=findMatches($('#findInput').value);
  if(!find.list.length) find.at=-1;
  else if(now&&now[0].isConnected){
    const at=find.list.findIndex(m=>findAfter(m,now[0],now[1]));
    find.at=at<0?(keep?find.list.length-1:0):at;
  }
  else find.at=keep&&was>=0?Math.min(was,find.list.length-1):findStart();
  if(_findMarks){
    const all=new Highlight(); find.list.forEach(m=>all.add(new StaticRange({startContainer:m[0],startOffset:m[1],endContainer:m[2],endOffset:m[3]})));
    CSS.highlights.set('find',all);
  }
  find.took=performance.now()-began;
  findShow(!keep);
}
function findGo(step){
  const n=find.list.length; if(!n) return;
  find.at=(find.at+step+n)%n; findShow(true);
}
function findShow(go){
  const n=find.list.length, m=find.list[find.at];
  $('#findCount').textContent=n?(find.at+1).toLocaleString()+' of '+n.toLocaleString():$('#findInput').value.trim()?'No matches':'';
  $('#findPrev').disabled=$('#findNext').disabled=!n;
  if(go) findUnfold(m&&m[0]);
  if(m&&go) findScroll(m);
  if(_findMarks){ const now=new Highlight(...(m?[findRange(m)]:[])); now.priority=1; CSS.highlights.set('find-now',now); }
  else findFrame(m);
}
// A match in the thoughts or in a long message opens them. Going on closes them again, or a walk
// through a chat would leave everything open behind it.
function findUnfold(node){
  find.opened=find.opened.filter(o=>(node&&o.box.contains(node))||(o.box.isConnected&&o.shut(),false));
  if(!node) return;
  for(let box=node.parentElement.closest('details:not([open])');box;box=box.parentElement.closest('details:not([open])')){
    const it=box; it.open=true; find.opened.push({box:it,shut:()=>{ it.open=false; }});
  }
  const long=node.parentElement.closest('.folded'), more=long&&long.parentElement.querySelector('.fold-btn');
  if(more){ more.click(); find.opened.push({box:long,shut:()=>{ if(!long.classList.contains('folded')) more.click(); }}); }
}
function findScroll(m){
  const range=findRange(m), view=log.getBoundingClientRect();
  // Sideways first: a long line of code and a wide table scroll in a box of their own.
  for(let n=m[0].parentElement;n&&n!==log;n=n.parentElement){
    if(n.scrollWidth<=n.clientWidth+1) continue;
    const r=range.getBoundingClientRect(), box=n.getBoundingClientRect();
    if(r.left<box.left||r.right>box.right) n.scrollLeft+=r.left-box.left-box.width/3;
  }
  const r=range.getBoundingClientRect();
  // Not under the bar at the top or the "Latest" button at the bottom.
  if(r.top<view.top+64||r.bottom>view.bottom-56) log.scrollTop+=r.top-view.top-view.height*.4;
  _stick=false; _lastTop=log.scrollTop; syncJump();
}
function findFrame(m){
  log.querySelector('.find-frames')?.remove();
  if(!m) return;
  // Inside the message, so that it moves along when the chat scrolls.
  const range=findRange(m), from=range.startContainer, row=(from.nodeType===1?from:from.parentElement)?.closest('.msg-row');
  if(!row) return;
  const box=document.createElement('div'); box.className='find-frames'; row.prepend(box);
  const at=box.getBoundingClientRect();
  for(const r of range.getClientRects()){
    const f=document.createElement('i'); f.style.cssText='left:'+(r.left-at.left-2)+'px;top:'+(r.top-at.top-1)+'px;width:'+(r.width+4)+'px;height:'+(r.height+2)+'px';
    box.append(f);
  }
}
// The chat changes while the bar is open: a reply is being written, or a message is sent.
const _findWatch=new MutationObserver(list=>{
  if(list.every(c=>c.target.closest?.('.find-frames')||[...c.addedNodes,...c.removedNodes].some(n=>n.className==='find-frames'))) return;
  if((find.chat&&find.chat!==state.currentId)||!getThread().querySelector('.msg-row')){ findClose(false); return; }
  find.text=null;
  // At once, or the marks in the line being written would blink. In a chat so long that looking
  // through it takes a while, only now and then.
  if(find.took<12) findUpdate(true);
  else if(!find.timer) find.timer=setTimeout(()=>{ find.timer=null; findUpdate(true); },300);
});
function findOpen(){
  const field=$('#findInput');
  if(!findIsOpen()){
    const was=document.activeElement;
    showEarlier();   // all of the chat is looked through
    find.back=was&&was!==document.body?was:null; find.chat=state.currentId; find.text=null; find.at=-1; find.list=[];
    // Room for the bar above the first message. Further down the text stays where it is.
    const before=log.scrollHeight;
    $('#findBar').classList.remove('hidden'); $('#centerStack').classList.add('finding');
    if(log.scrollTop>0) log.scrollTop+=log.scrollHeight-before;
    _findWatch.observe(log,{childList:true,subtree:true,characterData:true});
  }
  const picked=getSelection();
  if(!picked.isCollapsed&&log.contains(picked.anchorNode)&&picked.toString().trim().length<=80&&!picked.toString().trim().includes('\n')) field.value=picked.toString().trim();
  field.focus({preventScroll:true}); field.select(); findUpdate();
}
function findClose(focus=true){
  if(!findIsOpen()) return;
  _findWatch.disconnect(); clearTimeout(find.timer); find.timer=null;
  const before=log.scrollHeight, back=find.back;
  $('#findBar').classList.add('hidden'); $('#centerStack').classList.remove('finding');
  if(log.scrollTop>0) log.scrollTop+=log.scrollHeight-before;
  if(_findMarks){ CSS.highlights.delete('find'); CSS.highlights.delete('find-now'); } else findFrame(null);
  find.list=[]; find.at=-1; find.text=null; find.opened=[];
  if(gapBelow()<=END_SLACK) _stick=true;
  _lastTop=log.scrollTop; syncJump();
  if(focus) (back&&back.isConnected&&back.offsetParent?back:input).focus({preventScroll:true});
}
$('#findInput').addEventListener('input',()=>findUpdate());
$('#findBar').addEventListener('keydown',e=>{
  if(e.isComposing) return;
  if(e.key==='Escape'){ e.preventDefault(); e.stopPropagation(); findClose(); }
  else if(e.key==='Enter'&&e.target===$('#findInput')){ e.preventDefault(); findGo(e.shiftKey?-1:1); }
});
// The field keeps the cursor, so one can go on typing after a click.
$('#findBar').addEventListener('mousedown',e=>{ if(e.target!==$('#findInput')) e.preventDefault(); });
$('#findPrev').onclick=()=>findGo(-1);
$('#findNext').onclick=()=>findGo(1);
$('#findClose').onclick=()=>findClose();

// ---- SLASH COMMANDS -----------------------------------------------------------
// Typing "/" lists what the gateway accepts, so the commands are discoverable
// instead of something you had to read /help to learn. The list comes from the
// gateway's own catalogue (GATEWAY_COMMANDS), so it cannot drift from it.
const slash={items:[],at:0,on:false};
function slashClose(){ slash.items=[]; $('#slashMenu').classList.add('hidden'); input.removeAttribute('aria-activedescendant'); }
// The folder a chat works in has commands of its own, and they change with the chat.
async function slashRefresh(){
  try{ const d=await api('/api/commands'); state.commands=d.commands; }catch(e){ return; }
  if(document.activeElement===input) slashUpdate();
}
function slashUpdate(){
  const m=/^\/([\p{L}\p{N}_-]*)$/u.exec(input.value);
  if(!m||!(state.commands||[]).length){ slashClose(); return; }
  const typed=foldText(m[1]).replace(/_/g,'-');
  slash.items=state.commands.filter(c=>c.name.startsWith(typed));
  if(!slash.items.length){ slashClose(); return; }
  slash.at=Math.min(slash.at,slash.items.length-1);
  const menu=$('#slashMenu');
  menu.innerHTML=slash.items.map((c,i)=>'<button class="slash-item'+(i===slash.at?' active':'')+'" type="button" role="option" id="slash-'+i+'" aria-selected="'+(i===slash.at)+'" data-i="'+i+'">'+
    '<span class="slash-name">/'+esc(c.name)+(c.args?' <span class="slash-args">'+esc(c.args)+'</span>':'')+'</span>'+
    '<span class="slash-hint">'+esc(c.hint)+'</span></button>').join('');
  menu.classList.remove('hidden');
  input.setAttribute('aria-activedescendant','slash-'+slash.at);
  const active=menu.querySelector('.slash-item.active'); if(active) active.scrollIntoView({block:'nearest'});
}
function slashPick(i){
  const c=slash.items[i]; if(!c) return;
  // A command with arguments is completed and left for the rest to be typed;
  // one without is ready to send.
  input.value='/'+c.name+(c.args?' ':'');
  slashClose(); autoGrow(); syncComposerState(); input.focus();
}
input.addEventListener('input',()=>{
  slash.at=0; slashUpdate();
  const on=input.value.startsWith('/'); if(on&&!slash.on) slashRefresh(); slash.on=on;
});
input.addEventListener('blur',()=>setTimeout(()=>{ if(document.activeElement!==input) slashClose(); },120));
// Capture phase, so the menu takes Enter and the arrows before the composer's
// own handler treats Enter as "send".
input.addEventListener('keydown',e=>{
  if(!slash.items.length) return;
  if(e.key==='ArrowDown'||e.key==='ArrowUp'){
    e.preventDefault(); e.stopImmediatePropagation();
    slash.at=(slash.at+(e.key==='ArrowDown'?1:-1)+slash.items.length)%slash.items.length; slashUpdate();
  } else if(e.key==='Tab'||(e.key==='Enter'&&!e.shiftKey)){
    const c=slash.items[slash.at];
    // Enter on a fully typed command sends it, unless it can't do without the rest ("<key>").
    if(e.key==='Enter'&&c&&!/^</.test(c.args||'')&&input.value==='/'+c.name){ slashClose(); return; }
    e.preventDefault(); e.stopImmediatePropagation(); slashPick(slash.at);
  } else if(e.key==='Escape'){ e.preventDefault(); e.stopImmediatePropagation(); slashClose(); }
},true);
$('#slashMenu').addEventListener('mousedown',e=>{ const b=e.target.closest('.slash-item'); if(b){ e.preventDefault(); slashPick(+b.dataset.i); } });

// ---- MODEL BROWSER ----------------------------------------------------------
// LM Studio-style discovery inside the app: live Hugging Face search (GGUF
// only), the Ollama library, and what's installed. The gateway picks the engine
// that runs a model (Ollama, or Magnitude for one bigger than the graphics card)
// and downloads on its own threads, so this page only polls progress — closing the dialog, or the tab, doesn't stop a download.
const mb={
  tab:'recommended', rec:null, group:null, query:{hf:'',library:'',installed:''}, sort:'trending', order:'new', results:[], selected:null,
  // How each search tab was left (see mbKeep), the search its results answer, and what is folded out.
  kept:{}, shownFor:'', lent:{}, more:new Set(), lead:false,
  files:{}, installed:[], known:false, listError:'', ollamaUp:true, ollamaReason:'', askedAt:0, asleep:[], pulls:[], pollTimer:null,
  searchTimer:null, seq:0, listSeq:0, pullSeq:0, fileSeq:0, goTo:'', want:'', shape:null, loading:false, error:'', settling:new Set(), deleting:new Set(), moving:new Set(),
  unfolded:new Set(), // the installed models whose details are open
  said:[], pressed:new Map(), stoppedAt:0, // the gateway's list of downloads, and what was pressed since (see mbPress)
};
function mbCount(n){
  n=+n||0;
  if(n>=1e6) return (n/1e6).toFixed(n>=1e7?0:1).replace(/\.0$/,'')+'M';
  if(n>=1e3) return (n/1e3).toFixed(n>=1e4?0:1).replace(/\.0$/,'')+'K';
  return String(n);
}
// "3 days ago", in words: "1mo ago" and "7d ago" had to be deciphered.
function mbAgo(iso){
  const t=Date.parse(iso||''); if(!t) return '';
  const days=Math.floor((Date.now()-t)/864e5), of=(n,unit)=>n+' '+unit+(n===1?'':'s')+' ago';
  if(days<1) return 'today';
  if(days<2) return 'yesterday';
  if(days<31) return of(days,'day');
  return days<365?of(Math.floor(days/30.5),'month'):of(Math.floor(days/365),'year');
}
// One key per model. Ollama itself takes these spellings for the same one.
// Every row asks for it once per model there is, so each name is only taken apart once.
function mbKey(name){
  const seen=mbKey.seen||(mbKey.seen=new Map()); let key=seen.get(name);
  if(key===undefined) seen.set(name,key=(name||'').toLowerCase().replace(/^ollama:/,'').replace(/^huggingface\.co\//,'hf.co/').replace(/:latest$/,''));
  return key;
}
// Until the list of installed models has been answered once, the menu's names stand in for it:
// guessing "nothing" offered an installed model for download.
// Ollama being off uninstalls nothing either, so the names it last gave still count then.
function mbInstalledSet(){ return new Set((mb.known?[...mb.installed.flatMap(m=>[m.name,...m.shared||[]]),...mb.asleep]:state.settings.models||[]).map(mbKey)); }
// A file of Ollama's that Magnitude runs is one row, and goes by Ollama's names for it as well.
function mbInstalledRow(name){ const key=mbKey(name); return mb.installed.find(m=>mbKey(m.name)===key)||mb.installed.find(m=>(m.shared||[]).some(n=>mbKey(n)===key)); }
// The copy on this computer of the model that a search result stands for, whoever packed it and
// whichever engine has it: "qwen4:35b-a3b" from Ollama was offered as new under Hugging Face.
function mbMine(identity){
  const all=identity?mb.installed.filter(m=>m.identity===identity&&!m.remote):[];
  return all.find(m=>mbKey(m.name)===mbKey(state.settings.model))||all[0]||null;
}
function mbFrom(m){ return (m.shared||[]).length?modelParts(m.shared[0]).owner||'Ollama':m.source==='found'?'another app':modelParts(m.name).owner||(isBig(m.name)?'Magnitude':'Ollama'); }
// What to call a model when asking for it: the name it is installed by, if it is.
function mbOwnName(name){ return (mbInstalledRow(name)||{name}).name; }
function mbPull(name){ return mb.pulls.find(p=>mbKey(p.model)===mbKey(name)); }
// What a model can do, as words in the line under its name. ("Vision", "Tools" and "Reasoning" stood
// there as chips, three to a row, and said the same on nearly every one.)
function mbCaps(caps){
  const say={vision:'Sees pictures',tools:'Uses tools',thinking:'Thinks first',embedding:'For searching, not for chat',gated:'Has a licence to accept'};
  return (caps||[]).map(c=>say[c]||c);
}
function mbLine(parts){ return parts.filter(Boolean).map(esc).join(' \u00b7 '); }

// "Get models" begins with what runs here; the sidebar's Models goes back to where one was.
function openModels(tab,go){
  closeHeaderMenu(); closeModelMenu();
  // The row at the foot of the window says the same, with the same button.
  const said=$('#appToast'); if(said&&said._about==='download') said.onclick();
  if(!mbIsOpen()) mb.query.installed=''; // a filter from last time looked like missing models
  openDialog('#modelsModal','#mbSearch');
  // With the keyboard: a line ago the search box was still hidden if "For this PC" was open last.
  mbSelectTab(tab||mb.tab,{go});
  if(mb.tab==='recommended'||mb.tab==='images') requestAnimationFrame(()=>$('.mb-tab[aria-selected="true"]').focus());
  mbRefreshInstalled();
  mbPoll(); memPoll();
}
// Looks for a model by what is known of it: what somebody typed into the model menu or, when it is
// the *exact* name of one that isn't here any more, the page it came from with that build on top.
function findModel(text,exact){
  const big=/^magnitude:hf:([^/]+\/[^/]+)\/(.+)$/.exec(text);
  const name=big?'https://huggingface.co/'+big[1]+'/blob/main/'+big[2]:text.replace(/^ollama:/,'');
  const tab=/^(?:https:\/\/)?(?:hf\.co|huggingface\.co)\//.test(name)?'hf':'library';
  mb.query[tab]=name;
  if(mbIsOpen()) mbSelectTab(tab,{go:exact?'paste':''}); else openModels(tab,exact?'paste':'');
}
function closeModels(){ mbStopSearch(); closeDialog('#modelsModal'); }
// Nobody waits for it any more: another tab was opened, or the window closed.
function mbStopSearch(){ clearTimeout(mb.searchTimer); ++mb.seq; ++mb.fileSeq; apiStop('search'); apiStop('files'); }
// Each search tab comes back as it was left: what was found, what was open, how far down. A look at
// another tab, or closing the window, used to empty it.
function mbKeep(){
  if(mb.tab!=='hf'&&mb.tab!=='library') return;
  mb.kept[mb.tab]=mb.loading||mb.error||!mb.results.length?null:{results:mb.results,selected:mb.selected,group:mb.group,
    query:mb.shownFor,sort:mb.sort,later:mb.later,list:$('#mbList').scrollTop,detail:$('#mbDetail').scrollTop};
}
function mbSelectTab(tab,{focus=true,go=''}={}){
  // A search still in its pause belongs to the tab being left, which keeps the words in mb.query.
  // It ran on whatever tab was open by then: Installed listed the Ollama library as its own. So did
  // one that was already asked, when its answer came.
  mbKeep(); mbStopSearch();
  // One looks for a model in the other place next, and had to type its name again there. What was
  // typed in a tab stays its own; words that came along are only lent to it. A link leads to one place.
  const both=['hf','library'], typed=mb.query[mb.tab];
  if(!go&&tab!==mb.tab&&both.includes(tab)&&both.includes(mb.tab)&&!mbRead(typed).hub&&(!mb.query[tab]||mb.query[tab]===mb.lent[tab])) mb.query[tab]=mb.lent[tab]=typed;
  const kept=go?null:mb.kept[tab];
  mb.tab=tab; mb.selected=null; mb.group=null; mb.error=''; mb.loading=false;
  mb.results=[]; mb.goTo=go; // what was found belongs to the tab it was found in
  $('#modelsModal .mb-card').classList.remove('mb-show-detail');
  document.querySelectorAll('.mb-tab').forEach(b=>{
    const on=b.dataset.tab===tab; b.setAttribute('aria-selected',on?'true':'false'); b.tabIndex=on?0:-1;
    if(on) $('#mbPanel').setAttribute('aria-labelledby',b.id);
  });
  const search=$('#mbSearch');
  search.value=mb.query[tab]||''; $('#mbSearchClear').classList.toggle('hidden',!search.value);
  search.placeholder={hf:'Search Hugging Face, or paste a link',library:'Search the Ollama library, or paste a name',installed:'Filter your models'}[tab]||'';
  $('#mbSort').hidden=tab!=='hf'; $('#mbOrder').hidden=tab!=='installed';
  $('#modelsModal .mb-card').dataset.tab=tab;
  if(tab==='recommended') mbLoadRecommended();
  else if(tab==='images') picsShow();
  else if(kept&&kept.query===mb.query[tab]&&(tab==='library'||kept.sort===mb.sort)) mbBringBack(kept);
  else if(tab==='hf') mbSearchHf();
  else if(tab==='library'){ $('#mbList').innerHTML=mbSkeleton(7); mbSearchLibrary(); }
  else { mbShowInstalled(); mbRefreshInstalled(); memPoll(); }
  if(focus&&tab!=='recommended'&&tab!=='images') search.focus();
}
function mbBringBack(kept){
  ++mb.seq; mb.results=kept.results; mb.shownFor=kept.query;
  if(mb.tab==='hf'){ mbRenderHfList(); mbLabelLater(kept.later); } else mbShowLibrary();
  $('#mbDetail').innerHTML=mb.tab==='hf'?mbHfIntro():mbLibraryIntro();
  if(kept.selected&&mb.tab==='hf') mbOpenRepo(mbGroupRepos(kept.group).find(r=>r.id===kept.selected),kept.group);
  else if(kept.selected) mbOpenFamily(kept.results.find(m=>m.name===kept.selected));
  $('#mbList').scrollTop=kept.list; $('#mbDetail').scrollTop=kept.detail;
}
function mbSkeleton(n){
  return Array.from({length:n},()=>'<div class="mb-row mb-skel" aria-hidden="true"><span class="mb-skel-lines"><i></i><i></i></span></div>').join('');
}
// Grey boxes say that something is coming. After a few seconds of them people want to know from where.
function mbIfSlow(box){
  const first=box.querySelector('.mb-skel');
  setTimeout(()=>{ if(first&&first.isConnected) first.insertAdjacentHTML('beforebegin','<div class="mb-callout" role="status"><svg class="ico sm" aria-hidden="true"><use href="#i-info"/></svg><span>Hugging Face is slow to answer. Still waiting…</span></div>'); },3000);
}
// Lists here are drawn again while somebody is in them: a download moves on, a model is deleted. The
// buttons are thrown away with that, and the keyboard focus went with them, back to the top of the
// page. It stays on the same button of the same row now, or on that row's first one.
function mbDraw(box,html){
  const had=box.contains(document.activeElement)?document.activeElement:null, row=had&&had.closest('[data-row]');
  const at=row?[...row.querySelectorAll('button')].indexOf(had):-1;
  box.innerHTML=html;
  if(!row) return;
  const again=[...box.querySelectorAll('[data-row]')].find(r=>r.dataset.row===row.dataset.row);
  // A memory button is hidden until memPaint has given it its word, and what is hidden takes no focus.
  if(had.dataset.mem!==undefined) memPaint();
  const buttons=again?[...again.querySelectorAll('button')]:[], next=[buttons[at],...buttons].find(b=>b&&!b.classList.contains('hidden'));
  // A bar takes the place of the Download that was pressed. The row keeps the focus then, and Tab
  // goes on from there; without the row it is the search box, or the message box on the first screen.
  if(!next&&again&&again.tabIndex<0) again.tabIndex=-1; // a row that is a button can have it already
  const first=box.id==='firstModel', write=first&&had.matches('[data-pull]'); // see getFirst
  (!write&&(next||again)||$(first?'#input':mb.tab==='recommended'?'#mbTabRec':'#mbSearch')).focus({preventScroll:true});
}
function mbEmpty(title,body,action){
  return '<div class="mb-empty"><strong>'+esc(title)+'</strong><p>'+esc(body)+'</p>'+(action||'')+'</div>';
}
function mbWhy(e){ return (e&&e.message)||'Try again in a moment.'; }
// A request that failed is not an empty answer: say so, with the way to ask again under it.
function mbFail(box,title,why,again){
  box.innerHTML=mbEmpty(title,why,'<button class="mb-btn mb-retry" type="button"><svg class="ico sm" aria-hidden="true"><use href="#i-retry"/></svg>Try again</button>');
  box.querySelector('.mb-retry').onclick=again;
}

// -- For this PC --
// Whether this computer can run it, in the same words here and in the model menu. "Unknown" draws
// nothing: a label the machine can't back up would be a guess.
function mbFit(fit,note,big){
  const says=fitName(fit,big);
  return says?'<span class="mb-fit mb-fit-'+fit+'" title="'+esc(note||(FIT[fit]||[])[1]||'')+'"><i aria-hidden="true"></i>'+says+'</span>':'';
}
// What speaks against a search result before it is opened.
function mbAgainst(m){
  const no=m.cannot_chat?['Not for chat',m.cannot_chat]:m.fit==='none'?['No files',m.fit_note]:m.unsupported&&m.fit!=='no'?['Can’t run yet',m.unsupported]:null;
  return no?'<span class="mb-fit mb-fit-no" title="'+esc(no[1])+'"><i aria-hidden="true"></i>'+no[0]+'</span>':mbFit(m.fit,m.fit_note,m.big);
}
async function mbFetchRecommended(){
  try{ mb.rec=await api('/api/models/recommended'); mb.recError=false; }
  catch(e){ mb.recError=true; throw e; }
}
async function mbLoadRecommended(){
  const seq=++mb.seq;
  $('#mbList').innerHTML='';
  if(!mb.rec) $('#mbDetail').innerHTML='<div class="mb-rec-page">'+mbSkeleton(4)+'</div>';
  else mbRenderRecommended();
  try{ await mbFetchRecommended(); }
  catch(e){
    // Suggestions from a moment ago are still good. With none, an empty page read as a fact about
    // this computer ("its memory couldn’t be read").
    if(seq===mb.seq&&!mb.rec) mbFail($('#mbDetail'),'Suggestions couldn’t be loaded',mbWhy(e),mbLoadRecommended);
    return;
  }
  if(seq===mb.seq) mbRenderRecommended();
}
function mbRenderRecommended(){
  const box=$('#mbDetail'), r=mb.rec; if(!r||mb.tab!=='recommended') return;
  const hw=r.hardware||{}, picks=r.picks||[], facts=hw.facts||[];
  // The server’s own sentence, by the rule the labels go by. Put together here from one number, it
  // said "up to about 9 GB run well here" right above a mixture of experts of 36 GB that does.
  const lead=(hw.summary||'').replace(/'/g,'’')+'.'+(hw.known?'':' These run on almost any computer.');
  const role={best:hw.known?'Best for this computer':'A safe start',alt:'From another maker',fast:'Faster',code:'For writing code',vision:'For pictures',big:'Bigger and more capable'}, had=new Set();
  // The best one may be here already. It is no suggestion then, and without a word about it the
  // second best headed the page.
  const best=mbInstalledSet().has(mbKey(r.best_installed))?r.best_installed:'', mine=best&&mbInstalledRow(best);
  const cards=(best?'<div class="mb-pick lead" data-row="'+esc(best)+'"><div class="mb-pick-head"><span class="mb-eyebrow">'+role.best+'</span></div>'+
      '<h4 title="'+esc(best)+'">'+esc(modelTitle(best))+'</h4><p>You already have the model that suits this computer best.</p>'+
      '<div class="mb-pick-foot"><span class="mb-line">'+mbLine([mine&&mine.size?fmtSize(mine.size):'',(catalogRow(best)||{}).sees?'Sees pictures':''])+'</span>'+mbUseButton(best,true)+'</div></div>':'')+picks.map((p,i)=>{
    // Two cards under one heading left it open what tells them apart.
    const says=!had.has(p.role)?role[p.role]||'':p.role==='big'?'Another big one':'Another choice'; had.add(p.role);
    // For the others the heading has said it: "For writing code. Trained for writing and fixing code."
    const why=p.role==='best'||p.role==='big'||!p.desc?p.why:'';
    return '<div class="mb-pick'+(i||best?'':' lead')+'" data-row="'+esc(p.model)+'">'+
      '<div class="mb-pick-head"><span class="mb-eyebrow">'+esc(says)+'</span>'+mbFit(p.fit,p.fit_note,isBig(p.model))+'</div>'+
      '<h4 title="'+esc(p.model)+'">'+esc(modelTitle(p.model))+'</h4>'+
      '<p>'+esc([why,p.desc].filter(Boolean).join(' '))+'</p>'+
      '<div class="mb-pick-foot"><span class="mb-line">'+mbLine([p.size?'About '+fmtSize(p.size):'',...mbCaps((p.caps||[]).filter(c=>c==='vision'))])+'</span>'+
      mbActionButton(p.model,{primary:!i&&!best,fit:p.fit})+'</div></div>';
  }).join('');
  mbDraw(box,'<div class="mb-rec-page"><div class="mb-hw"><h3>'+(hw.known?'Recommended for this computer':'Models to start with')+'</h3><p>'+esc(lead)+'</p>'+
    (facts.length?'<p class="mb-line">'+mbLine(facts)+'</p>':'')+'</div>'+
    (cards?'<div class="mb-picks">'+cards+'</div>':hw.known
      ?mbEmpty('No model runs well here','ChatGPT and Claude run on their makers’ computers. You need a key of your own for them.','<button class="btn-primary" type="button" data-cloud>Use ChatGPT or Claude</button>')
      :mbEmpty('No suggestions right now','Look in the Ollama library or on Hugging Face instead.'))+
    '<p class="mb-footnote">Looking for something else? <button type="button" class="mb-linkbtn" data-goto="library">Browse the Ollama library</button> or <button type="button" class="mb-linkbtn" data-goto="hf">search Hugging Face</button>.'+
    (picks.some(p=>isBig(p.model))?' The bigger models run with <a class="mb-linkbtn" href="https://magnitude.dev" target="_blank" rel="noopener noreferrer">Magnitude</a>, which is free and open source.':'')+'</p></div>');
  mbBindActions(box);
  box.querySelectorAll('[data-goto]').forEach(b=>b.onclick=()=>mbSelectTab(b.dataset.goto));
  const cloud=box.querySelector('[data-cloud]');
  if(cloud) cloud.onclick=()=>{ closeModels(); openSettings('models',{focus:'#setOpenaiKey'}); };
}

// -- Hugging Face --
async function mbSearchHf(){
  // The words are noted now: by the time the answer comes, more may have been typed, and what was
  // found for "" was then kept as what "qwen" had found.
  const seq=++mb.seq, words=mb.query.hf, at=mbRead(words), sort=mb.sort; mb.loading=true; mb.error=''; mb.later=null;
  $('#mbList').innerHTML=mbSkeleton(7); mbIfSlow($('#mbList'));
  if(!mb.selected) $('#mbDetail').innerHTML=mbHfIntro();
  let later=null;
  const ask=async q=>{
    const again=()=>apiNewest('search','/api/models/hf/search?q='+encodeURIComponent(q)+'&sort='+encodeURIComponent(sort)), r=await again();
    later=r.asking?again:null; return r.results||[];
  };
  let exact=null, instead=false;
  try{
    let found=await ask(at.hub||at.words||(at.name||'').replace(/:/g,' '));
    exact=at.hub?mbFindRepo(found,at.hub):null;
    // Links mostly lead to the maker's own repository, which has the original weights and no GGUF
    // files. Other people's conversions carry the model's name, not the maker's.
    if(seq===mb.seq&&at.hub&&!exact&&mb.goTo){
      const others=await ask(at.hub.split('/')[1]);
      if(others.length){ found=others; instead=true; }
    }
    if(seq!==mb.seq) return;
    // The model that was asked for by name leads. "qwen3 8b" began with a vision model and somebody's
    // variant with 200 downloads, because both were trending more than Qwen3 8B itself.
    const plain=t=>t.toLowerCase().replace(/\b(?:instruct|it|chat|gguf)\b/g,'').split(/[^a-z0-9.]+/).filter(Boolean).join(' ');
    const asked=plain(words), named=m=>asked&&plain(mbRepoTitle(m))===asked;
    mb.results=[...found.filter(named),...found.filter(m=>!named(m))]; mb.shownFor=words;
  }catch(e){
    if(seq!==mb.seq) return;
    mb.results=[]; mb.error=mbWhy(e);
  }
  mb.loading=false; mbRenderHfList(); mbLabelLater(later);
  if(instead) $('#mbList').insertAdjacentHTML('afterbegin','<div class="mb-callout"><svg class="ico sm" aria-hidden="true"><use href="#i-search"/></svg><span>No GGUF files in '+esc(at.hub)+'. These come closest by name.</span></div>');
  if(mb.goTo&&!mb.error){ mb.goTo=''; if(exact) mbOpenRepo(exact.repo,exact.group,at.file); }
}
// Whether this Ollama can run a new kind of model is asked while the list is already there. The rows
// get their label when that is known, and nothing else in the list moves.
function mbLabelLater(ask,wait=700){
  const seq=mb.seq; mb.later=ask;
  if(ask) setTimeout(async()=>{
    if(seq!==mb.seq||!mbIsOpen()) return;
    const r=await ask().catch(()=>null); if(!r||seq!==mb.seq) return;
    const now=new Map((r.results||[]).flatMap(mbGroupRepos).map(m=>[m.id,m])); let news=false;
    for(const m of mb.results.flatMap(mbGroupRepos)){
      const is=now.get(m.id); if(!is||is.unsupported===m.unsupported&&is.fit===m.fit&&is.big===m.big) continue;
      Object.assign(m,{unsupported:is.unsupported,fit:is.fit,fit_note:is.fit_note,big:is.big}); news=true;
    }
    if(news) mbRenderHfList();
    mbLabelLater(r.asking&&wait<15000?ask:null,wait*2);
  },wait);
}
function mbShowFiles(repo){
  const info=mb.files[repo], box=$('#mbQuants'); if(!info||!box) return;
  const mine=mbMine((mb.group||{}).identity), isMine=q=>!!mine&&[mine.name,...mine.shared||[]].some(n=>mbKey(n)===mbKey(q.model));
  const rows=(info.quants||[]).map(q=>({model:q.model,name:q.label,size:q.size,fit:info.unsupported?'':q.fit,note:q.fit_note,
    hint:q.hint,wanted:mbIsWanted(q),best:q.model===info.recommended&&!info.unsupported,mine:isMine(q),cant:q.downloadable===false&&!mbInstalledSet().has(mbKey(q.model))}));
  if(mine&&!rows.some(r=>r.mine)) rows.push({model:mine.name,name:(modelParts(mine.name).owner&&modelParts(mine.name).build)||mine.name,size:mine.size,fit:mine.fit,note:mine.fit_note,mine:true,from:mbFrom(mine)});
  mbRenderChoices(box,rows,
    {warn:info.unsupported,why:info.unsupported?'':mbReasons(info.why),sizes:'Smaller files are quicker and less exact. Bigger ones answer more like the original.',
     none:'Nothing here can be downloaded: there is no complete GGUF file.'+(mbGroupRepos(mb.group).length>1?' Try the same model from others, below.':'')});
}
// What there is to download of one model. The choice made for this computer stands on top with the
// one solid button in view, and the rest is folded under it. It was a wall of 23 names like Q5_K_S,
// and the first one in sight was the worst. *rows* go from small to large.
function mbRenderChoices(box,rows,o){
  const can=rows.filter(r=>!r.cant), wanted=can.find(r=>r.wanted), mine=can.filter(r=>r.mine);
  // Nobody needs a second copy of a model that runs as well as this one would. Another size of the
  // library's is another model.
  const best=can.find(r=>r.best&&r.fit!=='no'&&(o.family||!mine.length||mine[0].fit!=='good'&&r.fit==='good'));
  const top=[wanted,...mine,best].filter((r,i,all)=>r&&all.indexOf(r)===i), rest=rows.filter(r=>!top.includes(r));
  const size=r=>r.size?(r.about?'about ':'')+fmtSize(r.size):'';
  const row=(r,lead)=>'<div class="mb-quant'+(lead?' lead':'')+'" data-row="'+esc(r.model)+'"><div class="mb-quant-text">'+
      (lead?'<span class="mb-eyebrow">'+(r===wanted?'The one you asked for':r.from?'You have it from '+esc(r.from):r.mine?'On this computer':r.fit==='slow'?'The smallest that keeps its quality':'Recommended for this computer')+'</span>':'')+
      '<span class="mb-quant-name"><code>'+esc(r.name)+'</code>'+(r.hint?'<span class="mb-quant-hint">'+esc(r.hint)+'</span>':'')+'</span></div>'+
      '<span class="mb-quant-fit">'+mbFit(r.fit,r.note,isBig(r.model))+'</span><span class="mb-quant-size">'+esc(size(r))+'</span>'+
      '<span class="mb-quant-action">'+(r.cant?'<span class="mb-state-pill" title="These files don’t add up to one model.">Incomplete</span>'
        :mbActionButton(r.model,{primary:lead&&r===top[0]&&(r===wanted||r.fit!=='slow'),fit:r.fit,blocked:!!o.warn,size:size(r),note:r.note}))+'</span></div>';
  const wordy=rows=>rows.some(r=>isBig(r.model)&&fitName(r.fit,true).includes('Magnitude'))?' is-wordy':'';
  const open=rest.length&&(!top.length||rest.length<=5||mb.more.has('sizes'));
  let html=o.warn?'<div class="mb-callout"><svg class="ico sm" aria-hidden="true"><use href="#i-warning"/></svg><span>'+esc(o.warn)+'</span></div>':'';
  if(!can.length) html+=mbEmpty('Nothing to download',o.none);
  else if(!top.length&&can.every(r=>r.fit==='no')) html+='<div class="mb-callout"><svg class="ico sm" aria-hidden="true"><use href="#i-warning"/></svg><span>'+(can.length>1?'All of these are too big for this computer. They':'This model is too big for this computer. It')+' would be very slow, or not start at all.</span></div>';
  else if(!top.length){
    const hard=can.find(r=>r.fit==='slow'&&isBig(r.model));
    if(hard&&hard.note) html+='<div class="mb-callout"><svg class="ico sm" aria-hidden="true"><use href="#i-info"/></svg><span>'+esc(hard.note)+'.</span></div>';
  }
  // Why the best there is isn't good was only in a tooltip.
  const slow=top.length&&top[0].fit==='slow'&&top[0].note;
  if(top.length) html+='<div class="mb-quants'+wordy(top)+'">'+top.map(r=>row(r,true)).join('')+'</div>'+(slow?'<p class="mb-footnote">'+esc(slow)+'.</p>':'');
  html+=o.why||'';
  // The labels name it, so it says once what that is, beside the first of them.
  const named=rows=>rows.some(r=>!r.cant&&isBig(r.model)&&r.fit!=='no'), whatItIs=o.why||o.warn?'':'<p class="mb-footnote"><a class="mb-linkbtn" href="https://magnitude.dev" target="_blank" rel="noopener noreferrer">Magnitude</a> is free and open source, and runs models that are bigger than the graphics card.</p>';
  if(named(top)) html+=whatItIs;
  if(rest.length&&can.length) html+=(top.length?'<button class="mb-fold" type="button" data-fold aria-expanded="'+!!open+'"><svg class="ico sm" aria-hidden="true"><use href="#i-chevron-right"/></svg>'+(rest.length===1?'One other size':rest.length+' other sizes')+'</button>':'')+
    '<div class="mb-others'+(open?'':' hidden')+'"><div class="mb-quants'+wordy(rest)+'">'+rest.map(r=>row(r,false)).join('')+'</div>'+(o.sizes&&rows.length>1?'<p class="mb-footnote">'+esc(o.sizes)+'</p>':'')+(named(rest)&&!named(top)?whatItIs:'')+'</div>';
  mbDraw(box,html);
  mbBindActions(box);
  const fold=box.querySelector('[data-fold]');
  if(fold) fold.onclick=()=>{
    const now=fold.getAttribute('aria-expanded')!=='true';
    fold.setAttribute('aria-expanded',now); fold.nextElementSibling.classList.toggle('hidden',!now); mb.more[now?'add':'delete']('sizes');
  };
  // Opened from the keyboard: Enter on a model, and Enter again downloads it.
  if(mb.lead){ mb.lead=false; box.querySelector('.mb-quant button')?.focus(); }
}
// One repository among search rows, each of which can stand for several.
function mbFindRepo(rows,id){
  for(const group of rows) for(const repo of [group,...(group.variants||[])]) if(repo.id.toLowerCase()===id.toLowerCase()) return {repo,group};
  return null;
}
function mbHfIntro(){
  return '<p class="mb-intro">Choose a model to see what it needs. Cagentic picks the file that suits this computer.</p>'+
    '<p class="mb-intro">Magnitude makes its own versions of some models, built to be quicker on a computer like yours. <button class="mb-linkbtn" type="button" data-magnitude>Show Magnitude’s versions</button></p>';
}
// -- Magnitude's own versions --
// They looked like any other upload in the list, and why one would take them stood nowhere. The
// reasons come with the files (`magnitude_builds.reasons`), so they are about this computer.
const MB_REASON_ICONS={fits:'cube',helper:'gauge',quality:'check'};
function mbReasons(why){
  if(!(why||[]).length) return '';
  return '<section class="mb-why"><h4 class="mb-section">Why Magnitude’s version</h4><ul>'+why.map(r=>
    '<li><svg class="ico" aria-hidden="true"><use href="#i-'+(MB_REASON_ICONS[r.kind]||'check')+'"/></svg><div><strong>'+esc(r.title)+'</strong><span>'+esc(r.text)+'</span></div></li>').join('')+'</ul></section>';
}
// The one of a group to show: in its own format if there is one, which is the newer kind.
function mbMagnitudes(group){
  const own=mbGroupRepos(group).filter(m=>m.for_magnitude&&!m.cannot_chat&&m.fit!=='no'&&m.fit!=='none');
  return own.find(m=>/-magnitude$/i.test(m.name))||own[0]||null;
}
// On the page of anybody else's upload of the same model: that there is this one, and what it is
// better at. Its files are asked for, because a promise that isn't true here is worse than none.
async function mbOfferMagnitude(group,shown){
  const own=mbMagnitudes(group); if(!own||shown.for_magnitude) return;
  const info=mb.files[own.id]||await api('/api/models/hf/files?repo='+encodeURIComponent(own.id)).catch(()=>null);
  const box=$('#mbMagnitude'), best=info&&(info.quants||[]).find(q=>q.model===info.recommended);
  if(!box||mb.selected!==shown.id||!best||info.unsupported||!(info.why||[]).length) return;
  if(!mb.files[own.id]) mb.files[own.id]={...info,raw:JSON.stringify(info)};
  box.innerHTML='<h4 class="mb-section">Magnitude’s version</h4><button class="mb-magnitude" type="button"><span class="mb-magnitude-text"><strong>'+esc(info.why.map(r=>r.title).join(' · '))+'</strong>'+
    '<span>'+esc(info.why[0].text)+'</span></span><span class="mb-row-side">'+mbFit(best.fit,best.fit_note)+'<span>'+esc(best.label)+', '+fmtSize(best.size)+'</span></span><svg class="ico sm" aria-hidden="true"><use href="#i-chevron-right"/></svg></button>';
  box.firstElementChild.nextElementSibling.onclick=e=>mbOpenRepo(own,group,'',!e.detail);
}
// One row of the two search lists.
function mbRow(r){
  return '<button class="mb-row'+(r.on?' active':'')+'" type="button" role="option" aria-selected="'+!!r.on+'" data-i="'+r.i+'" data-row="'+esc(r.raw)+'">'+
    '<span class="mb-row-main"><span class="mb-row-title" title="'+esc(r.raw)+'">'+esc(r.title)+'</span>'+
    (r.desc?'<span class="mb-row-desc">'+esc(r.desc)+'</span>':'')+'<span class="mb-row-sub">'+mbLine(r.line)+'</span></span>'+
    '<span class="mb-row-side">'+(r.have?'<span class="mb-have"><svg class="ico" aria-hidden="true"><use href="#i-check"/></svg>Installed</span>':r.side||'')+'</span></button>';
}
function mbRepoTitle(m){ return modelParts('hf.co/'+m.id).title; }
// Whether any build of any upload in this group is on this computer already.
function mbHaveRepo(group){
  const here=[...mbInstalledSet()];
  return [group,...(group.variants||[])].some(r=>{ const id=r.id.toLowerCase(); return here.some(n=>n.startsWith('hf.co/'+id+':')||n.startsWith('magnitude:hf:'+id+'/')); });
}
function mbRenderHfList(){
  const list=$('#mbList');
  if(mb.error){ mbFail(list,'Hugging Face couldn’t be searched',mb.error,mbSearchHf); return; }
  if(!mb.results.length){ list.innerHTML=mbEmpty('Nothing found','Try a shorter name, such as qwen, gemma or llama.'); return; }
  mbDraw(list,mb.results.map((m,i)=>mbRow({i,raw:m.id,title:mbRepoTitle(m),on:mbGroupHas(m,mb.selected),have:mbHaveRepo(m)||!!mbMine(m.identity),
    line:[m.author,!m.for_magnitude&&mbMagnitudes(m)?'also from Magnitude':'',...mbCaps([m.vision?'vision':'',m.gated?'gated':''].filter(Boolean)),m.updated?'updated '+mbAgo(m.updated):''],
    side:mbAgainst(m)+'<span title="'+mbCount(m.downloads)+' downloads"><svg class="ico" aria-hidden="true"><use href="#i-download"/></svg>'+mbCount(m.downloads)+'</span>'})).join(''));
  list.querySelectorAll('.mb-row').forEach(b=>b.onclick=e=>mbOpenRepo(mb.results[+b.dataset.i],null,'',!e.detail));
}
function mbGroupHas(group,id){ return !!id&&!!group&&(group.id===id||(group.variants||[]).some(v=>v.id===id)); }
function mbGroupRepos(group){ return group?[group,...(group.variants||[])]:[]; }
// A search row stands for every upload of one model. The others are listed under the files of
// whichever one is open, so a particular quantizer's build is still two clicks away.
function mbVariantsHtml(group,currentId){
  const all=group?[group,...(group.variants||[])].filter(v=>v.id!==currentId).sort((a,b)=>!!b.for_magnitude-!!a.for_magnitude):[], few=mb.more.has('uploads')?all.length:4;
  if(!all.length) return '';
  return '<h4 class="mb-section">The same model from others</h4><div class="mb-variants">'+all.map((v,i)=>
    '<button class="mb-variant'+(i<few?'':' hidden')+'" type="button" data-variant="'+esc(v.id)+'" title="'+esc(v.id)+'"><span class="mb-variant-main"><span class="mb-variant-author">'+esc(v.author)+'</span><span class="mb-variant-name">'+esc(v.name.replace(/[-_.]gguf$/i,''))+'</span></span>'+
    '<span class="mb-row-side">'+mbAgainst(v)+'<span title="'+mbCount(v.downloads)+' downloads"><svg class="ico" aria-hidden="true"><use href="#i-download"/></svg>'+mbCount(v.downloads)+'</span></span></button>').join('')+
    (all.length>few?'<button class="mb-variant mb-all" type="button" data-all>Show all '+all.length+'</button>':'')+'</div>';
}
// The top of an opened model, the same for both sources.
function mbHead(title,raw,line,url,link){
  return '<div class="mb-detail-head"><button class="icon-btn mb-back" type="button" aria-label="Back to the list"><svg class="ico" aria-hidden="true"><use href="#i-back"/></svg></button>'+
    '<div class="mb-detail-title"><h3 title="'+esc(raw)+'">'+esc(title)+'</h3>'+(line?'<p class="mb-line">'+line+'</p>':'')+'</div>'+
    '<a class="btn-ghost mb-ext" href="'+esc(url)+'" target="_blank" rel="noopener noreferrer">'+link+'<svg class="ico sm" aria-hidden="true"><use href="#i-external"/></svg></a></div>';
}
async function mbOpenRepo(m,group,want,byKey){
  if(!m) return;
  group=group||mb.results.find(r=>mbGroupHas(r,m.id))||m;
  if(m.id!==mb.selected) mb.more.clear();
  mb.group=group; mb.selected=m.id; mb.want=(want||'').toLowerCase(); mb.lead=!!byKey;
  $('#modelsModal .mb-card').classList.add('mb-show-detail');
  document.querySelectorAll('#mbList .mb-row').forEach(b=>{ const on=mbGroupHas(mb.results[+b.dataset.i],m.id); b.classList.toggle('active',on); b.setAttribute('aria-selected',on); });
  const box=$('#mbDetail'), ctx=+m.context_length||0;
  const line=[m.author,m.downloads?mbCount(m.downloads)+' downloads':'',m.vision?'Sees pictures':'',ctx?(ctx>=1e6?Math.round(ctx/1048576)+'M':Math.round(ctx/1024)+'K')+' context':'',m.updated?'updated '+mbAgo(m.updated):''];
  box.innerHTML=mbHead(mbRepoTitle(m),m.id,mbLine(line),'https://huggingface.co/'+m.id,'Model page')+
    (m.gated?'<div class="mb-callout"><svg class="ico sm" aria-hidden="true"><use href="#i-lock"/></svg><span>Its makers ask you to accept their licence first. Do that on its page, and add this computer’s Ollama key to your Hugging Face account.</span></div>':'')+
    '<div id="mbQuants">'+mbSkeleton(2)+'</div><div id="mbMagnitude"></div>'+mbVariantsHtml(group,m.id);
  box.scrollTop=0;
  box.querySelector('.mb-back').onclick=mbBack;
  box.querySelectorAll('[data-variant]').forEach(b=>b.onclick=e=>mbOpenRepo(mbGroupRepos(group).find(x=>x.id===b.dataset.variant),group,'',!e.detail));
  box.querySelectorAll('[data-all]').forEach(b=>b.onclick=()=>{
    mb.more.add('uploads'); b.remove(); const more=box.querySelectorAll('.mb-variant.hidden'); more.forEach(v=>v.classList.remove('hidden')); more[0]?.focus();
  });
  mbIfSlow($('#mbQuants')); mbLoadFiles(m.id); mbOfferMagnitude(group,m);
}
// The files known from last time are shown at once and asked for again. Which engine a file goes to
// and whether this Ollama can run it change with Ollama's version, with what is installed and with
// what Magnitude has refused; the gateway keeps Hugging Face's part, so asking costs little.
async function mbLoadFiles(repo,wait=1500){
  const had=mb.files[repo], seq=++mb.fileSeq; let r=null;
  if(had) mbShowFiles(repo);
  try{ r=await apiNewest('files','/api/models/hf/files?repo='+encodeURIComponent(repo)); }
  catch(e){
    if(mb.selected===repo&&seq===mb.fileSeq&&!had) mbFail($('#mbQuants'),'Files couldn’t be listed',mbWhy(e),()=>{ $('#mbQuants').innerHTML=mbSkeleton(4); mbIfSlow($('#mbQuants')); mbLoadFiles(repo); });
    return;
  }
  if(mb.selected===repo&&seq!==mb.fileSeq) return; // asked again meanwhile, and that answer is newer
  r.raw=JSON.stringify(r); mb.files[repo]=r;
  // Its row couldn't tell from the search alone. For whoever goes down the list and compares.
  const row=mb.results.flatMap(mbGroupRepos).find(m=>m.id===repo), best=(r.quants||[]).find(q=>q.model===r.recommended);
  if(mb.tab==='hf'&&row&&row.fit==='unknown'&&!row.unsupported&&best&&FIT[best.fit]){ Object.assign(row,{fit:best.fit,fit_note:best.fit_note,big:isBig(best.model),unsupported:r.unsupported||''}); mbRenderHfList(); }
  // A search doesn't always tell the kind of model, and without it Magnitude wasn't thought of.
  const big=(r.quants||[]).find(q=>isBig(q.model)&&q.fit==='slow');
  if(mb.tab==='hf'&&row&&row.fit==='no'&&big){ Object.assign(row,{fit:'slow',fit_note:big.fit_note,big:true}); mbRenderHfList(); }
  // The search went by the size. By now Magnitude itself has said that none of them fits.
  if(mb.tab==='hf'&&row&&row.big&&row.fit!=='no'&&(r.quants||[]).length&&r.quants.every(q=>q.fit==='no')){ Object.assign(row,{fit:'no',fit_note:r.quants[0].fit_note,big:false}); mbRenderHfList(); }
  if(mb.selected===repo&&(!had||had.raw!==r.raw)) mbShowFiles(repo);
  // Ollama was busy, and hasn't said yet whether it can run this kind of model.
  if(r.asking&&wait<30000) setTimeout(()=>{ if(seq===mb.fileSeq&&mbIsOpen()&&mb.tab==='hf'&&mb.selected===repo) mbLoadFiles(repo,wait*2); },wait);
}
function mbIsWanted(q){
  const names=[q.label,(q.model||'').split(':').pop(),...(q.files||[]).flatMap(f=>[f,f.split('/').pop()])];
  return !!mb.want&&names.some(n=>(n||'').toLowerCase()===mb.want);
}
// Something changed on this computer that the open repository's files may depend on.
function mbRecheckFiles(){ if(mbIsOpen()&&mb.tab==='hf'&&mb.selected) mbLoadFiles(mb.selected); }
function mbBack(){
  $('#modelsModal .mb-card').classList.remove('mb-show-detail');
  requestAnimationFrame(()=>($('#mbList .mb-row.active')||$('#mbList .mb-row'))?.focus());
}
// `primary` is for the one row a list recommends; every other Download is an
// outline, so a list of sizes is not a wall of solid buttons. `fit` travels
// with the button so a model marked "Too big" asks before it downloads.
function mbCantRun(why){ return '<span class="mb-state-pill" title="'+esc(why)+'">Can’t run</span>'; }
function mbActionButton(model,opts={}){
  const pull=mbPull(model), name=modelTitle(model);
  if(pull&&!pull.usable&&(pull.state==='running'||mb.settling.has(mbKey(model)))){
    const pct=mbPercent(pull);
    return '<span class="mb-inline-progress" data-model="'+esc(model)+'" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="'+pct+'" aria-label="Downloading '+esc(name)+'"><i style="width:'+pct+'%"></i><b>'+mbShort(pull)+'</b></span>';
  }
  if(mbInstalledSet().has(mbKey(model))||pull&&pull.usable) return mbUseButton(model);
  return '<button class="mb-btn'+(opts.primary&&opts.fit!=='no'&&!opts.blocked?' primary':'')+'" type="button" data-pull="'+esc(model)+'" data-label="'+esc(name)+'"'+(opts.fit?' data-fit="'+esc(opts.fit)+'"':'')+(opts.blocked?' data-blocked':'')+(opts.size?' data-size="'+esc(opts.size)+'"':'')+(opts.note?' data-note="'+esc(opts.note)+'"':'')+' aria-label="Download '+esc(name)+'"><svg class="ico" aria-hidden="true"><use href="#i-download"/></svg>Download</button>';
}
// For a model that is on this computer: Use, or why there is nothing to press.
function mbUseButton(model,primary=false){
  const row=mbInstalledRow(model); if(row) model=row.name;
  if(mb.moving.has(mbKey(model))) return '<span class="mb-state-pill">Switching…</span>';
  if(mb.deleting.has(mbKey(model))) return '<span class="mb-state-pill">Deleting…</span>';
  if(mbKey(state.settings.model)===mbKey(model)) return '<span class="mb-state-pill ok"><svg class="ico" aria-hidden="true"><use href="#i-check"/></svg>Selected</span>';
  if(row&&row.unsupported) return mbCantRun(row.unsupported);
  if(row&&row.can_chat===false) return '<span class="mb-state-pill" title="It is made for searching texts and can’t chat.">Not for chat</span>';
  if(!mb.ollamaUp&&!isBig(model)) return '<span class="mb-state-pill" title="Ollama isn’t running, so this model can’t be used right now.">Installed</span>';
  return '<button class="mb-btn'+(primary?' primary':'')+'" type="button" data-use="'+esc(model)+'" aria-label="'+esc('Use '+modelTitle(model))+'">Use</button>';
}
// A press is answered at once, before the gateway has: the button says what it is doing and takes no
// second press. aria-disabled, because a disabled button loses the keyboard focus it was pressed with.
function mbBusy(button,text){
  if(!button) return true;
  if(button.getAttribute('aria-disabled')==='true') return false;
  button.setAttribute('aria-disabled','true'); if(text) button.textContent=text;
  return true;
}
function mbBindActions(root){
  root.querySelectorAll('[data-pull]').forEach(b=>b.onclick=()=>{
    const model=b.dataset.pull, name=b.dataset.label||modelTitle(model), sure=(why,anyway)=>
      showConfirm((b.dataset.size?'The download is '+b.dataset.size+'. ':'')+why,()=>mbStartPull(model,name,anyway),{title:'Download '+name+' anyway?',ok:'Download anyway',danger:false});
    if(b.dataset.blocked!==undefined) sure('Your Ollama can’t run this kind of model, so it won’t start until Ollama adds support for it.',true);
    else if(b.dataset.fit==='no') sure((b.dataset.note||'It needs more memory than this computer has').replace(/^Needs/,'It needs')+', so it may not load, or will run very slowly.');
    else mbStartPull(model,name);
  });
  root.querySelectorAll('[data-use]').forEach(b=>b.onclick=()=>mbUse(b.dataset.use,b));
  root.querySelectorAll('[data-delete]').forEach(b=>b.onclick=()=>mbDelete(b.dataset.delete));
}

// -- Ollama library --
async function mbSearchLibrary(){
  // The size is no part of a family's name: "qwen3:8b" is in the list as "qwen3", and the row
  // answers for the 8B. Half a size ("qwen3:8") says nothing yet.
  const seq=++mb.seq, words=mb.query.library, at=mbRead(words), [family,tag='']=(at.name||'').split(':'); mb.loading=true;
  const q=at.name?family+(/^e?\d+(?:\.\d+)?[bm](?![a-z\d])/i.test(tag)?':'+tag:''):at.hub||at.words;
  if(mb.error){ mb.error=''; $('#mbList').innerHTML=mbSkeleton(7); }
  if(!mb.selected) $('#mbDetail').innerHTML=mbLibraryIntro();
  try{
    const r=await apiNewest('search','/api/models/library?q='+encodeURIComponent(q));
    if(seq!==mb.seq) return;
    mb.results=r.results||[]; mb.shownFor=words;
  }catch(e){
    if(seq!==mb.seq) return;
    mb.results=[]; mb.error=mbWhy(e);
  }
  mb.loading=false; mbShowLibrary();
  if(!mb.goTo||mb.error) return;
  const named=mb.results.find(m=>m.name.toLowerCase()===(family||q).toLowerCase());
  if(named) mbOpenFamily(named,false,tag);
  else if(mb.goTo==='enter') $('#mbList .mb-direct button')?.focus();
  else if(mbNoSuch(at.name)){ mb.query.hf=at.name.split('/').pop().replace(/:/g,' '); mbSelectTab('hf'); return; }
  mb.goTo='';
}
function mbShowLibrary(){
  if(mb.error) mbFail($('#mbList'),'The library couldn’t be loaded',mb.error,mbSearchLibrary);
  else mbRenderLibraryList();
}
function mbLibraryIntro(){ return '<p class="mb-intro">Choose a model to see its sizes. The one that suits this computer is marked.</p>'; }
// What people paste is often a command or a page's address, not the name. Says what a text names:
// {hub:'owner/repo', file} on Hugging Face (the file by its path or quantization, if it says one),
// {name} for one of Ollama's, or {words} to search for, which is all a text naming neither can be.
const MB_HUB_PAGES=/^(?:api|blog|chat|collections|datasets|docs|enterprise|join|learn|login|models|new|organizations|papers|posts|pricing|search|settings|spaces|tasks)$/i;
const MB_OLLAMA_PAGES=/^(?:about|blog|cloud|connect|contact|docs|download|library|models|pricing|privacy|public|search|settings|signin|signup|terms|turbo)$/i;
const MB_HUB_PAGE=/^(?:hf:(?:\/\/)?|(?:https?:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)(?=[/?#]|$)\/?)([^?#]*)\??([^#]*)/i;
const MB_OLLAMA_PAGE=/^(?:https?:\/\/)?(?:www\.)?(?:registry\.)?ollama\.(?:com|ai)(?=[/?#]|$)\/?([^?#]*)\??([^#]*)/i;
// Line by line what `read_pasted` in model_hub.py does; a test compares the two.
function mbRead(text){
  const plain=(text||'').normalize('NFKC').replace(/[\u200b-\u200d\u2060\ufeff]/g,'').replace(/[\u2010-\u2015\u2212]/g,'-').replace(/\]\(/g,' ');
  const words=plain.split(/\s+/).map(w=>w.replace(/^[`"'“”‘’(<[]+|[`"'“”‘’)>\],;.!?]+$/g,'')).filter(Boolean);
  const file=names=>names.find(n=>/\.gguf$/i.test(n||'')&&!n.includes('*'))||'';
  const address=(at,pages)=>{
    let path=at[1]; try{ path=decodeURIComponent(path); }catch(e){} // a lone % is a % then
    path=path.split('/').filter(Boolean);
    return {path,owner:path.length&&!pages.test(path[0])?path[0]:'',asks:new URLSearchParams(at[2])};
  };
  for(let i=0;i<words.length;i++){
    // `-hf` and `download` are how llama.cpp and Hugging Face's own tool name a repository.
    const repo=/^([^/:]+\/[^/:]+?(-gguf)?)(?::([^/:]+))?$/i.exec(words[i]), told=i&&/^(?:-hfr?|--hf-repo|download)$/.test(words[i-1]);
    if(repo&&(repo[2]||told)) return {hub:repo[1],file:repo[3]||file(words.slice(i+1))};
    const at=MB_HUB_PAGE.exec(words[i]); if(!at) continue;
    const {path,owner,asks}=address(at,MB_HUB_PAGES);
    if(!owner||path.length<2) return {words:asks.get('search')||owner};
    const [name,tag]=path[1].split(':'), inside=/^(?:blob|resolve|raw)$/.test(path[2])?path.slice(4):path.slice(2);
    return {hub:owner+'/'+name,file:tag||file([inside.join('/'),asks.get('show_file_info')])};
  }
  let name=words.length===1?words[0]:'';
  for(let i=1;i<words.length;i++){
    // "C:\Users\me>ollama run qwen3:8b", as it stands in a terminal.
    if(!/^(?:run|pull|show|launch)$/i.test(words[i])||!/^(?:.*[\\/>])?ollama(?:\.exe)?$/i.test(words[i-1])) continue;
    const launch=/^launch$/i.test(words[i]); // another program, with a model of Ollama's
    const given=words.find((w,k)=>k>i&&(launch?words[k-1]==='--model':!w.startsWith('-')&&!/^--(?:keepalive|format|dimensions)$/.test(words[k-1])));
    if(!given) return {words:''};
    name=given; break;
  }
  const at=MB_OLLAMA_PAGE.exec(name);
  if(at){
    const {path,owner,asks}=address(at,MB_OLLAMA_PAGES);
    if(path.length>1&&/^library$/i.test(path[0])) name=path[1];
    else if(path.length>1&&owner) name=owner+'/'+path[1];
    else return {words:asks.get('q')||owner};
  }
  if(/^https?:\//i.test(name)) return {words:''}; // a page of some other site
  name=name.replace(/^library\//i,'');
  return name?{name}:{words:words.join(' ')};
}
// Ollama has said that there is no such model, so its name isn't offered for download again.
function mbNoSuch(name){ const p=mbPull(name); return !!p&&p.state==='error'&&/file does not exist/.test(p.detail||''); }
// A name Ollama can download, or "" when the text names no model.
function mbCleanName(text){
  const at=mbRead(text), tag=(at.file||'').split('/').pop();
  return at.hub?'hf.co/'+at.hub+(tag?':'+tag:''):at.name||'';
}
function mbRenderLibraryList(){
  const list=$('#mbList'), typed=(mb.query.library||'').trim(), name=mbCleanName(typed), here=[...mbInstalledSet()];
  // The list is a selection. "mistral small" was answered with two others, as if there were none.
  const close=mb.results.some(m=>m.only_close), slip=mb.results.some(m=>m.slip), asked=mbRead(typed);
  // A tag or an owner in it means one exact model. A single word is a search, unless it finds nothing.
  const exact=/^[A-Za-z0-9][\w.\-/:]{0,199}$/.test(name)&&(/[:/]/.test(name)||!mb.results.length||close)&&!mbNoSuch(name);
  const whole=exact?'':' If you know its exact name at Ollama, type that.';
  const direct=exact?'<div class="mb-direct" data-row="'+esc(name)+'"><span class="mb-direct-text"><span>Download by its exact name</span><code>'+esc(name)+'</code></span>'+mbActionButton(name,{primary:true})+'</div>':'';
  const rows=mb.results.map((m,i)=>{
    // Where Ollama's own file is slow here, another one of the same model may not be.
    const better=m.better||{}, fitOf=s=>better[s]?better[s].fit:(m.fits||{})[s], best=m.best||m.sizes.filter(s=>fitOf(s)==='good').pop();
    const sizes=m.sizes.map(s=>s.toUpperCase()), fits=Object.keys(m.fits||{}).map(fitOf), slow=Object.keys(m.fits||{}).filter(s=>fitOf(s)==='slow');
    // The size that was typed is what the row answers for: "gpt-oss 120b" was told "20B runs well",
    // and "gemma 27b" that it is installed, because the 4B was.
    const own=mbKey(m.name+(m.asked?':'+m.asked:'')), rest=m.asked?'-':':', judged=m.asked&&sizes.length>1?fitOf(m.asked):'';
    return mbRow({i,raw:m.name,title:modelParts(m.name).title,desc:m.desc,on:mb.selected===m.name,have:here.some(n=>(n===own||n.startsWith(own+rest))&&!(mbInstalledRow(n)||{}).remote)||Object.values(better).some(b=>here.includes(mbKey(b.model)))||Object.entries(m.identities||{}).some(([s,is])=>(!m.asked||s===m.asked)&&mbMine(is)),
      line:[sizes.length>1?sizes[0]+' to '+sizes[sizes.length-1]:sizes[0]||'',...mbCaps((m.caps||[]).filter(c=>c==='vision'||c==='embedding'))],
      side:FIT[judged]?'<span class="mb-fit mb-fit-'+judged+'" title="'+esc((better[m.asked]||{}).fit_note||(m.fit_notes||{})[m.asked]||FIT[judged][1])+'"><i aria-hidden="true"></i>'+esc(m.asked.toUpperCase())+' '+(judged==='no'?'is too big':fitName(judged,!!better[m.asked]).replace('Runs','runs'))+'</span>'
        :best?'<span class="mb-fit mb-fit-good" title="The largest size that runs well on this computer"><i aria-hidden="true"></i>'+(sizes.length>1?esc(best.toUpperCase())+' ':'')+fitName('good',!!better[best]).replace('Runs',sizes.length>1?'runs':'Runs')+'</span>':mbFit(slow.length?'slow':fits.length&&fits.every(f=>f==='no')?'no':'','',slow.length>0&&slow.every(s=>better[s]))});
  }).join('');
  const others=close||slip?'<div class="mb-callout"><svg class="ico sm" aria-hidden="true"><use href="#i-info"/></svg><span>“'+esc(asked.hub||asked.name||asked.words)+'” isn’t in this list of Ollama’s best known models. These come closest.'+whole+'</span><button class="mb-btn" type="button" data-hub>Search Hugging Face</button></div>':'';
  mbDraw(list,direct+others+(rows||mbEmpty('Not in this list','The list has Ollama’s best known models. Hugging Face has many more.'+whole,
    typed?'<button class="mb-btn" type="button" data-hub>Search Hugging Face instead</button>':'')));
  mbBindActions(list);
  list.querySelectorAll('.mb-row').forEach(b=>b.onclick=e=>mbOpenFamily(mb.results[+b.dataset.i],!e.detail,mb.results[+b.dataset.i].asked));
  const hub=list.querySelector('[data-hub]'); if(hub) hub.onclick=()=>{ mb.query.hf=typed; mbSelectTab('hf'); };
}
function mbOpenFamily(m,byKey,want){
  if(!m) return;
  if(m.name!==mb.selected) mb.more.clear();
  mb.selected=m.name; mb.want=want||''; mb.lead=!!byKey;
  $('#modelsModal .mb-card').classList.add('mb-show-detail');
  document.querySelectorAll('#mbList .mb-row').forEach(b=>{ const on=mb.results[+b.dataset.i]?.name===m.name; b.classList.toggle('active',on); b.setAttribute('aria-selected',on); });
  const caps=m.caps||[], box=$('#mbDetail');
  box.innerHTML=mbHead(modelParts(m.name).title,m.name,mbLine(mbCaps(caps)),m.url,'Model page')+'<p class="mb-desc">'+esc(m.desc)+'</p>'+
    (caps.length&&!caps.includes('tools')?'<div class="mb-callout"><svg class="ico sm" aria-hidden="true"><use href="#i-info"/></svg><span>It wasn’t trained to use tools, so files, web search and the calendar work less reliably with it.</span></div>':'')+
    '<div id="mbQuants"></div>';
  box.scrollTop=0;
  box.querySelector('.mb-back').onclick=mbBack;
  mbRenderFamily();
}
function mbRenderFamily(){
  const m=mb.results.find(r=>r.name===mb.selected), box=$('#mbQuants'); if(!m||!box) return;
  const sizes=m.sizes.length?m.sizes:[''];
  mbRenderChoices(box,sizes.flatMap(s=>{
    const model=s?m.name+':'+s:m.name, here=mbInstalledSet().has(mbKey(model)), mine=here?null:mbMine((m.identities||{})[s]);
    const row={name:s?s.toUpperCase():'Standard',best:!!s&&s===m.best,wanted:!!s&&s===mb.want}, better=(m.better||{})[s];
    if(mine) return {...row,model:mine.name,size:mine.size,fit:mine.fit,mine:true,from:mbFrom(mine)};
    const its={...row,model,mine:here,size:(m.about||{})[s],about:true,fit:(m.fits||{})[s],note:(m.fit_notes||{})[s]};
    return better?[{...better,name:row.name+' from '+mbFrom({name:better.model}),note:better.fit_note,best:!m.best&&better.fit==='good',wanted:row.wanted},{...its,wanted:false}]:its;
  }),
    {family:true,sizes:'Bigger models answer better, but more slowly.'});
}

// -- Installed --
async function mbRefreshInstalled(){
  mb.askedAt=Date.now(); const seq=++mb.listSeq;
  try{
    const r=await apiNewest('installed','/api/models/installed');
    if(seq===mb.listSeq) mbTakeInstalled(r);
  }catch(e){
    // No news about Ollama or the models: what was known stands.
    if(seq===mb.listSeq){ mb.listError=mbWhy(e); if(!mb.known) mbRerender(); }
  }
}
// Every answer about what is installed comes in here: a look, or the list a delete sends back. It
// makes a look that was already on its way worthless: that one brought the deleted model back.
function mbTakeInstalled(r){
  ++mb.listSeq;
  const before=JSON.stringify([mb.known,mb.ollamaUp,mb.installed]);
  const had=mb.installed.filter(m=>!isBig(m.name)).map(m=>m.name);
  mb.asleep=r.available?[]:mb.known?had.concat(mb.asleep):(state.settings.models||[]).filter(n=>!isBig(n));
  mb.installed=r.models||[]; mb.ollamaUp=!!r.available; mb.ollamaReason=r.reason||''; mb.where=(r.where||'').replace(/^O/,'o');
  mb.after={active:r.active||'',next:r.after_delete||''};
  mb.known=true; mb.listError='';
  mbCountInstalled(mb.installed.length);
  // Asked again and again while the dialog is open, so only a change may redraw it.
  if(JSON.stringify([mb.known,mb.ollamaUp,mb.installed])===before) return;
  mb.pulls=mbPressed(mb.said).filter(mbPullStands);
  mbRenderDownloads(); mbRerender(); mbRecheckFiles();
  // The one that suits this computer best was deleted: it is a suggestion again.
  if(mb.rec&&mb.rec.best_installed&&!mbInstalledSet().has(mbKey(mb.rec.best_installed))) mbFetchRecommended().then(mbRenderRecommended,()=>{});
  loadModelCatalog(); // or the header goes on saying "Not installed" of a model that just arrived
}
function mbCountInstalled(n){ $('#mbInstalledCount').textContent=n?String(n):''; }
function mbIsOpen(){ return !$('#modelsModal').classList.contains('hidden'); }
// A model can be removed in a terminal or another window, and Ollama can stop or start, while the
// dialog is open. Asking costs a list from Ollama and one from Magnitude's own program, so it is
// every 20 seconds; sooner while Ollama is off, because then somebody is about to start it.
function mbLookAgain(){
  if(!mbIsOpen()||document.hidden) return;
  const sign=!mb.ollamaUp||(mb.tab==='installed'&&mem.available!==mb.ollamaUp);
  if(sign||Date.now()-mb.askedAt>=20000) mbRefreshInstalled();
}
// Back from the terminal, or from starting Ollama.
window.addEventListener('focus',()=>{ if(mbIsOpen()) mbRefreshInstalled(); });
// Every word of the filter has to be somewhere in the row, in any order, like in the model menu.
function mbMatches(m,text){
  const at=mbRead(text), row=[m.name,modelTitle(m.name),m.family,m.params,m.quant,m.source==='huggingface'?'hugging face':''].join(' ').toLowerCase();
  return (at.hub||at.name||at.words).toLowerCase().split(/\s+/).every(w=>row.includes(w));
}
function mbShowInstalled(again){
  if(mb.known){ mbRenderInstalled(again); return; }
  $('#mbDetail').innerHTML='';
  if(mb.listError) mbFail($('#mbList'),'Your models couldn’t be listed',mb.listError,()=>{ mb.listError=''; mbShowInstalled(); mbRefreshInstalled(); });
  else $('#mbList').innerHTML=ollamaSilent()?mbEmpty('Ollama isn’t answering','It lists the models on this computer, and they appear here as soon as it does. If it stays like this, quit Ollama and start it again.'):mbSkeleton(4);
}
function mbRenderInstalled(again){
  const list=$('#mbList'), q=mb.query.installed.trim(), none=!mb.installed.length, typing=document.activeElement===$('#mbSearch');
  $('#mbDetail').innerHTML='';
  // Nothing to filter or sort yet: the one thing to do gets the page, and the keyboard.
  $('#modelsModal .mb-card').classList.toggle('mb-none',none);
  if(none&&typing) requestAnimationFrame(()=>{ const next=list.querySelector('.btn-primary'); if(next) next.focus(); });
  if(!mb.ollamaUp&&none){
    const away=ollamaAway();
    list.innerHTML=mbEmpty(away.title,mem.problem?away.text:'It runs the models on this computer, so they are listed again as soon as it does.',away.button('btn-primary')); return;
  }
  const rows=mb.installed.filter(m=>mbMatches(m,q));
  if(!rows.length){
    list.innerHTML=q?mbEmpty('No model here matches','','<button class="mb-btn" type="button" data-get>Search for “'+esc(q)+'” to download</button>')
      :mbEmpty('No models yet','A model is what answers you. It runs on this computer and costs nothing.','<button class="btn-primary" type="button" data-get>See what runs well here</button>');
    list.querySelector('[data-get]').onclick=()=>{ if(!q){ mbSelectTab('recommended'); return; } mb.query.library=q; mbSelectTab('library'); };
    return;
  }
  // The gateway sends the newest first.
  if(mb.order==='size') rows.sort((a,b)=>(b.size||0)-(a.size||0));
  if(mb.order==='name') rows.sort((a,b)=>modelTitle(a.name).localeCompare(modelTitle(b.name)));
  if(again===true) inPlace(list,rows,m=>m.name);
  const here=mb.installed.filter(m=>!m.remote), away=mb.installed.length-here.length, twice=new Set(); // Ollama's cloud models take no room
  // "gemma4" and "gemma4:12b" are one file.
  const total=here.reduce((a,m)=>{ if(twice.has(m.name)) return a; (m.also||[]).forEach(n=>twice.add(n)); return a+(m.size||0); },0);
  mbDraw(list,'<div class="mb-installed-summary"><span>'+here.length+' model'+(here.length===1?'':'s')+(total?' \u00b7 '+esc(fmtSize(total)):'')+(here.length?' '+esc(mb.where||'on this computer'):'')+(away?', '+away+' in the cloud':'')+'</span>'+
    '<div class="mem-total hidden" data-mem-total><span></span><button class="mm-mem is-in" type="button" data-mem-all>Unload all</button></div></div>'+
    (mb.ollamaUp?'':'<div class="mb-callout"><svg class="ico sm" aria-hidden="true"><use href="#i-warning"/></svg><span>'+ollamaAway().title.replace(' yet','')+', so the models it runs aren’t listed.</span>'+ollamaAway().button('mb-btn')+'</div>')+
    rows.map(m=>{
      const active=mbKey(state.settings.model)===mbKey(m.name), name=modelTitle(m.name), owner=modelParts(m.name).owner, going=mb.deleting.has(mbKey(m.name))||mb.moving.has(mbKey(m.name));
      return '<div class="mb-row mb-installed'+(active?' active':'')+'" data-row="'+esc(m.name)+'">'+
        '<span class="mb-row-main">'+(going?'<span class="mb-unfold">':'<button class="mb-unfold" type="button" aria-expanded="'+mb.unfolded.has(m.name)+'" title="'+esc(m.name)+'">')+'<span class="mb-row-title">'+esc(name)+'</span>'+
        // Which of its files this is. Two of one model have it in their names already.
        (m.quant&&!m.remote&&!name.toUpperCase().includes(m.quant.toUpperCase())?'<span class="mb-row-quant">'+esc(m.quant)+'</span>':'')+
        (going?'</span>':'<svg class="ico sm" aria-hidden="true"><use href="#i-chevron-right"/></svg></button>')+
        (m.unsupported?'<span class="mb-row-sub is-bad">'+esc(m.unsupported)+'</span>'
          :(m.remote?'':'<span class="mb-row-sub mem-detail hidden" data-mem-detail="'+esc(m.name)+'"></span>')+
           '<span class="mb-row-sub mm-facts">'+mbLine([m.remote||m.can_chat===false?'':fitWords(m.fit,m.fit_note,isBig(m.name)),m.modified?'Added '+mbAgo(m.modified):'',m.source==='found'&&!(m.shared||[]).length?'From another app':'',owner])+(m.takes==='better'&&!going?' \u00b7 <button class="mb-linkbtn" type="button" data-engine="'+esc(m.name)+'" title="Magnitude is made for models that are bigger than the graphics card. It uses the file that is here.">Run with Magnitude</button>':'')+'</span>')+'</span>'+
        (m.remote||m.unsupported||going?'':'<button class="mb-btn quiet hidden" type="button" data-mem="'+esc(m.name)+'"></button>')+
        '<span class="mb-row-size">'+esc(m.remote?'Cloud':fmtSize(m.size))+'</span>'+
        '<span class="mb-row-actions">'+mbUseButton(m.name)+(going?'':
        '<button class="icon-btn mb-dots" type="button" data-dots="'+esc(m.name)+'" aria-haspopup="menu" aria-expanded="false" aria-label="More for '+esc(name)+'" title="More"><svg class="ico" aria-hidden="true"><use href="#i-more"/></svg></button>')+'</span>'+(mb.unfolded.has(m.name)&&!going?mbAbout(m):'')+'</div>';
    }).join(''));
  mbBindActions(list); memPaint(); list.querySelectorAll('.mb-about').forEach(mbBindAbout);
  // The whole name is the button, and under a thumb so are the lines below it.
  list.querySelectorAll('.mb-installed .mb-row-main').forEach(main=>main.onclick=e=>{ if(!e.target.closest('[data-engine]')&&main.querySelector('button.mb-unfold')) mbUnfold(main.closest('[data-row]')); });
  list.querySelectorAll('[data-engine]').forEach(b=>b.onclick=()=>mbRunWith(b.dataset.engine));
  list.querySelectorAll('[data-dots]').forEach(b=>b.onclick=e=>{ e.stopPropagation(); showModelCtx(e,b.dataset.dots); });
}
// Everything that tells one file from another. Nothing is made up: what the engine doesn't say isn't there.
function mbAbout(m){
  const big=isBig(m.name), shared=m.shared||[], page=mbPage(m), own=modelParts(m.name).owner, made=m.again===false&&m.source==='ollama'&&!m.remote;
  const code=text=>'<code>'+esc(text)+'</code>', tokens=n=>esc(tnK(n))+' tokens';
  const from=m.source==='found'&&!shared.length?'Another app on this computer':made?'Made on this computer'
    :page?'<a href="'+esc(page)+'" target="_blank" rel="noopener noreferrer">'+esc(page.replace(/^https:\/\//,''))+'</a>':'';
  const room=m.remote?'':m.longest?tokens(m.longest)+' at most'+(m.context&&m.context<m.longest?', set to '+esc(tnK(m.context)):''):big&&m.context?tokens(m.context):'';
  const facts=[
    ['Exact name',code(m.name)+'<button class="icon-btn mb-copy" type="button" aria-label="Copy the exact name" title="Copy"><svg class="ico sm" aria-hidden="true"><use href="#i-copy"/></svg></button>'],
    ['Quant',m.remote?'':m.quant?code(m.quant):'The file doesn’t say'],
    ['Size',m.remote||!m.size?'':esc(fmtSize(m.size))+(m.pictures?', '+esc(fmtSize(m.pictures))+' of it for seeing pictures':'')],
    ['Parameters',esc(m.params||'')],
    ['Context',room],
    ['Sees pictures',m.sees===true?'Yes':m.sees===false?'No':''],
    ['Architecture',code(m.family||m.architecture||'')],
    ['Format',esc((m.format||'').toUpperCase())],
    ['From',from||esc(own)],
    ['Runs with',m.remote?'Ollama’s cloud':big?'Magnitude':'Ollama'],
    ['Also called',[...new Set([...shared,...m.also||[]])].map(code).join('<br>')],
    ['ID in Ollama',m.digest?code(m.digest):''],
    ['Added',m.modified&&Date.parse(m.modified)?esc(new Date(m.modified).toLocaleDateString(UI_LANG,{year:'numeric',month:'long',day:'numeric'})):''],
  ];
  return '<dl class="mb-about">'+facts.filter(([,said])=>said&&said!=='<code></code>').map(([what,said])=>'<div><dt>'+what+'</dt><dd>'+said+'</dd></div>').join('')+'</dl>';
}
function mbUnfold(row){
  const m=mb.installed.find(x=>x.name===row.dataset.row); if(!m) return;
  const open=!mb.unfolded.has(m.name), had=row.querySelector('.mb-about');
  mb.unfolded[open?'add':'delete'](m.name);
  row.querySelector('.mb-unfold').setAttribute('aria-expanded',String(open));
  if(had) had.remove();
  if(open){ row.insertAdjacentHTML('beforeend',mbAbout(m)); mbBindAbout(row.querySelector('.mb-about')); }
}
function mbBindAbout(about){ about.querySelector('.mb-copy').onclick=()=>mbCopyName(about.closest('[data-row]').dataset.row); }
function mbCopyName(name){ copyText(name).then(()=>mbToast('Name copied'),()=>mbToast('Couldn’t copy the name.',true)); }
// Where a model is described; '' for a file that another program left here.
function mbPage(m){
  const hub=/^(?:hf\.co|huggingface\.co)\/([^/]+\/[^/:]+)/i.exec(m.name.replace(/^magnitude:hf:/,'hf.co/'));
  return hub?'https://huggingface.co/'+hub[1]:m.source==='found'?'':'https://ollama.com/library/'+m.name.split(':')[0];
}
// What is done now and then to a model, out of the way of the one thing done to it daily. Load, Use
// and a bin on each row made fifteen buttons for five models.
function showModelCtx(e,name){
  const m=mbInstalledRow(name); if(!m||_ctxToggles(e)) return;
  const row=memRow(name), inside=!!row&&(row.state==='loaded'||row.state==='loading'), page=mbPage(m);
  const icon=id=>'<svg class="ico sm" aria-hidden="true"><use href="#'+id+'"/></svg> ';
  const item=(act,id,text,cls='')=>'<button class="ctx-item'+cls+'" type="button" role="menuitem" data-do="'+act+'">'+icon(id)+text+'</button>';
  _ctxMode='model'; _ctxOpen(e.currentTarget);
  const menu=$('#ctxMenu'); menu.inert=false;
  menu.innerHTML=(m.remote||m.unsupported||!memCan(name)?'':item('mem','i-cube',inside?'Unload from memory':'Load into memory'))+
    (page?'<a class="ctx-item" role="menuitem" href="'+esc(page)+'" target="_blank" rel="noopener noreferrer">'+icon('i-external')+'Model page</a>':'')+
    (m.takes&&!m.unsupported?item('engine','i-retry','Run with '+(isBig(name)?'Ollama':'Magnitude')):'')+
    item('copy','i-copy','Copy its exact name')+(m.external&&!(m.shared||[]).length?'':'<div class="ctx-sep"></div>'+item('delete','i-trash','Delete',' ctx-danger'));
  menu.classList.remove('hidden'); positionCtxMenu(menu,e);
  menu.querySelectorAll('.ctx-item').forEach(b=>b.onclick=ev=>{
    ev.stopPropagation(); hideCtx(true);
    const act=b.dataset.do;
    if(act==='mem') memAct(inside?'/api/models/unload':'/api/models/load',{model:name});
    else if(act==='engine') mbRunWith(name);
    else if(act==='copy') mbCopyName(m.name);
    else if(act==='delete') mbDelete(name);
  });
  requestAnimationFrame(()=>menu.querySelector('.ctx-item')?.focus());
}
function mbRerender(){
  if(!mbIsOpen()) return;
  if(mb.tab==='installed'){ mbShowInstalled(true); return; }
  if(mb.tab==='recommended'){ mbRenderRecommended(); return; }
  if(mb.tab==='images') return;   // pictures.js draws it, when something there changes
  if(mb.loading) return;
  if(mb.tab==='hf'){ if(!mb.error&&mb.results.length) mbRenderHfList(); if(mb.selected) mbShowFiles(mb.selected); }
  else { mbShowLibrary(); if(mb.selected) mbRenderFamily(); }
}

// -- actions --
async function mbStartPull(model,label,anyway,setup){
  const had=mbPull(model), kept=had&&had.waiting?{completed:had.completed,total:had.total,status:'Trying again…'}:{};
  const row={model,label:label||'',state:'running',status:'Starting download…',completed:0,total:0,error:'',warning:'',...kept};
  const r=await mbPress(model,{row},'/api/models/pull',{model,label,anyway:!!anyway,setup:!!setup});
  if(r&&r.needs_setup&&r.update) showConfirm('Only a newer Magnitude can open this file. Cagentic updates it first, which takes a few minutes. The models you have stay.',
    ()=>mbStartPull(model,label,anyway,true),{title:'Download '+(label||modelTitle(model))+'?',ok:'Update and download',danger:false});
  else if(r&&r.needs_setup&&/^magnitude:hf:magnitudedev\//i.test(model)) showConfirm('This version is made for Magnitude, a free, open source program from magnitude.dev. Cagentic installs it once, for your account only, then downloads the model.',
    ()=>mbStartPull(model,label,anyway,true),{title:'Download '+(label||modelTitle(model))+'?',ok:'Install and download',danger:false});
  else if(r&&r.needs_setup) showConfirm('This model is too big to run the usual way, so it needs one more free program: Magnitude, open source, from magnitude.dev. Cagentic installs it once, for your account only, then downloads the model.',
    ()=>mbStartPull(model,label,anyway,true),{title:'Download '+(label||modelTitle(model))+'?',ok:'Install and download',danger:false});
}
// After choosing a model comes a message, so the dialog makes way for the composer, as the model menu
// does. Left open, it got the first words of that message in its search box.
async function mbUse(model,button){
  if(!mbBusy(button,'Switching…')) return;
  const r=await takeModel(mbOwnName(model)); if(!r) return; // another choice came after this one
  if(r.error){ mbToast(mbWhy(r.error),true); mbRenderDownloads(); mbRerender(); return; }
  if(mbIsOpen()) closeModels();
  input.focus();
}
// The same file, run by the other engine. Nothing is downloaded, and the same press takes it back.
async function mbRunWith(model){
  const key=mbKey(model), to=isBig(model)?'ollama':'magnitude', label=modelTitle(model), since=mm.changes, redraw=()=>{ mbRerender(); refreshModelMenu(); };
  if(mb.moving.has(key)) return;
  mb.moving.add(key); redraw();
  try{
    const r=await api('/api/models/engine',{model,engine:to});
    mb.moving.delete(key);
    if(r.settings) adoptSettings(r.settings,since);
    mbTakeInstalled(r); await loadModelCatalog(); redraw(); memPoll(); refreshContextMeter();
    mbToast((to==='ollama'?'Ollama':'Magnitude')+' runs '+label+' from now on.');
  }catch(e){ mb.moving.delete(key); redraw(); mbToast(e.message||'Couldn’t switch. Try again.',true); }
}
// Deleting the selected model is allowed: the gateway goes on with another one on this computer, or
// with none when that was the last. Which one is the gateway's to say, and is then kept to.
function mbAfterDelete(spec){ return mb.after&&mbKey(mb.after.active)===mbKey(spec)?mb.after.next:null; }
function mbDeleteNote(spec){
  if(mbKey(state.settings.model)!==mbKey(spec)) return '';
  const next=mbAfterDelete(spec);
  if(next===null) return ' It’s the selected model, so Cagentic goes on with another one on this computer.';
  return next?' It’s the selected model, so Cagentic goes on with '+modelTitle(next)+'.':' It’s the selected model and the only one here that can chat, so you’ll need another to keep chatting.';
}
async function mbSwitched(done,model){
  adoptModel(model); refreshContextMeter();
  await Promise.all([mbRefreshSettings(),loadModelCatalog()]);
  mbRerender(); mbRenderDownloads();
  mbToast(done+(model?' Now using '+modelTitle(model)+'.':' Choose another model to keep chatting.'));
}
function mbDelete(model){
  model=mbOwnName(model);
  const label=modelTitle(model), row=mbInstalledRow(model), then=mbAfterDelete(model)||'';
  // Others may use the Ollama of another computer, and it is their model as well.
  const at=!isBig(model)&&(((state.settings.providers||{}).ollama)||{}).elsewhere?'the computer Ollama runs on':'this computer';
  const stays=row&&(row.shared||[]).length?[]:((row&&row.also)||[]).map(modelTitle); // with Magnitude it goes under all of them
  showConfirm((stays.length?'This frees no space: '+stays[0]+' is the same file under another name.':(row&&row.size?'This frees '+fmtSize(row.size)+(at==='this computer'?'':' on '+at)+'.':'It is removed from '+at+'.')+(row&&row.again===false?' If it was made on this computer, it can’t be downloaded again.':' You can download it again later.'))+mbDeleteNote(model),async()=>{
    const since=mm.changes, key=mbKey(model), redraw=()=>{ mbRerender(); mbRenderDownloads(); refreshModelMenu(); };
    const forNew=mbKey(state.settings.default_model)===key;
    // A model has to leave the memory first, and its files are large: seconds in which the row stood
    // there with Load, Use and Delete, as if nothing had been pressed.
    mb.deleting.add(key); redraw();
    try{
      const r=await api('/api/models/delete',{model,then});
      mb.deleting.delete(key);
      if(r.settings) adoptSettings(r.settings,since);
      mbTakeInstalled(r); redraw(); memPoll(); // or it is counted among the loaded ones for seconds
      const first=forNew&&r.settings&&r.settings.default_model;
      if(r.switched) mbSwitched('Deleted '+label+'.',r.model); else mbToast('Deleted '+label+'.'+(first?' New chats begin with '+modelTitle(first)+' now.':''));
    }catch(e){ mb.deleting.delete(key); redraw(); mbToast(e.message||'Couldn’t delete the model. Try again.',true); }
  },{title:'Delete '+label+'?',ok:'Delete'});
}
async function mbRefreshSettings(){
  const since=mm.changes;
  try{ adoptSettings(await api('/api/settings'),since); refreshModelMenu(); }catch(e){}
}
function mbToast(text,isErr){
  if(!mbIsOpen()){ toast(text,isErr); return; }
  let t=$('#mbToast');
  // In the panel, not the window: at the window's bottom edge it lay over the downloads.
  if(!t){ t=document.createElement('div'); t.id='mbToast'; t.className='mb-toast'; t.setAttribute('role','status'); t.setAttribute('aria-live','polite'); $('#mbPanel').appendChild(t); }
  t.textContent=text; const time=toastTime(t,isErr?8000:3200);
  t.classList.toggle('err',!!isErr); t.classList.remove('show'); void t.offsetWidth; t.classList.add('show');
  clearTimeout(t._h); t._h=setTimeout(()=>t.classList.remove('show'),time);
}

// The field's own clear button, in place of the browser's (which was the one
// native-looking control in the dialog). It fires the same input event typing does.
$('#mbDetail').addEventListener('click',e=>{
  if(!e.target.closest('[data-magnitude]')) return;
  const field=$('#mbSearch'); field.value='magnitudedev'; field.dispatchEvent(new Event('input',{bubbles:true})); field.focus();
});
$('#mbSearch').addEventListener('input',e=>$('#mbSearchClear').classList.toggle('hidden',!e.target.value));
$('#mbSearchClear').onmousedown=e=>e.preventDefault(); // who was writing goes on, with a phone's keyboard still up
$('#mbSearchClear').onclick=()=>{
  const field=$('#mbSearch'); field.value=''; field.dispatchEvent(new Event('input',{bubbles:true})); field.focus();
};

// -- downloads --
async function mbPoll(){
  clearTimeout(mb.pollTimer); const seq=++mb.pullSeq; let pulls=null;
  try{ pulls=(await apiNewest('pulls','/api/models/pulls',mem.patience)).pulls; }catch(e){} // nothing new, so ask again later
  if(seq===mb.pullSeq) mbTakePulls(pulls);
}
// Download, Cancel and the cross show at once. With the app busy nothing changed for seconds, and
// people pressed again. Until the gateway has answered, the press goes over whatever its list says.
async function mbPress(model,press,path,body){
  const key=mbKey(model); mb.pressed.set(key,press); mbTakePulls(null);
  let r=null, error=null;
  try{ r=await api(path,body); }catch(e){ error=e; }
  if(mb.pressed.get(key)===press) mb.pressed.delete(key);
  mbTakePulls(r&&r.pulls,r&&press.row?key:'');
  if(error){ mbToast(mbWhy(error),true); mbPoll(); }
  return r;
}
function mbPressed(pulls){
  const press=p=>mb.pressed.get(mbKey(p.model))||{};
  const asked=[...mb.pressed.values()].map(p=>p.row).filter(row=>row&&!pulls.some(p=>mbKey(p.model)===mbKey(row.model)&&p.state==='running'&&!p.waiting));
  return [...asked,...pulls.filter(p=>!press(p).gone&&!asked.some(row=>mbKey(row.model)===mbKey(p.model))).map(p=>press(p).stop?{...p,stopping:true}:p)];
}
function mbTakePulls(pulls,asked=''){
  clearTimeout(mb.pollTimer); ++mb.pullSeq;
  const before=mb.said; mb.said=pulls||before; mb.pulls=mbPressed(mb.said);
  const running=mb.pulls.some(p=>p.state==='running');
  try{
    for(const p of mb.said){
      const key=mbKey(p.model), was=before.find(b=>mbKey(b.model)===key);
      if(p.state!=='running'&&(key===asked||was&&was.state==='running')) mbEnded(p);
      else if(p.state!=='running'&&was&&was.state==='cancelled'&&was.status!==p.status) mbAfterCancel(p);
      else if(p.usable&&p.state==='running'&&!(was&&was.usable)){ mbRefreshInstalled(); mbRefreshSettings(); } // in every list from here on
    }
    mb.pulls=mb.pulls.filter(mbPullStands);
    // Re-render only when a download starts, ends or says something new after it ended; while one
    // runs its bar is moved in place, so a 700ms poll never steals focus or hover.
    const shape=mb.pulls.map(p=>[p.model,p.state,p.state==='running'?[!!p.stopping,!!p.waiting,!!p.usable,p.ollama,p.problem].join():p.status,p.error,p.warning].join('\u0000')).join('\u0001');
    if(shape!==mb.shape){ mb.shape=shape; mbRenderDownloads(); mbRerender(); mbRecheckFiles(); }
    else { mbUpdateProgress(); mbPaintPulls(); }
    mbTellInterrupted(); mbLookAgain();
  }finally{
    const clearing=mb.said.some(p=>p.state==='cancelled'&&(/…$/.test(p.status)||Date.now()-mb.stoppedAt<10000));
    // In a window nobody sees, only a download is followed, and not every step of it (see lookAtModels).
    const away=document.hidden;
    if(running||clearing||mbIsOpen()&&!away) mb.pollTimer=setTimeout(mbPoll,away?5000:running?700:clearing?1500:4000);
  }
}
// "Ready to use" stops being true when the model is deleted, here or in a terminal; the server
// lists the finished download for a few minutes more. One that was cancelled is just gone: a row
// that says so had to be cleared away by the person who had pressed Cancel.
function mbPullStands(p){
  if(p.state==='cancelled') return mbNotGone(p);
  return p.state!=='done'||!mb.known||!mb.ollamaUp||mb.settling.has(mbKey(p.model))||mbInstalledSet().has(mbKey(p.model));
}
// Except when it isn't gone: a terminal goes on with the same download, or the last byte had arrived
// a moment before. The gateway finds that out after it has answered Cancel.
function mbNotGone(p){ return p.state==='cancelled'&&!/^Cancelled(?:\. (?:Nothing was kept\.|Removing .*…))?$/.test(p.status); }
function mbAfterCancel(p){
  if(!mbNotGone(p)&&p.state!=='done') return;
  if(!mbIsOpen()) toast(modelTitle(p.model)+': '+p.status);
  mbRefreshInstalled();
}
// The row in the window tells how a download ended, and so does the one on the first screen. A message is
// for when nobody is looking at either.
async function mbEnded(p){
  const name=modelTitle(p.model), look={label:'Show why',run:()=>openModels()}, told=mbIsOpen()||!!$('#firstModel')&&!_visibleDialog();
  const waited=!state.settings.model&&_queue.length; // what was written goes out now, which says it all
  if(p.state==='cancelled'&&!mbNotGone(p)) mbToast('Stopped downloading '+name+'.');
  if(mbNotGone(p)) mbAfterCancel(p);
  if(p.state==='error'&&!told){ toast('Couldn’t download '+name+'.',true,look); $('#appToast')._about='download'; }
  else if(p.state==='error'&&!mbIsOpen()) $('#responseStatus').textContent='Couldn’t download '+name+'.'; // for whoever hears the screen
  if(p.state!=='done') return;
  // It isn't in the list of installed models yet, and its button would say Download again.
  mb.settling.add(mbKey(p.model));
  if(isBig(p.model)&&!mem.big) await memPoll();  // the first one brings the program that runs it
  await mbRefreshInstalled(); await mbRefreshSettings();
  mb.settling.delete(mbKey(p.model)); mbRenderDownloads(); mbRerender();
  if(p.warning){ if(!told) toast(name+' is downloaded, but can’t run here.',true,look); return; }
  const chats=(mbInstalledRow(p.model)||{}).can_chat!==false;
  if(!state.settings.model&&chats) await takeModel(mbOwnName(p.model)); // nobody else to answer
  // Chosen while it was tried out: "is ready" stood beside "Loading 14s" in the header.
  const inUse=/^(?:loading|loaded)$/.test(modelState(state.settings.model).kind);
  if(mbKey(state.settings.model)===mbKey(p.model)){ if((!waited||mbIsOpen())&&!inUse) mbToast(name+' is downloaded.'); }
  else if(!mbIsOpen()) toast(name+' is downloaded.',false,chats?{label:'Use',run:()=>switchModel(mbOwnName(p.model))}:null);
}
function mbPercent(p){ return p.total?Math.min(100,Math.floor(p.completed/p.total*100)):0; }
function mbLeft(seconds){
  if(!(seconds>0)) return '';
  // In steps of five minutes, then ten: to the minute, it said another number every few seconds.
  const min=Math.round(seconds/60), step=min<10?1:min<58?5:10, about=Math.round(min/step)*step;
  return min<1?'less than a minute left':'about '+(about<60?about+' min':Math.floor(about/60)+' h'+(about%60?' '+about%60+' min':''))+' left';
}
// What a download is doing: how far it is, how fast, how much longer. Before its size is known, and
// once everything has arrived, it is the step it is at; while it waits (for the internet, for its next
// try, for Ollama), what for.
function mbProgress(p){
  if(p.stopping) return 'Stopping…';
  const all=fmtSize(p.total), unit=all.slice(all.indexOf(' ')), done=fmtSize(p.completed)||'0'+unit;
  const far=p.total?(done.endsWith(unit)?done.slice(0,-unit.length):done)+' of '+all:'';
  if(p.waiting) return (far&&p.completed<p.total?far+'. ':'')+p.status;
  if(!far||p.completed>=p.total||!/^Downloading/.test(p.status)) return p.status;
  return [far,p.stalled?'waiting for the connection':p.rate?fmtSize(p.rate)+'/s':'',p.stalled?'':mbLeft(p.eta)].filter(Boolean).join(' \u00b7 ');
}
function mbShort(p){ return p.waiting?'Waiting':p.total?mbPercent(p)+'%':'Starting'; }
function mbUpdateProgress(){
  for(const p of mb.pulls){
    if(p.state!=='running') continue;
    const pct=mbPercent(p), text=mbProgress(p);
    document.querySelectorAll('#modelsModal [data-model],#firstModel [data-model]').forEach(el=>{
      if(mbKey(el.dataset.model)!==mbKey(p.model)) return;
      const bar=el.querySelector('i'); if(bar) bar.style.width=pct+'%';
      el.setAttribute('aria-valuenow',pct);
      el.classList.toggle('indeterminate',!p.total&&!p.waiting);
      const label=el.querySelector('b'); if(label) label.textContent=mbShort(p);
      const meta=el.closest('.mb-dl')?.querySelector('.mb-dl-meta');
      if(meta&&meta.textContent!==text) meta.textContent=text;
    });
  }
}
// Outside the window, downloads show on the sidebar's Models button and in the model menu. The badge
// was a bare "1", which said that something was going on and not how far it was.
function mbPaintPulls(){
  // One that is here and only tried out, minutes with a big one, was "Downloading … 100%", and it
  // lifted the next download to 80% with its first byte.
  const goes=mb.pulls.filter(p=>p.state==='running'), trying=goes.find(p=>p.usable), running=goes.filter(p=>!p.usable);
  const failed=mb.pulls.filter(p=>p.state==='error'), cant=mb.pulls.filter(p=>p.warning), ready=mb.pulls.filter(p=>p.state==='done'&&!p.warning);
  const total=running.reduce((a,p)=>a+p.total,0), pct=total?Math.floor(running.reduce((a,p)=>a+p.completed,0)/total*100)+'%':'';
  const is=p=>modelTitle(p.model);
  // Two that failed over night were one here, and the other one was a surprise in the window.
  const ended=(rows,one,more=one)=>rows.length>1?rows.length+' models '+more:rows.length?is(rows[0])+' '+one:'';
  const one=running.length===1?(running[0].waiting?is(running[0])+' waits to go on':'Downloading '+is(running[0])):running.length?'Downloading '+running.length+' models'
    :ended(failed,'wasn’t downloaded','weren’t downloaded')||ended(cant,'can’t run here')||(trying?is(trying)+': '+trying.status:ended(ready,'is ready to use','are ready to use'));
  const text=one&&running.length&&pct?one+' \u00b7 '+pct:one, badge=$('#sidebarPullBadge'), strip=$('#mmPulls');
  // One number for two of them goes backwards, with the second one's start and with the first one's end.
  const short=running.length>1?running.length+' downloads':running.length?pct||'\u2026':failed.length?'Failed':cant.length?'Can’t run':trying?'Checking':ready.length?'Downloaded':'';
  badge.classList.toggle('hidden',!short); if(badge.textContent!==short) badge.textContent=short;
  if(state.settings&&!state.settings.model) paintModelState();
  $('#sidebarModelsBtn').title=text;
  strip.classList.toggle('hidden',!text); if(strip.textContent!==text) strip.textContent=text;
}
// Somebody lets a download run over night and finds that Windows restarted. The only word about it was
// in the Models window. It is said once for each start of the app; the button in the sidebar keeps
// saying "Failed" until it is dismissed there or tried again.
function mbTellInterrupted(){
  const rows=mb.pulls.filter(p=>p.interrupted&&p.state==='error');
  if(!rows.length||!state.bootReady||mbIsOpen()||$('#firstModel')) return; // the first screen shows it
  const start=String([..._gatewayToken].reduce((sum,c)=>(sum*31+c.charCodeAt(0))|0,7)); // a new key each start; not the key itself
  try{ if(localStorage.getItem('cagentic_told_interrupted')===start) return; localStorage.setItem('cagentic_told_interrupted',start); }catch(e){}
  if(rows.length>1) toast(rows.length+' downloads didn’t finish, because Cagentic was closed.',true,{label:'Show',run:()=>openModels()});
  else toast(modelTitle(rows[0].model)+' didn’t finish downloading, because Cagentic was closed.',true,{label:'Try again',run:()=>mbStartPull(rows[0].model,rows[0].label)});
  $('#appToast')._about='download';
}
function mbRenderDownloads(){
  const box=$('#mbDownloads'); if(!box) return;
  mbPaintPulls();
  box.classList.toggle('hidden',!mb.pulls.length);
  mbDraw(box,mb.pulls.map(mbDownloadRow).join(''));
  mbBindDownloads(box);
  // The first screen follows the same download, and so does what the message box says.
  if(state.settings?.model) drawFirstModel(); else { syncModelNeed(); renderQueue(); }
}
// The addresses in a reason are links, and "its page" is the model's: people were sent to a page
// without being told which.
function mbReason(text,model){
  const link=(to,words)=>'<a class="mb-linkbtn" href="'+esc(to)+'" target="_blank" rel="noopener noreferrer">'+words+'</a>';
  const hub=/^(?:hf\.co|huggingface\.co)\/([^/:]+\/[^/:]+)/i.exec(model), html=esc(text).replace(/\b(?:huggingface\.co|ollama\.com)\/[\w/-]+/g,at=>link('https://'+at,at));
  return hub?html.replace(/\bits page\b/i,words=>link('https://huggingface.co/'+hub[1],words)):html;
}
function mbDownloadRow(p){
  const running=p.state==='running', name=modelTitle(p.model), of='="'+esc(p.model)+'" aria-label="';
  const button=(act,text,cls='',says=text)=>'<button class="mb-btn'+cls+'" type="button" data-'+act+of+esc(says+' '+name)+'"'+(act==='pull'?' data-label="'+esc(name)+'"'+(p.blocked?' data-blocked':''):'')+'>'+text+'</button>';
  // Downloaded, but Ollama can't start it (a model newer than its llama.cpp): say why and offer
  // Delete, rather than a button whose first reply would fail. While that is being found out, a minute
  // with a big model, it is installed: too late to cancel, and good to use.
  // One that waits for Ollama needs that, and goes on by itself then: "Try now" could do nothing.
  const wait=p.ollama==='stopped'?ollamaAway(p.problem).button('mb-btn primary'):button('pull','Try now');
  const action=running?(p.stopping?'':p.usable?mbUseButton(p.model,true):(p.waiting?wait:'')+button('cancel','Cancel',' quiet')):p.state==='done'?(p.warning?button('delete','Delete'):mbUseButton(p.model,true))
    :p.state==='cancelled'?(mbInstalledRow(p.model)?button('delete','Delete'):''):p.blocked?button('pull','Download anyway'):p.can_retry===false?button('find','Pick another','','Pick another instead of'):button('pull','Try again');
  return '<div class="mb-dl mb-dl-'+esc(p.state)+(p.warning?' mb-dl-warn':'')+'" data-row="'+esc(p.model)+'"><div class="mb-dl-top"><span class="mb-dl-name" title="'+esc(p.model)+'">'+esc(name)+'</span>'+
    '<span class="mb-dl-meta">'+(running?esc(mbProgress(p)):mbReason(p.state==='error'?(p.error||p.status):(p.warning||p.status),p.model))+'</span>'+
    '<span class="mb-dl-actions">'+action+(running?'':'<button class="icon-btn mb-dl-x" type="button" data-dismiss'+of+'Dismiss '+esc(name)+'" title="Dismiss"><svg class="ico" aria-hidden="true"><use href="#i-close"/></svg></button>')+'</span></div>'+
    (running?'<div class="mb-bar'+(p.total||p.waiting?'':' indeterminate')+'" data-model="'+esc(p.model)+'" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="'+mbPercent(p)+'" aria-label="'+esc(name)+'"><i style="width:'+mbPercent(p)+'%"></i></div>':'')+
    // The exact words, for searching or a bug report; the sentence above is for reading.
    (p.state==='error'&&p.detail?'<details class="mb-dl-raw"><summary>Technical details</summary><code>'+esc(p.detail)+'</code></details>':'')+'</div>';
}
function mbBindDownloads(box){
  box.querySelectorAll('[data-cancel]').forEach(b=>b.onclick=()=>mbCancel(b.dataset.cancel));
  box.querySelectorAll('[data-dismiss]').forEach(b=>b.onclick=()=>mbDismiss(b.dataset.dismiss));
  box.querySelectorAll('[data-find]').forEach(b=>b.onclick=()=>findModel(b.dataset.find,true));
  mbBindActions(box);
}
// Cancelling deletes what has arrived, so past a gigabyte it takes a second yes.
function mbCancel(model){
  const p=mbPull(model), name=modelTitle(model);
  const stop=()=>{ mb.stoppedAt=Date.now(); mbPress(model,{stop:true},'/api/models/pull/cancel',{model}); };
  if(!p||p.completed<1e9){ stop(); return; }
  showConfirm(fmtSize(p.completed)+' has arrived so far. Stopping deletes it, and a new download starts from the beginning.',stop,
    {title:'Stop downloading '+name+'?',ok:'Stop download',cancel:'Keep downloading'});
}
function mbDismiss(model){ mbPress(model,{gone:true},'/api/models/pull/dismiss',{model}); }

// -- wiring --
$('#modelsClose').onclick=closeModels;
$('#modelsModal').addEventListener('click',e=>{ if(e.target.id==='modelsModal') closeModels(); });

$('#sidebarModelsBtn').onclick=()=>openModels();
$('#mmPulls').onclick=()=>openModels();
document.querySelectorAll('.mb-tab').forEach(b=>b.onclick=()=>mbSelectTab(b.dataset.tab));
$('.mb-tabs').addEventListener('keydown',e=>{
  const tabs=[...document.querySelectorAll('.mb-tab')], at=tabs.findIndex(t=>t.dataset.tab===mb.tab);
  const to={ArrowRight:at+1,ArrowLeft:at-1,Home:0,End:-1}[e.key], next=tabs[(to+tabs.length)%tabs.length];
  if(!next) return;
  e.preventDefault(); mbSelectTab(next.dataset.tab,{focus:false}); next.focus();
});
function mbSearchNow(go){ clearTimeout(mb.searchTimer); mb.goTo=go||''; return mb.tab==='hf'?mbSearchHf():mbSearchLibrary(); }
// Esc goes back one step: on a narrow window an opened model covers the list it came from.
function mbEsc(){
  if($('#modelsModal .mb-card').classList.contains('mb-show-detail')&&getComputedStyle($('#mbList')).display==='none') mbBack(); else closeModels();
}
$('#mbSearch').addEventListener('input',e=>{
  const v=e.target.value, pasted=/^insertFrom(?:Paste|Drop)$/.test(e.inputType||'');
  // A pasted link or command names one model in one place, so it goes there and opens it. The box it
  // was pasted into keeps what it had. Of an installed model it is a filter like any other.
  if(pasted&&!(mb.tab==='installed'&&mb.installed.some(m=>mbMatches(m,v)))){
    const at=mbRead(v), home=at.hub?'hf':at.name&&/\bollama\b/i.test(v)?'library':mb.tab;
    if(home!==mb.tab){ mb.query[home]=v; mbSelectTab(home,{go:'paste'}); return; }
  }
  mb.query[mb.tab]=v; delete mb.lent[mb.tab];
  if(mb.tab==='installed'){ mbShowInstalled(); return; }
  mb.selected=null; $('#modelsModal .mb-card').classList.remove('mb-show-detail');
  clearTimeout(mb.searchTimer); mb.goTo='';
  if(pasted) mbSearchNow('paste');
  else mb.searchTimer=setTimeout(mbSearchNow, mb.tab==='hf'?350:80);
});
// As in the menu: wherever one clicked last, what is typed looks for a model.
$('#modelsModal').addEventListener('keydown',e=>{
  if(mb.tab!=='recommended'&&!inUse(e.target,FIELDS)&&typesText(e)) $('#mbSearch').focus({keyboard:true});
});
$('#mbSearch').addEventListener('keydown',e=>{
  if(e.key==='Escape') e.preventDefault(); // the browser would empty the box on the way out
  if(e.key==='Enter'&&!e.isComposing&&(mb.tab==='hf'||mb.tab==='library')){ e.preventDefault(); mbSearchNow('enter'); return; }
  // Installed has a hidden button above its rows, and rows that aren't buttons: neither takes the focus.
  if(e.key==='ArrowDown'){ const row=$('#mbList [data-row]'), other=$('#mbList .mb-empty button'); if(row||other) e.preventDefault(); if(row) mbIntoRow(row); else if(other) other.focus(); }
});
function mbIntoRow(row,same){
  ((same&&row.querySelector(same))||(row.tagName!=='BUTTON'&&row.querySelector('button:not(.hidden, .mb-unfold)'))||row).focus();
}
// How far a key goes in a list of models.
const LIST_KEYS={ArrowDown:1,ArrowUp:-1,PageDown:7,PageUp:-7,End:1e6,Home:-1e6};
// Up and down move from row to row. In a row of buttons they stay on the same one.
$('#mbList').addEventListener('keydown',e=>{
  const by=LIST_KEYS[e.key]; if(!by) return;
  const rows=[...$('#mbList').querySelectorAll('[data-row]')], row=document.activeElement.closest('[data-row]'), at=rows.indexOf(row);
  if(at<0) return; e.preventDefault();
  if(e.key==='ArrowUp'&&at===0){ $('#mbSearch').focus({keyboard:true}); return; }
  mbIntoRow(rows[Math.max(0,Math.min(rows.length-1,at+by))],['.mb-dots','.mb-unfold'].find(s=>document.activeElement.matches(s)));
});
$('#mbSort').addEventListener('change',e=>{ mb.sort=e.target.value; mb.selected=null; $('#modelsModal .mb-card').classList.remove('mb-show-detail'); mbSearchHf(); });
$('#mbOrder').addEventListener('change',e=>{ mb.order=e.target.value; mbShowInstalled(); });
// Pick up downloads that were started before this page loaded (another tab,
// or a reload mid-download) so their progress is never invisible.
mbPoll();


try{
  state.voiceName=localStorage.getItem('cagentic_voice')||'';
  if(localStorage.getItem('cagentic_voiceout')==='1') toggleVoiceOut();
}catch(e){}

voiceWire();
syncSidebarUI();
syncComposerState();
boot();
