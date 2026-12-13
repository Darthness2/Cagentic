/* The desktop app's update card: "Cagentic 0.3.0 is available — Update and restart".
 *
 * Injected by the desktop shell (cagentic/desktop.py) into the gateway page, rather than living
 * in app.js, because updates belong to the installed app: a browser tab on the same gateway has
 * nothing to update. It draws from the page's own design tokens (--bg, --text, --border, --sans),
 * so it takes on whatever theme the page is in without a stylesheet of its own to keep in step.
 *
 * Python drives it through window.cagenticUpdate.render(state); buttons call back through
 * window.pywebview.api. Same states and wording as AnyGear's updater. The same state also
 * drives an "Updates" row added to the Settings dialog.
 */
(function () {
  'use strict';
  if (window.cagenticUpdate) return;

  var STYLE = [
    '#cagentic-update{position:fixed;left:12px;bottom:64px;z-index:2147483000;width:236px;',
    'box-sizing:border-box;padding:12px;border:1px solid var(--border-h,var(--border,#333));',
    'border-radius:10px;background:var(--panel-bg,var(--bg,#000));color:var(--text,#ededed);',
    'font:13px/1.4 var(--sans,system-ui,sans-serif);box-shadow:var(--shadow-lg,0 12px 32px rgba(0,0,0,.4));',
    'animation:cagentic-update-rise .32s cubic-bezier(.16,1,.3,1) both}',
    '@keyframes cagentic-update-rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}',
    '#cagentic-update .cu-title{margin:0 22px 10px 0;font-weight:500}',
    '#cagentic-update .cu-note{margin:-4px 0 10px;color:var(--text-dim,#8f8f8f);font-size:12px}',
    '#cagentic-update .cu-note a{color:inherit;text-decoration:underline;text-underline-offset:2px;cursor:pointer}',
    '#cagentic-update button.cu-primary{width:100%;height:32px;border:0;border-radius:8px;cursor:pointer;',
    'background:var(--text,#ededed);color:var(--bg,#000);font:500 13px var(--sans,system-ui,sans-serif)}',
    '#cagentic-update button.cu-primary:hover{opacity:.9}',
    '#cagentic-update button.cu-close{position:absolute;top:8px;right:8px;width:22px;height:22px;border:0;',
    'border-radius:6px;background:transparent;color:var(--text-dim,#8f8f8f);cursor:pointer;font-size:15px;line-height:1}',
    '#cagentic-update button.cu-close:hover{background:var(--surface-2,rgba(255,255,255,.07));color:var(--text,#ededed)}',
    '#cagentic-update .cu-bar{height:4px;border-radius:99px;overflow:hidden;background:var(--surface-2,rgba(255,255,255,.08))}',
    '#cagentic-update .cu-bar>span{display:block;height:100%;background:var(--text,#ededed);transition:width .3s ease}',
    '#cagentic-update .cu-error{color:var(--hot,#d98a87)}',
    '@media (prefers-reduced-motion:reduce){#cagentic-update{animation:none}}'
  ].join('');

  var hideTimer = null;

  function api() { return window.pywebview && window.pywebview.api; }
  function call(name) { var a = api(); if (a && a[name]) a[name](); }

  function card() {
    var el = document.getElementById('cagentic-update');
    if (!el) {
      if (!document.getElementById('cagentic-update-style')) {
        var style = document.createElement('style');
        style.id = 'cagentic-update-style';
        style.textContent = STYLE;
        document.head.appendChild(style);
      }
      el = document.createElement('div');
      el.id = 'cagentic-update';
      el.setAttribute('role', 'status');
      el.setAttribute('aria-live', 'polite');
      document.body.appendChild(el);
    }
    return el;
  }

  function remove() {
    var el = document.getElementById('cagentic-update');
    if (el) el.remove();
  }

  function text(tag, cls, content) {
    var el = document.createElement(tag);
    if (cls) el.className = cls;
    el.textContent = content;
    return el;
  }

  // The Settings "Updates" row (AnyGear's Settings > Updates): the version, where the update
  // stands, and the one action that fits. Added here rather than in index.html for the same
  // reason as the card: a browser tab on the gateway has nothing to update.
  function settingsRow(s) {
    var body = document.querySelector('#settingsModal .modal-body');
    if (!body) return;
    var row = document.getElementById('cu-settings');
    if (!row) {
      row = document.createElement('div');
      row.id = 'cu-settings';
      var divider = document.createElement('hr');
      divider.className = 'settings-divider';
      row.appendChild(divider);
      row.appendChild(text('div', 'section-label', 'Updates'));
      var field = document.createElement('div');
      field.className = 'field row';
      var label = text('span', 'field-label', '');
      label.id = 'cu-settings-text';
      var btn = text('button', 'btn-ghost', '');
      btn.id = 'cu-settings-btn';
      btn.type = 'button';
      field.appendChild(label);
      field.appendChild(btn);
      row.appendChild(field);
      var hint = text('div', 'field-hint', 'Cagentic checks for a new version when it opens and every six hours.');
      row.appendChild(hint);
      body.appendChild(row);
    }
    var step = (s && s.step) || 'idle';
    var label2 = document.getElementById('cu-settings-text');
    var btn2 = document.getElementById('cu-settings-btn');
    var version = 'Cagentic ' + ((s && s.current) || '');
    var status = {
      checking: ' · checking…',
      current: ' · up to date',
      available: ' · ' + (s && s.version) + ' is available',
      downloading: ' · downloading ' + (s && s.version) + '…',
      waiting: ' · ' + (s && s.version) + ' installs when your terminal sessions close',
      restarting: ' · restarting to finish…',
      error: ' · couldn’t update'
    }[step] || '';
    label2.textContent = version + status;
    var busy = step === 'checking' || step === 'downloading' || step === 'waiting' || step === 'restarting';
    btn2.disabled = busy;
    // Primary only when there is something to install, as AnyGear's Settings row does.
    btn2.className = step === 'available' ? 'btn-primary' : 'btn-ghost';
    if (step === 'available' && s.can_install) {
      btn2.textContent = 'Update and restart';
      btn2.onclick = function () { call('install_update'); };
    } else if (step === 'available') {
      btn2.textContent = 'Get the update';
      btn2.onclick = function () { call('open_release_notes'); };
    } else {
      btn2.textContent = step === 'error' ? 'Try again' : 'Check for updates';
      btn2.onclick = function () { call('check_for_updates'); };
    }
  }

  function render(s) {
    try { settingsRow(s); } catch (e) { /* the card matters more than the row */ }
    clearTimeout(hideTimer);
    var step = s && s.step;
    if (!step || step === 'idle') { remove(); return; }
    var el = card();
    el.textContent = '';
    el.dataset.step = step;

    if (step === 'available') {
      var close = text('button', 'cu-close', '×');
      close.type = 'button';
      close.title = 'Later';
      close.setAttribute('aria-label', 'Remind me later');
      close.onclick = function () { call('dismiss_update'); };
      el.appendChild(close);
      el.appendChild(text('p', 'cu-title', 'Cagentic ' + s.version + ' is available'));
      var note = document.createElement('p');
      note.className = 'cu-note';
      var link = text('a', '', 'What’s new');
      link.onclick = function () { call('open_release_notes'); };
      note.appendChild(link);
      el.appendChild(note);
      var go = text('button', 'cu-primary', s.can_install ? 'Update and restart' : 'Get the update');
      go.type = 'button';
      go.onclick = function () { call(s.can_install ? 'install_update' : 'open_release_notes'); };
      el.appendChild(go);
      return;
    }
    if (step === 'downloading' || step === 'restarting') {
      el.appendChild(text('p', 'cu-title',
        step === 'restarting' ? 'Restarting to finish…' : 'Downloading ' + s.version + '…'));
      var bar = document.createElement('div');
      bar.className = 'cu-bar';
      bar.setAttribute('role', 'progressbar');
      var pct = step === 'restarting' ? 100 : (s.total ? Math.min(100, s.done / s.total * 100) : 0);
      bar.setAttribute('aria-valuenow', String(Math.round(pct)));
      var fill = document.createElement('span');
      fill.style.width = pct + '%';
      bar.appendChild(fill);
      el.appendChild(bar);
      return;
    }
    // The installer also replaces the terminal CLI, so it holds off while `cagentic` is open in
    // a terminal rather than ending that conversation (updater.py, enter_cli_session).
    if (step === 'waiting') {
      el.appendChild(text('p', 'cu-title', 'Cagentic ' + s.version + ' is ready'));
      el.appendChild(text('p', 'cu-note',
        'It installs as soon as you close Cagentic in your terminal, then reopens here.'));
      el.lastChild.style.marginBottom = '0';
      return;
    }
    if (step === 'checking') { el.appendChild(text('p', 'cu-title', 'Checking for updates…')); return; }
    if (step === 'current') {
      el.appendChild(text('p', 'cu-title', 'Cagentic is up to date'));
      el.lastChild.style.marginBottom = '0';
      hideTimer = setTimeout(function () { call('dismiss_update'); }, 4000);
      return;
    }
    if (step === 'error') {
      var x = text('button', 'cu-close', '×');
      x.type = 'button';
      x.setAttribute('aria-label', 'Dismiss');
      x.onclick = function () { call('dismiss_update'); };
      el.appendChild(x);
      el.appendChild(text('p', 'cu-title cu-error', 'Couldn’t update'));
      el.appendChild(text('p', 'cu-note', s.message ? s.message.charAt(0).toUpperCase() + s.message.slice(1) + '.' : ''));
      var again = text('button', 'cu-primary', 'Try again');
      again.type = 'button';
      again.onclick = function () { call('check_for_updates'); };
      el.appendChild(again);
    }
  }

  window.cagenticUpdate = { render: render };
})();
