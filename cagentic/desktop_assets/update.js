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
 *
 * window.cagenticUpdate.notice(text) is a second card in the same place, for what is wrong with
 * the settings this run started with. It stays until it is closed, or Settings are opened from it.
 *
 * window.cagenticUpdate.ask(question) is the question before a quit or a restart that would throw a
 * download away. Windows' own box could only say "OK" and "Cancel", and "Cancel" beside a download
 * says the opposite of what it does.
 */
(function () {
  'use strict';
  if (window.cagenticUpdate) return;

  var STYLE = [
    '#cagentic-cards{position:fixed;left:12px;z-index:2147483000;width:236px;',
    'display:flex;flex-direction:column;gap:8px}',
    '#cagentic-cards>div{position:relative;box-sizing:border-box;padding:12px;',
    'border:1px solid var(--border-h,var(--border,#333));',
    'border-radius:10px;background:var(--panel-bg,var(--bg,#000));color:var(--text,#ededed);',
    'font:13px/1.4 var(--sans,system-ui,sans-serif);box-shadow:var(--shadow-lg,0 12px 32px rgba(0,0,0,.4));',
    'animation:cagentic-update-rise .32s cubic-bezier(.16,1,.3,1) both}',
    '@keyframes cagentic-update-rise{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}',
    '#cagentic-cards .cu-title{margin:0 22px 10px 0;font-weight:500;overflow-wrap:anywhere}',
    '#cagentic-cards .cu-note{margin:-4px 0 10px;color:var(--text-dim,#8f8f8f);font-size:12px}',
    '#cagentic-cards .cu-note a{color:inherit;text-decoration:underline;text-underline-offset:2px;cursor:pointer}',
    '#cagentic-cards button.cu-primary{width:100%;height:32px;border:0;border-radius:8px;cursor:pointer;',
    'background:var(--text,#ededed);color:var(--bg,#000);font:500 13px var(--sans,system-ui,sans-serif)}',
    '#cagentic-cards button.cu-primary:hover{opacity:.9}',
    '#cagentic-cards button.cu-close{position:absolute;top:8px;right:8px;width:22px;height:22px;border:0;',
    'border-radius:6px;background:transparent;color:var(--text-dim,#8f8f8f);cursor:pointer;font-size:15px;line-height:1}',
    '#cagentic-cards button.cu-close:hover{background:var(--surface-2,rgba(255,255,255,.07));color:var(--text,#ededed)}',
    '#cagentic-update .cu-bar{height:4px;border-radius:99px;overflow:hidden;background:var(--surface-2,rgba(255,255,255,.08))}',
    '#cagentic-update .cu-bar>span{display:block;height:100%;background:var(--text,#ededed);transition:width .3s ease}',
    '#cagentic-update .cu-error{color:var(--hot,#d98a87)}',
    '@media (prefers-reduced-motion:reduce){#cagentic-cards>div{animation:none}}'
  ].join('');

  var hideTimer = null;

  function api() { return window.pywebview && window.pywebview.api; }
  function call(name) { var a = api(); if (a && a[name]) a[name](); }

  function card(id) {
    var el = document.getElementById(id);
    if (!el) {
      var cards = document.getElementById('cagentic-cards');
      if (!cards) {
        var style = document.createElement('style');
        style.textContent = STYLE;
        document.head.appendChild(style);
        cards = document.createElement('div');
        cards.id = 'cagentic-cards';
        document.body.appendChild(cards);
      }
      el = document.createElement('div');
      el.id = id;
      el.setAttribute('role', 'status');
      el.setAttribute('aria-live', 'polite');
      cards.appendChild(el);
    }
    // Above the buttons at the foot of the sidebar: it lay on top of Settings.
    var foot = document.querySelector('.sidebar-foot');
    var top = foot && foot.offsetHeight ? foot.getBoundingClientRect().top : 0;
    el.parentNode.style.bottom = (top ? window.innerHeight - top + 8 : 64) + 'px';
    return el;
  }

  function remove(id) {
    var el = document.getElementById(id);
    if (el) el.remove();
  }

  function closeButton(label, then) {
    var x = text('button', 'cu-close', '×');
    x.type = 'button';
    x.title = label;
    x.setAttribute('aria-label', label);
    x.onclick = then;
    return x;
  }

  function notice(message) {
    if (!message) { remove('cagentic-notice'); return; }
    var el = card('cagentic-notice');
    el.textContent = '';
    var done = function () { remove('cagentic-notice'); call('dismiss_notice'); };
    el.appendChild(closeButton('Dismiss', done));
    el.appendChild(text('p', 'cu-title', message));
    if (typeof openSettings === 'function') {
      var go = text('button', 'cu-primary', 'Open Settings');
      go.type = 'button';
      go.onclick = function () { done(); openSettings('models'); };
      el.appendChild(go);
    }
  }

  // Python sends the question again every few seconds with the newest numbers, and null once it is
  // settled. Answers go back through pywebview.api.answer_quit.
  function ask(question) {
    var el = document.getElementById('cagentic-quit');
    if (!question) {
      if (el) {
        document.removeEventListener('keydown', askKeys, true);
        closeDialog(el);
        el.remove();
      }
      return true;
    }
    if (!el) {
      // The page's own dialog, down to its classes, so that it looks and behaves like the others.
      el = document.createElement('div');
      el.id = 'cagentic-quit';
      el.className = 'modal hidden';
      el.setAttribute('role', 'alertdialog');
      el.setAttribute('aria-modal', 'true');
      el.setAttribute('aria-labelledby', 'cagentic-quit-title');
      el.setAttribute('aria-describedby', 'cagentic-quit-text');
      var box = document.createElement('div');
      box.className = 'modal-card sm';
      var parts = {};
      ['head', 'body', 'foot'].forEach(function (name) {
        parts[name] = document.createElement('div');
        parts[name].className = 'modal-' + name;
        box.appendChild(parts[name]);
      });
      var title = text('span', 'modal-title', '');
      title.id = 'cagentic-quit-title';
      parts.head.appendChild(title);
      var message = text('p', 'modal-msg', '');
      message.id = 'cagentic-quit-text';
      parts.body.appendChild(message);
      [['cagentic-quit-no', 'btn-ghost', false], ['cagentic-quit-yes', 'btn-danger', true]].forEach(function (b) {
        var button = text('button', b[1], '');
        button.id = b[0];
        button.type = 'button';
        button.onclick = function () { answer(b[2]); };
        parts.foot.appendChild(button);
      });
      el.onclick = function (e) { if (e.target === el) answer(false); };
      el.appendChild(box);
      document.body.appendChild(el);
      document.addEventListener('keydown', askKeys, true);
      openDialog(el, '#cagentic-quit-no');
    }
    [['title', question.title], ['text', question.message], ['no', question.no], ['yes', question.yes]]
      .forEach(function (p) {
        var part = document.getElementById('cagentic-quit-' + p[0]);
        if (part.textContent !== p[1]) part.textContent = p[1];
      });
    return true;
  }

  function askKeys(e) {
    // Before the page's own shortcuts, where Escape can also mean "stop the reply".
    if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); answer(false); }
  }

  function answer(yes) {
    ask(null);
    var a = api();
    if (a && a.answer_quit) a.answer_quit(yes);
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
    // Settings > About has a place set aside for this; the older single-pane dialog did not.
    var body = document.getElementById('stUpdatesHost') || document.querySelector('#settingsModal .modal-body');
    if (!body) return;
    var row = document.getElementById('cu-settings');
    if (!row) {
      row = document.createElement('div');
      row.id = 'cu-settings';
      row.className = 'st-row';
      var side = document.createElement('div');
      side.className = 'st-label';
      var label = text('span', '', '');
      label.id = 'cu-settings-text';
      side.appendChild(label);
      side.appendChild(text('small', '', 'Cagentic checks for a new version when it opens and every six hours.'));
      var btn = text('button', 'st-btn', '');
      btn.id = 'cu-settings-btn';
      btn.type = 'button';
      row.appendChild(side);
      row.appendChild(btn);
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
      waiting: ' · ' + (s && s.version) + ' installs ' + ({
        download: 'when your model has finished downloading',
        reply: 'when Cagentic has finished its reply'
      }[s && s.reason] || 'when your terminal sessions close'),
      restarting: ' · restarting to finish…',
      error: ' · couldn’t update'
    }[step] || '';
    label2.textContent = version + status;
    var busy = step === 'checking' || step === 'downloading' || step === 'waiting' || step === 'restarting';
    btn2.disabled = busy;
    // Primary only when there is something to install, as AnyGear's Settings row does.
    btn2.className = step === 'available' ? 'st-btn primary' : 'st-btn';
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
    if (!step || step === 'idle') { remove('cagentic-update'); return; }
    var el = card('cagentic-update');
    el.textContent = '';
    el.dataset.step = step;

    if (step === 'available') {
      el.appendChild(closeButton('Remind me later', function () { call('dismiss_update'); }));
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
    // a terminal rather than ending that conversation (updater.py, enter_cli_session). And it
    // restarts the app, which would throw away a download or cut a reply short.
    if (step === 'waiting') {
      el.appendChild(text('p', 'cu-title', 'Cagentic ' + s.version + ' is ready'));
      el.appendChild(text('p', 'cu-note', 'It installs as soon as ' + ({
        download: 'your model has finished downloading',
        reply: 'Cagentic has finished its reply'
      }[s.reason] || 'you close Cagentic in your terminal') + ', then reopens here.'));
      if (s.reason === 'download') {
        var now = text('button', 'cu-primary', 'Restart now');
        now.type = 'button';
        now.onclick = function () { call('restart_now'); };
        el.appendChild(now);
      } else {
        el.lastChild.style.marginBottom = '0';
      }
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
      el.appendChild(closeButton('Dismiss', function () { call('dismiss_update'); }));
      el.appendChild(text('p', 'cu-title cu-error', 'Couldn’t update'));
      el.appendChild(text('p', 'cu-note', s.message ? s.message.charAt(0).toUpperCase() + s.message.slice(1) + '.' : ''));
      var again = text('button', 'cu-primary', 'Try again');
      again.type = 'button';
      again.onclick = function () { call('check_for_updates'); };
      el.appendChild(again);
    }
  }

  window.cagenticUpdate = { render: render, notice: notice, ask: ask };
})();
