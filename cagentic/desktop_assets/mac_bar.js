/* The Mac app's window has no title bar of its own, so the page's top row does what one does: it
 * moves the window, and a double click there makes it larger. macOS leaves the mouse to the page
 * wherever the page is, also behind a transparent title bar.
 *
 * Injected by the desktop shell (DesktopApp._title_bar_changed) into the start screen and the app
 * alike, again with every change; only the first one in a page does anything but tell the room.
 */
(function () {
  'use strict';
  if (window.cagenticBar) return;

  var HEIGHT = 56; // .hud-header in app.css, ROW_CENTRE in desktop_macos.py
  var USED = 'button,a,input,select,textarea,label,summary,[contenteditable],[tabindex="0"],' +
    '[role="button"],[role="option"],[role="menuitem"],[role="slider"],#conversationTitle';
  var down = null;

  function empty(e) {
    return e.button === 0 && e.clientY < HEIGHT && e.target.closest && !e.target.closest(USED);
  }
  function call(name) {
    var api = window.pywebview && window.pywebview.api;
    if (api && api[name]) api[name]();
  }

  document.addEventListener('mousedown', function (e) {
    down = empty(e) ? { x: e.clientX, y: e.clientY } : null;
  }, true);
  document.addEventListener('mouseup', function () { down = null; }, true);
  // Only once the mouse moves: a click beside an open menu or window still has to close it, and
  // macOS keeps the end of a drag to itself.
  document.addEventListener('mousemove', function (e) {
    if (!down) return;
    if (!(e.buttons & 1)) { down = null; return; }
    if (Math.abs(e.clientX - down.x) + Math.abs(e.clientY - down.y) < 3) return;
    down = null;
    call('drag_window');
  }, true);
  document.addEventListener('dblclick', function (e) {
    if (empty(e)) call('title_bar_double_click');
  }, true);

  window.cagenticBar = {
    room: function (px) { document.documentElement.style.setProperty('--lights', px + 'px'); }
  };
})();
