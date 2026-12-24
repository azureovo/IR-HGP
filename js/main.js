/* IR-HGP project page — light-weight interactions (no dependencies). */
(function () {
  'use strict';

  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };

  /* 1. Video controls ------------------------------------------------------ */
  var reduceMotion = window.matchMedia &&
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  $$('.video-toggle').forEach(function (btn) {
    var video = document.getElementById(btn.dataset.video);
    if (!video) return;

    function paint(state) {
      btn.dataset.state = state;
      var playing = state === 'playing';
      btn.setAttribute('aria-label', playing ? 'Pause video' : 'Play video');
      var label = btn.querySelector('.vt-label');
      if (label) label.textContent = playing ? 'Pause' : 'Play';
    }

    btn.addEventListener('click', function () {
      if (video.paused) {
        var p = video.play();
        if (p && p.catch) p.catch(function () {});
        paint('playing');
      } else {
        video.pause();
        paint('paused');
      }
    });
    video.addEventListener('pause', function () { paint('paused'); });
    video.addEventListener('play', function () { paint('playing'); });

    if (reduceMotion) {
      video.removeAttribute('autoplay');
      video.pause();
      paint('paused');
    } else {
      video.muted = true;
      var attempt = video.play();
      if (attempt && attempt.then) {
        attempt.then(function () { paint('playing'); }).catch(function () { paint('paused'); });
      }
      paint('playing');
    }
  });

  /* 2. Copy BibTeX --------------------------------------------------------- */
  var copyBtn = $('#copy-bib');
  if (copyBtn) {
    var t;
    copyBtn.addEventListener('click', function () {
      var pre = $('#bibtex');
      if (!pre) return;
      var text = pre.textContent.trim();
      var done = function () {
        copyBtn.classList.add('copied');
        var old = copyBtn.textContent;
        copyBtn.textContent = 'Copied';
        window.clearTimeout(t);
        t = window.setTimeout(function () {
          copyBtn.classList.remove('copied');
          copyBtn.textContent = old;
        }, 1800);
      };
      var fallback = function () {
        var ta = document.createElement('textarea');
        ta.value = text;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.left = '-9999px';
        document.body.appendChild(ta);
        ta.select();
        try { document.execCommand('copy'); done(); } catch (e) {}
        document.body.removeChild(ta);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done, fallback);
      } else {
        fallback();
      }
    });
  }
})();
