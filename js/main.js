/* IR-HGP project page — light-weight interactions (no dependencies). */
(function () {
  'use strict';

  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };

  var OBJECTS = {
    helmet: 'Helmet',
    musclecar: 'Musclecar',
    ficus: 'Ficus'
  };

  /* Segmented control helper ------------------------------------------------ */
  function bindSeg(root, initial, onChange) {
    if (!root) return;
    var buttons = $$('button[data-value]', root);
    buttons.forEach(function (btn) {
      btn.setAttribute('aria-pressed', btn.dataset.value === initial ? 'true' : 'false');
      btn.addEventListener('click', function () {
        buttons.forEach(function (b) {
          b.setAttribute('aria-pressed', b === btn ? 'true' : 'false');
        });
        onChange(btn.dataset.value);
      });
    });
  }

  /* 1. Qualitative comparison against the IRGS baseline -------------------- */
  var compare = { object: 'helmet' };
  var COMPARE_LIGHT = 'fireplace';

  function renderCompare() {
    var o = compare.object;
    var name = OBJECTS[o].toLowerCase();
    var gt = $('#cmp-gt');
    var sb = $('#slider-before');
    var sa = $('#slider-after');
    if (gt) {
      gt.src = 'assets/compare/' + o + '_' + COMPARE_LIGHT + '_gt.jpg';
      gt.alt = 'Ground truth rendering of the ' + name + ' under fireplace illumination.';
    }
    if (sb) {
      sb.src = 'assets/compare/' + o + '_' + COMPARE_LIGHT + '_irgs.jpg';
      sb.alt = 'IRGS baseline rendering of the ' + name + ' (left side of the slider).';
    }
    if (sa) {
      sa.src = 'assets/relight/' + o + '_' + COMPARE_LIGHT + '.jpg';
      sa.alt = 'IR-HGP rendering of the ' + name + ' (right side of the slider).';
    }
    var sc = $('#slider-caption');
    if (sc) {
      sc.innerHTML = '<strong>' + OBJECTS[o] + '</strong> &middot; Fireplace lighting &mdash; ' +
        'drag the handle to compare the IRGS baseline with IR&#8209;HGP (public implementation).';
    }
  }

  bindSeg($('#cmp-objects'), compare.object, function (v) { compare.object = v; renderCompare(); });

  /* Slider drag ------------------------------------------------------------ */
  var range = $('#slider-range');
  if (range) {
    var onRange = function () {
      var wrap = range.closest('.slider');
      if (wrap) wrap.style.setProperty('--pos', range.value + '%');
    };
    range.addEventListener('input', onRange);
    onRange();
  }

  /* 2. Video controls ------------------------------------------------------ */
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

  /* 3. Copy BibTeX --------------------------------------------------------- */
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

  /* 4. Preload the comparison sets once the page is idle ------------------- */
  function preload() {
    var urls = [];
    Object.keys(OBJECTS).forEach(function (o) {
      urls.push('assets/compare/' + o + '_' + COMPARE_LIGHT + '_gt.jpg');
      urls.push('assets/compare/' + o + '_' + COMPARE_LIGHT + '_irgs.jpg');
      urls.push('assets/relight/' + o + '_' + COMPARE_LIGHT + '.jpg');
    });
    var i = 0;
    function next() {
      if (i >= urls.length) return;
      var img = new Image();
      img.onload = img.onerror = next;
      img.src = urls[i++];
    }
    next();
  }
  if (window.requestIdleCallback) {
    window.requestIdleCallback(preload, { timeout: 2500 });
  } else {
    window.setTimeout(preload, 1400);
  }

  /* Initial paint */
  renderCompare();
})();
