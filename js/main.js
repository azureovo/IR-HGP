/* IR-HGP project page — light-weight interactions (no dependencies). */
(function () {
  'use strict';

  var $ = function (sel, root) { return (root || document).querySelector(sel); };
  var $$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };

  var OBJECTS = {
    helmet: 'Helmet',
    toaster: 'Toaster',
    musclecar: 'Musclecar',
    ficus: 'Ficus'
  };

  var LIGHTS = {
    fireplace: { label: 'Fireplace', note: 'novel view under the training light' },
    courtyard: { label: 'Courtyard', note: 'relighting under an unseen environment' },
    forest: { label: 'Forest', note: 'relighting under an unseen environment' },
    snow: { label: 'Snow', note: 'relighting under an unseen environment' },
    sunset: { label: 'Sunset', note: 'relighting under an unseen environment' }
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

  /* 1. Interactive relighting --------------------------------------------- */
  var relight = { object: 'helmet', light: 'courtyard' };

  function renderRelight() {
    var img = $('#relight-img');
    if (!img) return;
    var o = relight.object;
    var l = relight.light;
    img.src = 'assets/relight/' + o + '_' + l + '.jpg';
    img.alt = 'IR-HGP rendering of the ' + OBJECTS[o].toLowerCase() +
      ' under ' + LIGHTS[l].label.toLowerCase() + ' illumination (public implementation).';
    var cap = $('#relight-caption');
    if (cap) {
      cap.innerHTML = '<strong>' + OBJECTS[o] + '</strong> &middot; ' + LIGHTS[l].label +
        ' lighting &mdash; ' + LIGHTS[l].note + ' &middot; IR&#8209;HGP (public implementation)';
    }
  }

  bindSeg($('#relight-objects'), relight.object, function (v) { relight.object = v; renderRelight(); });
  bindSeg($('#relight-lights'), relight.light, function (v) { relight.light = v; renderRelight(); });

  /* 2. Material decomposition --------------------------------------------- */
  var MATERIAL_MAPS = [
    { key: 'albedo', label: 'Albedo', sub: 'base colour' },
    { key: 'roughness', label: 'Roughness', sub: 'per-pixel' },
    { key: 'metallic', label: 'Metallic', sub: 'per-pixel' },
    { key: 'normal', label: 'Normal', sub: 'tangent space with residual' },
    { key: 'direct', label: 'Direct', sub: 'visible direct radiance' },
    { key: 'indirect', label: 'Indirect', sub: 'indirect radiance' },
    { key: 'diffuse', label: 'Diffuse', sub: 'diffuse component' },
    { key: 'specular', label: 'Specular', sub: 'specular component' },
    { key: 'coat_weight', label: 'Clearcoat weight', sub: 'learned, near zero' },
    { key: 'coat_roughness', label: 'Clearcoat roughness', sub: 'learned' },
    { key: 'environment', label: 'Environment', sub: 'recovered HDR map (fireplace)', wide: true }
  ];
  var material = { object: 'helmet' };

  function renderMaterial() {
    var o = material.object;
    $$('#material-grid img[data-map]').forEach(function (img) {
      var key = img.dataset.map;
      img.src = 'assets/material/' + o + '_' + key + '.jpg';
      var meta = MATERIAL_MAPS.filter(function (m) { return m.key === key; })[0];
      img.alt = meta.label + ' map of the ' + OBJECTS[o].toLowerCase() +
        ' (IR-HGP public implementation, estimated at a fixed test view).';
    });
  }

  bindSeg($('#material-objects'), material.object, function (v) { material.object = v; renderMaterial(); });

  /* 3. Qualitative comparison (public implementation) ---------------------- */
  var compare = { object: 'helmet', light: 'courtyard', mode: 'three' };

  function renderCompare() {
    var o = compare.object;
    var l = compare.light;
    var c = $('#cmp-ours');
    if (c) {
      $('#cmp-gt').src = 'assets/compare/' + o + '_' + l + '_gt.jpg';
      $('#cmp-irgs').src = 'assets/compare/' + o + '_' + l + '_irgs.jpg';
      c.src = 'assets/relight/' + o + '_' + l + '.jpg';
      var alts = {
        'cmp-gt': 'Ground truth',
        'cmp-irgs': 'IRGS baseline',
        'cmp-ours': 'IR-HGP'
      };
      ['cmp-gt', 'cmp-irgs', 'cmp-ours'].forEach(function (id) {
        $('#' + id).alt = alts[id] + ' rendering of the ' + OBJECTS[o].toLowerCase() +
          ' under ' + LIGHTS[l].label.toLowerCase() + ' illumination.';
      });
    }
    var sb = $('#slider-before');
    var sa = $('#slider-after');
    if (sb && sa) {
      sb.src = 'assets/compare/' + o + '_' + l + '_irgs.jpg';
      sa.src = 'assets/relight/' + o + '_' + l + '.jpg';
      sb.alt = 'IRGS baseline rendering (left of slider) of the ' + OBJECTS[o].toLowerCase() + '.';
      sa.alt = 'IR-HGP rendering (right of slider) of the ' + OBJECTS[o].toLowerCase() + '.';
    }
    var sc = $('#slider-caption');
    if (sc) {
      sc.innerHTML = '<strong>' + OBJECTS[o] + '</strong> &middot; ' + LIGHTS[l].label +
        ' lighting &mdash; drag the handle to compare the IRGS baseline with IR&#8209;HGP (public implementation).';
    }
  }

  bindSeg($('#cmp-objects'), compare.object, function (v) { compare.object = v; renderCompare(); });
  bindSeg($('#cmp-lights'), compare.light, function (v) { compare.light = v; renderCompare(); });

  function setCompareMode(mode) {
    compare.mode = mode;
    var three = $('#cmp-three');
    var slider = $('#cmp-slider');
    if (!three || !slider) return;
    var isThree = mode === 'three';
    three.classList.toggle('hidden', !isThree);
    slider.classList.toggle('hidden', isThree);
  }
  bindSeg($('#cmp-modes'), compare.mode, function (v) { setCompareMode(v); });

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

  /* 4. Video controls ------------------------------------------------------ */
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

  /* 5. Copy BibTeX --------------------------------------------------------- */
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

  /* 6. Preload the interactive sets once the page is idle ------------------ */
  function preload() {
    var urls = [];
    Object.keys(OBJECTS).forEach(function (o) {
      Object.keys(LIGHTS).forEach(function (l) {
        urls.push('assets/relight/' + o + '_' + l + '.jpg');
        urls.push('assets/compare/' + o + '_' + l + '_gt.jpg');
        urls.push('assets/compare/' + o + '_' + l + '_irgs.jpg');
      });
      MATERIAL_MAPS.forEach(function (m) {
        urls.push('assets/material/' + o + '_' + m.key + '.jpg');
      });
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
  renderRelight();
  renderMaterial();
  renderCompare();
})();
