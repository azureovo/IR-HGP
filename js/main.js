/* IR-HGP project page — lightweight copy-to-clipboard for BibTeX. */
(function () {
  'use strict';

  var copyBtn = document.getElementById('copy-bib');
  if (!copyBtn) return;

  var timer;
  copyBtn.addEventListener('click', function () {
    var pre = document.getElementById('bibtex');
    if (!pre) return;
    var text = pre.textContent.trim();

    function done() {
      copyBtn.classList.add('copied');
      var old = copyBtn.textContent;
      copyBtn.textContent = 'Copied';
      window.clearTimeout(timer);
      timer = window.setTimeout(function () {
        copyBtn.classList.remove('copied');
        copyBtn.textContent = old;
      }, 1800);
    }

    function fallback() {
      var ta = document.createElement('textarea');
      ta.value = text;
      ta.setAttribute('readonly', '');
      ta.style.position = 'fixed';
      ta.style.left = '-9999px';
      document.body.appendChild(ta);
      ta.select();
      try { document.execCommand('copy'); done(); } catch (e) {}
      document.body.removeChild(ta);
    }

    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, fallback);
    } else {
      fallback();
    }
  });
})();
