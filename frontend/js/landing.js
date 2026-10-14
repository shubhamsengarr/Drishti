// Landing-only behaviour: fade/rise on scroll (IntersectionObserver) and scan-line sizing.

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

function initReveal() {
  const items = document.querySelectorAll('.reveal');
  if (reduceMotion || !('IntersectionObserver' in window)) {
    items.forEach((el) => el.classList.add('in'));
    return;
  }
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (e.isIntersecting) {
        e.target.classList.add('in');
        io.unobserve(e.target);
      }
    }
  }, { threshold: 0.12, rootMargin: '0px 0px -6% 0px' });
  items.forEach((el) => io.observe(el));
}

// The scan line sweeps the mock page once, top to bottom, so it needs the page height.
function initScanline() {
  const paper = document.getElementById('demoPaper');
  if (!paper) return;
  const set = () => paper.style.setProperty('--scan-end', `${paper.offsetHeight}px`);
  set();
  window.addEventListener('resize', set);
}

initReveal();
initScanline();
