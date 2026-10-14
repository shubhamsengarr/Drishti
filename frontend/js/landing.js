// Landing page interactivity. Plain-JS translation of the reference's Component.renderVals():
// two tab groups (language demo, showcase). Everything on this page is illustrative marketing
// content and is deliberately NOT wired to the API.

const LANGS = {
  hinglish: { q: 'fees bharne ki last date kya hai?', a: 'फीस जमा करने की अंतिम तिथि 15 नवंबर 2026 है।', route: 'Hinglish → Hindi' },
  hindi: { q: 'शुल्क जमा करने की अंतिम तारीख क्या है?', a: 'शुल्क जमा करने की अंतिम तारीख 15 नवंबर 2026 है।', route: 'Hindi → Hindi' },
  english: { q: 'What is the last date to pay the fee?', a: 'The last date for fee payment is 15 November 2026.', route: 'English → English' },
};

// selected tab = white pill with black text; others transparent with grey text (as in the reference)
function paint(buttons, activeKey, attr) {
  for (const b of buttons) {
    const on = b.dataset[attr] === activeKey;
    b.style.background = on ? '#F5F5F7' : 'transparent';
    b.style.color = on ? '#000000' : '#A1A1A6';
  }
}

const langTabs = document.querySelectorAll('button[data-lang]');
function setLang(key) {
  const d = LANGS[key];
  document.getElementById('langQ').textContent = d.q;
  document.getElementById('langA').textContent = d.a;
  document.getElementById('langRoute').textContent = d.route;
  paint(langTabs, key, 'lang');
}
langTabs.forEach((b) => b.addEventListener('click', () => setLang(b.dataset.lang)));

// Showing a sample un-hides its block, which restarts its CSS animations (swap / pop / typeonce /
// scanonce / hlrow) exactly like the reference's re-render did.
const sampleTabs = document.querySelectorAll('button[data-sample]');
const samples = document.querySelectorAll('.sample[data-sample]');
function setSample(key) {
  samples.forEach((s) => { s.hidden = s.dataset.sample !== key; });
  paint(sampleTabs, key, 'sample');
}
sampleTabs.forEach((b) => b.addEventListener('click', () => setSample(b.dataset.sample)));
