// Chat: ask flow, message rendering, typewriter answers, relevance bars.
import { ask, ApiError } from './api.js';

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// bge-reranker-v2-m3 raw logits ran roughly -11 .. +5 on real queries (Phase 4); map that to 0-100%.
const SCORE_MIN = -11;
const SCORE_MAX = 5;
const barPct = (s) => Math.round(Math.min(1, Math.max(0, (s - SCORE_MIN) / (SCORE_MAX - SCORE_MIN))) * 100);

const LANG_LABEL = { hi: 'Hindi', en: 'English', hinglish: 'Hinglish' };

const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
};
const tag = (text, cls = '') => el('span', `tag ${cls}`.trim(), text);
const isHindi = (s) => (s.match(/[ऀ-ॿ]/g) || []).length > s.length * 0.3;
const fmtScore = (s) => (s == null ? '–' : (s > 0 ? '+' : '') + s.toFixed(2));

export function initChat({ list, form, input, sendBtn, viewer, getDocId, getThreshold, onNeedDocument }) {
  let busy = false;

  const scrollDown = () => { list.scrollTop = list.scrollHeight; };

  function clearEmpty() { list.querySelector('.chat-empty')?.remove(); }

  function showEmpty(docName) {
    list.replaceChildren();
    const box = el('div', 'chat-empty');
    box.append(el('h3', '', docName ? 'Ask this document anything' : 'Upload a document first'));
    box.append(el('p', '', docName
      ? 'Type a question in Hindi, English or Hinglish. These are just shortcuts to the real input:'
      : 'Drop a scanned PDF or image on the left, then ask a question here.'));
    if (docName) {
      const row = el('div', 'suggest');
      for (const q of ['pariksha shulk kitna hai', 'What is the late fee?', 'अंतिम तिथि क्या है?', 'hostel curfew timing']) {
        const b = el('button', 'chip', q);
        b.type = 'button';
        if (isHindi(q)) b.classList.add('lang-hi');
        b.addEventListener('click', () => { input.value = q; submit(); });
        row.append(b);
      }
      box.append(row);
    }
    list.append(box);
  }

  // keep the question at the top of the pane so a long answer + passage list reads from its start
  const showFrom = (node) => requestAnimationFrame(() => list.scrollTo({ top: node.offsetTop - 14, behavior: reduceMotion ? 'auto' : 'smooth' }));

  function addQuestion(text) {
    clearEmpty();
    const m = el('div', 'msg q');
    const b = el('div', 'bubble-q', text);
    if (isHindi(text)) b.classList.add('lang-hi');
    m.append(b);
    list.append(m);
    return m;
  }

  function addThinking() {
    const m = el('div', 'msg a');
    const b = el('div', 'bubble-a');
    b.setAttribute('aria-label', 'Thinking');
    const dots = el('span', 'dots');
    dots.append(el('i'), el('i'), el('i'));
    b.append(dots);
    m.append(b);
    list.append(m);
    scrollDown();
    return m;
  }

  // [1] markers -> clickable chips that preview the matching retrieved passage
  function renderWithCitations(node, text, passages, passageEls) {
    node.replaceChildren();
    for (const part of text.split(/(\[\d+\])/)) {
      const m = /^\[(\d+)\]$/.exec(part);
      if (!m) { node.append(document.createTextNode(part)); continue; }
      const idx = Number(m[1]) - 1;
      const chip = el('span', 'cite-chip', m[1]);
      chip.setAttribute('role', 'button');
      chip.tabIndex = 0;
      chip.title = `Show passage ${m[1]} on the page`;
      const go = () => {
        if (!passages[idx]) return;
        viewer.showPreview(passages[idx]);
        passageEls[idx]?.classList.add('focus');
        setTimeout(() => passageEls[idx]?.classList.remove('focus'), 1500);
      };
      chip.addEventListener('click', go);
      chip.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } });
      node.append(chip);
    }
  }

  function typewriter(node, text, done) {
    if (reduceMotion || text.length > 400) { node.textContent = text; done(); return; }
    let i = 0;
    const step = Math.max(1, Math.ceil(text.length / 90)); // ~1.2s total whatever the length
    const tick = () => {
      i = Math.min(text.length, i + step);
      node.textContent = text.slice(0, i);
      if (i < text.length) setTimeout(tick, 14); else done();
    };
    tick();
  }

  function passageList(passages, { refused }) {
    const wrap = el('div', `passages${refused ? ' refused-passages' : ''}`);
    const title = el('div', 'passages-title');
    title.append(el('span', 'mono', `Retrieved passages · ${passages.length}`));
    if (refused) title.append(el('span', 'mono', 'none cleared threshold'));
    wrap.append(title);

    const thr = getThreshold();
    const nodes = passages.map((p, i) => {
      const row = el('div', 'pass');
      const below = thr != null && p.score != null && p.score < thr;
      if (below || refused) row.classList.add('below');
      const top = el('div', 'pass-top');
      top.append(el('span', 'mono pass-num', `[${i + 1}] · p.${p.page}`), el('span', 'mono', `score ${fmtScore(p.score)}`));
      const text = el('div', 'pass-text', p.text.replace(/\n/g, ' · '));
      if (isHindi(p.text)) text.classList.add('lang-hi');
      const bar = el('div', 'bar');
      bar.setAttribute('role', 'meter');
      bar.setAttribute('aria-valuenow', String(barPct(p.score ?? SCORE_MIN)));
      bar.setAttribute('aria-label', 'Relevance');
      const fill = el('i');
      fill.style.width = '0%';
      bar.append(fill);
      if (thr != null) { const t = el('b'); t.style.left = `${barPct(thr)}%`; t.title = `refusal threshold ${thr}`; bar.append(t); }
      requestAnimationFrame(() => requestAnimationFrame(() => { fill.style.width = `${barPct(p.score ?? SCORE_MIN)}%`; }));
      row.append(top, text, bar);
      row.addEventListener('click', () => {
        row.classList.toggle('open');
        viewer.showPreview(p);
      });
      wrap.append(row);
      return row;
    });
    return { wrap, nodes };
  }

  function renderAnswer(slot, res) {
    const refused = res.refused;
    const bubble = el('div', `bubble-a${refused ? ' refused' : ''}`);
    const text = el('div', 'answer-text');
    if (isHindi(res.answer)) text.classList.add('lang-hi');
    bubble.append(text);

    const tags = el('div', 'tags');
    tags.style.marginTop = '12px';
    tags.append(tag(LANG_LABEL[res.query_language] || res.query_language, 'tag-rag'));
    tags.append(tag(res.route, 'tag-rag'));
    tags.append(tag(`rerank ${fmtScore(res.rerank_score)}`));
    if (refused) tags.append(tag('no source', 'tag-red'));
    else if (res.source) tags.append(tag(`cited · p.${res.source.page}`, 'tag-cited'));
    bubble.append(tags);

    slot.replaceChildren(bubble);
    const { wrap, nodes } = passageList(res.retrieved_passages || [], { refused });
    const after = () => renderWithCitations(text, res.answer, res.retrieved_passages || [], nodes);
    typewriter(text, res.answer, after);
    if (res.retrieved_passages?.length) slot.append(wrap);
  }

  function renderError(slot, err) {
    const bubble = el('div', 'bubble-a error');
    const msg = el('div', 'answer-text');
    msg.textContent = err.message;
    bubble.append(msg);
    const tags = el('div', 'tags');
    tags.style.marginTop = '12px';
    tags.append(tag(err.status ? `HTTP ${err.status}` : 'network', 'tag-red'));
    if (err.code) tags.append(tag(err.code, 'tag-red'));
    bubble.append(tags);
    slot.replaceChildren(bubble);
    // a 502 (Groq failed) still returns the retrieved passages: show them so the work isn't lost
    const passages = err.body?.retrieved_passages;
    if (passages?.length) slot.append(passageList(passages, { refused: true }).wrap);
    scrollDown();
  }

  async function submit() {
    const question = input.value.trim();
    if (!question || busy) return;
    const docId = getDocId();
    if (!docId) { onNeedDocument?.(); return; }
    busy = true;
    sendBtn.disabled = input.disabled = true;
    input.value = '';
    const qNode = addQuestion(question);
    const slot = addThinking();
    scrollDown();
    try {
      const res = await ask(docId, question);
      renderAnswer(slot, res);
      showFrom(qNode);
      viewer.showCited(res.source, { refused: res.refused });
    } catch (e) {
      renderError(slot, e instanceof ApiError ? e : new ApiError(String(e)));
      showFrom(qNode);
      viewer.clearHighlights();
    } finally {
      busy = false;
      sendBtn.disabled = input.disabled = false;
      input.focus();
    }
  }

  form.addEventListener('submit', (e) => { e.preventDefault(); submit(); });

  return {
    setDocument(doc) { showEmpty(doc ? doc.filename || doc.doc_id : null); input.disabled = sendBtn.disabled = !doc; },
  };
}
