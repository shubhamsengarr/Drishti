// Chat: real /ask flow. REAL behaviour (unchanged): POST /ask, relevance bars from the real rerank
// scores, refusal handling, 502 / network errors. VISUALS come from the reference's markup: the
// pop-in bubbles, the `typeonce` + `caret` answer, the tag pills and the passage cards with bars.
import { ask, ApiError } from './api.js';

const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

// bge-reranker-v2-m3 raw logits ran roughly -11 .. +5 on real queries; map that to 0-100%, clamped
const SCORE_MIN = -11;
const SCORE_MAX = 5;
const barPct = (s) => Math.round(Math.min(1, Math.max(0, (s - SCORE_MIN) / (SCORE_MAX - SCORE_MIN))) * 100);

const LANG_NAME = { hi: 'Hindi', en: 'English', hinglish: 'Hinglish' };
const ANSWER_LANG = { hi: 'Hindi', hinglish: 'Hinglish', en: 'English' };   // the backend's language policy (llm_verified: same style as asked)
const MONO = "font-family:'Geist Mono',monospace";

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtScore = (s) => (s == null ? '–' : (s > 0 ? '+' : '') + s.toFixed(2));
const pill = (text, color, border) =>
  `<span style="border:1px solid ${border || color};color:${color};border-radius:999px;padding:4px 12px">${esc(text)}</span>`;

// "[1]" in an answer -> a small clickable chip that previews the matching retrieved passage
const withCitations = (text) =>
  esc(text).replace(/\[(\d+)\]/g, (_, n) => `<button type="button" class="cite" data-i="${n}" title="Show passage ${n} on the page">${n}</button>`);

function passagesBlock(passages, { refused, threshold, gate }) {
  const verified = gate === 'llm_verified';
  const cards = passages.map((p, i) => {
    // threshold gate: the top card is the answer; llm_verified: the cards the model cited (and the code verified) are highlighted
    const top = verified ? !!p.cited : (i === 0 && !refused);
    const delay = `${(1.8 + i * 0.15).toFixed(2)}s`;
    const bd = top ? 'var(--accent)' : '#1F1F22';
    const fg = top ? '#F5F5F7' : '#A1A1A6';
    const col = top ? 'var(--accent)' : '#48484A';
    const tick = threshold != null && !verified
      ? `<div title="refusal threshold" style="position:absolute;left:${barPct(threshold)}%;top:0;bottom:0;width:2px;background:#F5F5F7"></div>` : '';
    return `<div class="pop pcard" data-i="${i}" style="background:#0A0A0B;border:1px solid ${bd};border-radius:14px;padding:10px 14px;animation-delay:${delay}">
<div style="display:flex;justify-content:space-between;gap:10px;font-size:14px"><span class="ptext" style="color:${fg}">${esc(p.text.replace(/\n/g, ' · '))}</span><span style="${MONO};font-size:11px;color:#8E8E93;white-space:nowrap">#${i + 1} · ${fmtScore(p.score)}</span></div>
<div style="margin-top:8px;position:relative;height:6px;border-radius:3px;background:#1C1C1E;overflow:hidden"><div class="bar" style="height:6px;border-radius:3px;width:${barPct(p.score ?? SCORE_MIN)}%;background:${col};animation-delay:${delay}"></div>${tick}</div>
</div>`;
  }).join('');
  const foot = verified
    ? `<div style="margin-top:8px;${MONO};font-size:10px;color:#636366">bar = reranker score (ordering only, it does not decide) · highlighted = cited and verified</div>`
    : refused
    ? `<div style="margin-top:8px;display:flex;align-items:center;gap:8px;${MONO};font-size:10px;color:#FF6B6B"><span style="width:14px;height:2px;background:#FF6B6B;display:inline-block"></span>all below the relevance threshold</div>`
    : `<div style="margin-top:8px;${MONO};font-size:10px;color:#636366">bar = reranker score · white tick = refusal threshold</div>`;
  return `<div>
<div class="label" style="margin:6px 0 10px">Retrieved · after rerank</div>
<div style="display:flex;flex-direction:column;gap:8px">${cards}</div>
${foot}
</div>`;
}

export function initChat({ list, form, input, sendBtn, chipsEl, chips, viewer, getDocId, getThreshold, onNeedDocument }) {
  let busy = false;
  let hasDoc = false;
  const chipBtns = [];

  // ---- the "Try a question" chips: shortcuts that run the REAL /ask call
  chips.forEach((c) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip';
    b.textContent = c.label;
    b.addEventListener('click', () => { if (hasDoc) submit(c.q, b); });
    chipsEl.append(b);
    chipBtns.push(b);
  });
  function styleChips(active) {
    chipBtns.forEach((b) => {
      const on = b === active;
      b.style.cssText = `min-height:40px;padding:0 14px;border-radius:999px;border:1px solid ${on ? '#F5F5F7' : '#2C2C2E'};background:${on ? '#F5F5F7' : '#111113'};color:${on ? '#000000' : '#D1D1D6'};font:500 13px 'Geist','Noto Sans Devanagari',sans-serif;cursor:${hasDoc ? 'pointer' : 'not-allowed'};opacity:${hasDoc ? 1 : .45}`;
    });
  }

  const scrollToExchange = (node) => requestAnimationFrame(() =>
    list.scrollTo({ top: Math.max(0, node.offsetTop - 4), behavior: reduceMotion ? 'auto' : 'smooth' }));

  function reset(docName) {
    list.replaceChildren();
    const empty = document.createElement('div');
    empty.id = 'chatEmpty';
    empty.className = 'label';
    empty.style.color = '#636366';
    empty.textContent = docName ? 'Pick a question above or type your own.' : 'Upload a document to start asking.';
    list.append(empty);
  }

  function newExchange(question) {
    list.querySelector('#chatEmpty')?.remove();
    list.querySelectorAll('.caret').forEach((c) => c.remove());   // only the newest answer keeps its blinking caret
    const root = document.createElement('div');
    root.className = 'xq';
    root.style.cssText = 'display:flex;flex-direction:column;gap:14px';
    root.innerHTML = `<div class="pop xlang" style="align-self:flex-end;${MONO};font-size:11px;color:#8E8E93;min-height:16px"></div>
<div class="pop" style="align-self:flex-end;max-width:92%;background:#2C2C2E;border-radius:18px 18px 4px 18px;padding:10px 16px;font-size:15px;animation-delay:.1s;overflow-wrap:anywhere">${esc(question)}</div>
<div class="pop xans" style="align-self:flex-start;max-width:96%;background:#000;border:1px solid #2C2C2E;border-radius:18px 18px 18px 4px;padding:12px 16px;font-size:16px;animation-delay:.3s" aria-label="Thinking"><span class="pulse" style="display:inline-block;width:7px;height:7px;border-radius:50%;background:#8E8E93;margin-right:5px"></span><span class="pulse" style="display:inline-block;width:7px;height:7px;border-radius:50%;background:#8E8E93;margin-right:5px;animation-delay:.2s"></span><span class="pulse" style="display:inline-block;width:7px;height:7px;border-radius:50%;background:#8E8E93;animation-delay:.4s"></span></div>`;
    list.append(root);
    scrollToExchange(root);
    return root;
  }

  function fill(root, { lang, answer, border, tags, passages, refused, gate, quote }) {
    root.querySelector('.xlang').textContent = lang;
    const ans = root.querySelector('.xans');
    ans.removeAttribute('aria-label');
    ans.style.border = `1px solid ${border}`;
    ans.style.animationDelay = '.2s';
    ans.innerHTML = `<span class="typeonce" style="animation-delay:.4s">${answer}</span><span class="caret" aria-hidden="true"></span>`;
    const t = document.createElement('div');
    t.className = 'pop';
    t.style.cssText = `display:flex;flex-wrap:wrap;gap:8px;${MONO};font-size:11px;animation-delay:1.2s`;
    t.innerHTML = tags;
    root.append(t);
    if (quote) {   // llm_verified: the exact text the answer rests on (checked against the page text by the server)
      const qd = document.createElement('div');
      qd.className = 'pop';
      qd.style.cssText = `${MONO};font-size:11px;color:#8E8E93;margin-top:6px;animation-delay:1.4s`;
      qd.innerHTML = `evidence · “${esc(quote)}”`;
      root.append(qd);
    }
    if (passages.length) {
      const wrap = document.createElement('div');
      wrap.innerHTML = passagesBlock(passages, { refused, threshold: getThreshold(), gate });
      root.append(wrap);
      root._passages = passages;
    }
  }

  function renderAnswer(root, res) {
    const ql = res.query_language;
    const refused = res.refused;
    let tag, route;
    const outage = res.fallback === 'extractive' || res.fallback === 'unavailable';   // Groq failed: never shown as a normal answer / refusal
    if (res.fallback === 'extractive') {
      tag = pill('Extractive answer (AI offline)', '#F5A524');
      route = pill(`exact text from page ${res.source.page} · not generated`, '#A1A1A6', '#3A3A3C');
    } else if (res.fallback === 'unavailable') {
      tag = pill('answer service unavailable', '#F5A524');
      route = pill('this is not a "not found" answer — try again', '#A1A1A6', '#3A3A3C');
    } else if (!refused) {
      tag = pill(res.gate === 'llm_verified' ? `verified · page ${res.source.page}` : `cited · page ${res.source.page}`, '#5EEAD4');
      route = pill(`${LANG_NAME[ql] || ql} → ${ANSWER_LANG[ql] || 'English'}`, '#A1A1A6', '#3A3A3C');
    } else if (res.gate === 'llm_verified' && res.refusal_reason === 'not_found') {
      tag = pill('not found in document', '#FF6B6B');
      route = pill('the model found no answer in the passages', '#A1A1A6', '#3A3A3C');
    } else if (res.gate === 'llm_verified' && res.refusal_reason === 'evidence_irrelevant') {
      tag = pill('not found in document', '#FF6B6B');
      route = pill('the quoted text does not answer the question', '#A1A1A6', '#3A3A3C');
    } else if (res.gate === 'llm_verified' && res.refusal_reason === 'unclear_text') {
      tag = pill('document text unclear', '#F5A524');
      route = pill('the scan here is too unclear to quote reliably', '#A1A1A6', '#3A3A3C');
    } else if (res.gate === 'llm_verified' && res.refusal_reason === 'low_ocr_quality') {
      tag = pill('scan too unclear', '#FF6B6B');
      route = pill('no answer generated', '#A1A1A6', '#3A3A3C');
    } else if (res.gate === 'llm_verified') {
      tag = pill('evidence check failed', '#FF6B6B');
      route = pill('quote or numbers not in the document text', '#A1A1A6', '#3A3A3C');
    } else if (res.route === 'refused') {
      tag = pill('refused · below threshold', '#FF6B6B');
      route = pill('no answer generated', '#A1A1A6', '#3A3A3C');
    } else if (res.route.endsWith('->refused') && res.route.includes('llm')) {
      tag = pill('refused · not in passages', '#FF6B6B');
      route = pill('model found no answer', '#A1A1A6', '#3A3A3C');
    } else {
      tag = pill('refused · no rerank score', '#FF6B6B');
      route = pill('no answer generated', '#A1A1A6', '#3A3A3C');
    }
    const detail = pill(`rerank ${fmtScore(res.rerank_score)} · ${res.route}${res.timings_ms ? ' · ' + (res.timings_ms.total / 1000).toFixed(1) + 's' : ''}`, '#8E8E93', '#2C2C2E');
    fill(root, {
      lang: `${LANG_NAME[ql] || ql} · detected`, answer: withCitations(res.answer),
      border: (outage || res.refusal_reason === 'unclear_text') ? '#F5A524' : refused ? '#FF6B6B' : '#2C2C2E', tags: tag + route + detail,
      passages: res.retrieved_passages || [], refused, gate: res.gate, quote: res.evidence_quote,
    });
  }

  function renderError(root, err) {
    const code = err.status ? `HTTP ${err.status}${err.code ? ' · ' + err.code : ''}` : 'network';
    fill(root, {
      lang: 'error', answer: esc(err.message), border: '#FF6B6B',
      tags: pill(code, '#FF6B6B') + pill('no answer generated', '#A1A1A6', '#3A3A3C'),
      passages: err.body?.retrieved_passages || [], refused: true,   // a 502 still carries the retrieved passages
    });
  }

  async function submit(text, chip = null) {
    const question = (text ?? input.value).trim();
    if (!question || busy) return;
    const docId = getDocId();
    if (!docId) { onNeedDocument?.(); return; }
    busy = true;
    sendBtn.disabled = input.disabled = true;
    input.value = '';
    styleChips(chip);
    const root = newExchange(question);
    try {
      const res = await ask(docId, question);
      renderAnswer(root, res);
      viewer.showCited(res.source, { refused: res.refused });
    } catch (e) {
      renderError(root, e instanceof ApiError ? e : new ApiError(String(e)));
      viewer.clearHighlights();
    } finally {
      busy = false;
      sendBtn.disabled = input.disabled = false;
      input.focus();
      scrollToExchange(root);
    }
  }

  // passage cards / citation chips -> preview that passage's region on the page
  list.addEventListener('click', (e) => {
    const root = e.target.closest('.xq');
    if (!root?._passages) return;
    const cite = e.target.closest('.cite');
    const card = e.target.closest('.pcard');
    const i = cite ? Number(cite.dataset.i) - 1 : card ? Number(card.dataset.i) : -1;
    if (i < 0 || !root._passages[i]) return;
    viewer.showPreview(root._passages[i]);
    if (card) card.classList.toggle('open');
  });

  form.addEventListener('submit', (e) => { e.preventDefault(); submit(); });

  styleChips(null);
  reset(null);
  return {
    setDocument(doc) {
      hasDoc = !!doc;
      input.disabled = sendBtn.disabled = !hasDoc;
      input.placeholder = hasDoc ? 'Ask in Hindi, English or Hinglish' : 'Upload a document first';
      styleChips(null);
      reset(doc ? doc.filename || doc.doc_id : null);
    },
  };
}
