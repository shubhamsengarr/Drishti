// Workspace controller. REAL behaviour (unchanged): upload -> pipeline checklist from the real
// `stages`, facts table from the real `entities`, document list (localStorage + GET /documents),
// health status. VISUALS (markup/inline styles) are the reference's, re-created in the templates below.
import { ApiError, getDocument, health, uploadDocument } from './api.js';
import { initChat } from './chat.js';
import { Viewer } from './viewer.js';

const $ = (id) => document.getElementById(id);
const STORE = { docs: 'drishti.docs', active: 'drishti.active' };
const MAX_MB = 25;
const ALLOWED = /\.(pdf|png|jpe?g|bmp|tiff?|webp)$/i;
const MONO = "font-family:'Geist Mono',monospace";
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

// The three "Try a question" chips from the reference. They only pre-fill the REAL /ask request;
// the answer, cited region and scores all come back from the backend.
const CHIPS = [
  { label: 'exam fee ki last date?', q: 'exam fee ki last date kya hai' },
  { label: 'What is the late fee?', q: 'What is the late fee?' },
  { label: 'hostel curfew kab hai?', q: 'hostel curfew kab hai?' },
];

// ---- localStorage (may be unavailable: private mode, blocked storage)
const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* ignore */ } },
};
const state = { docs: store.get(STORE.docs, []), active: null, threshold: null };

// ---- viewer + chat
const viewer = new Viewer({
  scroll: $('pageScroll'), wrap: $('pageWrap'), img: $('pageImg'), overlay: $('overlay'), noMatch: $('noMatch'),
  empty: $('viewerEmpty'), pager: $('pager'), thumbs: $('thumbs'), pageLabel: $('pageLabel'),
  zoomIn: $('zoomIn'), zoomOut: $('zoomOut'), zoomLabel: $('zoomLabel'),
});
const chat = initChat({
  list: $('exchanges'), form: $('composer'), input: $('question'), sendBtn: $('send'),
  chipsEl: $('chips'), chips: CHIPS, viewer,
  getDocId: () => state.active?.doc_id ?? null,
  getThreshold: () => state.threshold,
  onNeedDocument: () => showUploadError('Upload a document first.'),
});

// ---- status pill (also gives us the refusal threshold for the relevance bars)
async function checkHealth() {
  const dot = $('apiDot');
  try {
    const h = await health();
    state.threshold = h.refusal_threshold ?? null;
    dot.style.background = '#5EEAD4';
    $('apiText').textContent = h.groq_configured ? 'Groq · connected' : 'Groq · no API key';
    if (!h.groq_configured) dot.style.background = '#F5A524';
    $('statusPill').title = `${h.gpu ? 'GPU' : 'CPU'} · ${h.reranker_model || 'reranker idle'} · ${h.groq_model}`;
  } catch {
    dot.style.background = '#FF6B6B';
    $('apiText').textContent = 'server offline';
  }
}

// ---- pipeline checklist: every state derives from the real /upload response
const TEAL = '#5EEAD4', GOLD = 'var(--accent)', PERI = '#8FB0FF';
const STEPS = [
  { name: 'Layout detected', tag: 'CV', color: TEAL, done: (d) => d.stages.ocr === 'done' && d.regions_count > 0 },
  { name: 'OCR complete', tag: 'CV', color: TEAL, done: (d) => d.stages.ocr === 'done' },
  { name: 'Text corrected', tag: 'NLP', color: GOLD, done: (d) => d.stages.nlp === 'done' },
  { name: 'Facts extracted', tag: 'NLP', color: GOLD, done: (d) => d.stages.nlp === 'done' && Array.isArray(d.entities) },
  { name: 'Chunks embedded', tag: 'RAG', color: PERI, done: (d) => d.stages.indexed === 'done' },
  { name: 'Index ready', tag: 'RAG', color: PERI, done: (d) => d.stages.indexed === 'done' },
];

// mode: 'idle' | 'working' (request in flight) | a document summary (reflect its real stages)
function renderChecks(mode) {
  const isDoc = mode && typeof mode === 'object';
  $('checks').innerHTML = STEPS.map((s, i) => {
    const done = isDoc && s.done(mode);
    const working = mode === 'working';
    const bg = done ? s.color : '#1C1C1E';
    const delay = `${(0.4 + i * 0.22).toFixed(2)}s`;   // stagger of the check-pop animation only; the state itself is real
    return `<li style="display:flex;align-items:center;gap:12px">
<span class="${done ? 'chk' : working ? 'pulse' : ''}" style="flex:0 0 22px;width:22px;height:22px;border-radius:50%;background:${bg};display:inline-flex;align-items:center;justify-content:center;${done ? `animation-delay:${delay}` : ''}"><svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true" style="opacity:${done ? 1 : 0}"><path d="M2.5 6.2l2.3 2.3 4.7-5" fill="none" stroke="#000" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"></path></svg></span>
<span style="flex:1 1 auto;font-size:14px;color:${done ? '#F5F5F7' : '#8E8E93'}">${s.name}</span>
<span style="${MONO};font-size:10px;letter-spacing:0.08em;color:${done ? s.color : '#636366'}">${s.tag}</span>
</li>`;
  }).join('');
}

// ---- facts
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function fmtDate(iso) {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso) || /^--(\d{2})-(\d{2})$/.exec(iso);
  if (!m) return iso;
  return m.length === 4 ? `${+m[3]} ${MONTHS[+m[2] - 1]} ${m[1]}` : `${+m[2]} ${MONTHS[+m[1] - 1]}`;
}
const fmtValue = (e) => (e.type === 'amount' ? `₹${Number(e.value).toLocaleString('en-IN')}` : fmtDate(String(e.value)));
const TYPE_NAME = { amount: 'Amount', deadline: 'Deadline', date: 'Date' };

function renderFacts(entities) {
  const list = entities || [];
  $('factsEmpty').hidden = list.length > 0;
  $('facts').innerHTML = list.map((e, i) => {
    const last = i === list.length - 1;
    const left = `${TYPE_NAME[e.type] || e.type}${e.label ? ` · ${e.label}` : ''}`;
    return `<div style="display:flex;justify-content:space-between;gap:10px;padding:9px 0;${last ? '' : 'border-bottom:1px solid #1F1F22'}"><span style="color:#8E8E93;min-width:0">${esc(left)}</span><span style="white-space:nowrap;text-align:right">${esc(fmtValue(e))}</span></div>`;
  }).join('');
}

// ---- document list
function renderDocs() {
  $('docEmpty').hidden = state.docs.length > 0;
  $('docList').innerHTML = state.docs.map((d) => {
    const active = state.active?.doc_id === d.doc_id;
    const meta = `${d.page_count} page${d.page_count === 1 ? '' : 's'}${d.regions_count != null ? ` · ${d.regions_count} regions` : ''}`;
    return `<div class="docrow" data-id="${esc(d.doc_id)}" style="border:1px solid ${active ? 'var(--accent)' : '#1F1F22'};border-radius:14px;padding:12px 14px;background:#0A0A0B">
<div style="display:flex;align-items:center;justify-content:space-between;gap:8px"><span style="font-weight:500;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${esc(d.doc_id)}">${esc(d.filename || d.doc_id)}</span><span style="display:flex;align-items:center;gap:4px"><span style="${MONO};font-size:11px;color:#5EEAD4">indexed</span><button class="x" type="button" data-remove="${esc(d.doc_id)}" aria-label="Remove ${esc(d.filename || d.doc_id)} from the list">✕</button></span></div>
<div style="margin-top:10px;height:4px;border-radius:2px;background:#1C1C1E;overflow:hidden"><div ${active ? 'class="fill"' : ''} style="height:4px;background:${active ? 'var(--accent)' : '#48484A'};${active ? 'animation-delay:.3s' : ''}"></div></div>
<div style="margin-top:8px;${MONO};font-size:11px;color:#8E8E93">${meta}</div>
</div>`;
  }).join('');
}
$('docList').addEventListener('click', (e) => {
  const rm = e.target.closest('[data-remove]');
  if (rm) { e.stopPropagation(); removeDoc(rm.dataset.remove); return; }
  const row = e.target.closest('.docrow');
  if (row) openDoc(row.dataset.id);
});

function rememberDoc(doc) {
  const entry = { doc_id: doc.doc_id, filename: doc.filename, page_count: doc.page_count, regions_count: doc.regions_count };
  state.docs = [entry, ...state.docs.filter((d) => d.doc_id !== doc.doc_id)].slice(0, 12);
  store.set(STORE.docs, state.docs);
}

function removeDoc(docId) {
  state.docs = state.docs.filter((d) => d.doc_id !== docId);
  store.set(STORE.docs, state.docs);
  if (state.active?.doc_id === docId) activate(null); else renderDocs();
}

function activate(doc) {
  state.active = doc;
  store.set(STORE.active, doc ? doc.doc_id : null);
  viewer.setDocument(doc ? doc.doc_id : null, doc ? doc.pages : [], doc ? doc.regions || [] : []);
  chat.setDocument(doc);
  $('docName').textContent = doc ? (doc.filename || doc.doc_id) : 'no document';
  renderChecks(doc || 'idle');
  renderFacts(doc ? doc.entities : []);
  renderDocs();
}

async function openDoc(docId) {
  try {
    activate(await getDocument(docId));
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) removeDoc(docId);   // the server no longer has it
    showUploadError(e.message);
  }
}

// ---- upload flow
function showUploadError(msg) {
  const p = $('uploadError');
  p.textContent = msg || '';
  p.hidden = !msg;
}

function setBusy(busy, title, sub) {
  $('fileInput').disabled = $('chooseBtn').disabled = $('sampleBtn').disabled = $('sampleBtn2').disabled = busy;
  $('dropTitle').textContent = title || 'Drop a scan or PDF';
  $('dropSub').textContent = sub || 'Hindi or English · PDF or image · up to 25 MB';
}

async function handleFile(file) {
  showUploadError('');
  if (!file) return;
  if (!ALLOWED.test(file.name)) return showUploadError('Unsupported file type. Use PDF, PNG, JPG, TIFF, BMP or WEBP.');
  if (file.size > MAX_MB * 1024 * 1024) return showUploadError(`That file is larger than ${MAX_MB} MB.`);

  const bar = $('progress');
  const fill = $('progressFill');
  bar.hidden = false;
  fill.classList.remove('pulse');
  fill.style.width = '0%';
  setBusy(true, `Uploading ${file.name}`, '0%');
  renderChecks('working');
  try {
    const doc = await uploadDocument(file, {
      onProgress: (f) => { fill.style.width = `${Math.round(f * 100)}%`; $('dropSub').textContent = `${Math.round(f * 100)}%`; },
      onSent: () => {   // bytes are up; the server now runs OCR -> NLP -> indexing (no progress events exist for that part)
        fill.style.width = '100%';
        fill.classList.add('pulse');
        setBusy(true, 'Reading the document…', 'OCR, cleanup and indexing run on the server');
      },
    });
    rememberDoc(doc);
    activate(doc);       // the checklist lights up from doc.stages
  } catch (e) {
    renderChecks(state.active || 'idle');
    showUploadError(e.message);
  } finally {
    bar.hidden = true;
    fill.classList.remove('pulse');
    setBusy(false);
    $('fileInput').value = '';
  }
}

async function useSample() {
  try {
    const res = await fetch('assets/sample_notice.png');
    if (!res.ok) throw new Error('sample missing');
    await handleFile(new File([await res.blob()], 'notice_en_hi.png', { type: 'image/png' }));
  } catch {
    showUploadError('Could not load the bundled sample notice.');
  }
}

// ---- wiring
$('chooseBtn').addEventListener('click', () => $('fileInput').click());
$('fileInput').addEventListener('change', (e) => handleFile(e.target.files[0]));
$('sampleBtn').addEventListener('click', useSample);
$('sampleBtn2').addEventListener('click', useSample);
const drop = $('drop');
const dropStyle = (on) => { drop.style.background = on ? '#111113' : ''; };
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); dropStyle(true); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); dropStyle(false); }));
drop.addEventListener('drop', (e) => handleFile(e.dataTransfer.files[0]));
window.addEventListener('dragover', (e) => e.preventDefault());   // a missed drop must not navigate away
window.addEventListener('drop', (e) => e.preventDefault());

(async function init() {
  renderChecks('idle');
  renderFacts([]);
  renderDocs();
  checkHealth();
  const last = store.get(STORE.active, null);
  if (last) await openDoc(last);   // a reload must not lose the active document
})();
