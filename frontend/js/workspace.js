// Workspace controller: upload flow, document list, pipeline checklist, facts table, wiring.
import { ApiError, getDocument, health, uploadDocument } from './api.js';
import { initChat } from './chat.js';
import { Viewer } from './viewer.js';

const $ = (id) => document.getElementById(id);
const STORE = { docs: 'drishti.docs', active: 'drishti.active' };
const MAX_MB = 25;
const ALLOWED = /\.(pdf|png|jpe?g|bmp|tiff?|webp)$/i;

// ---- localStorage (may be unavailable: private mode, blocked storage)
const store = {
  get(key, fallback) { try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; } },
  set(key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* ignore */ } },
};

const state = { docs: store.get(STORE.docs, []), active: null, threshold: null };

// ---- viewer + chat
const viewer = new Viewer({
  viewer: $('viewer'), stage: $('stage'), img: $('pageImg'), hl: $('hl'), hlPreview: $('hlPreview'),
  noMatch: $('noMatch'), empty: $('viewerEmpty'), pageLabel: $('pageLabel'), zoomLabel: $('zoomLabel'),
  prevBtn: $('prevPage'), nextBtn: $('nextPage'), zoomIn: $('zoomIn'), zoomOut: $('zoomOut'), zoomFit: $('zoomFit'),
});
const chat = initChat({
  list: $('msgs'), form: $('composer'), input: $('question'), sendBtn: $('send'), viewer,
  getDocId: () => state.active?.doc_id ?? null,
  getThreshold: () => state.threshold,
  onNeedDocument: () => showUploadError('Upload a document first.'),
});

// ---- API status pill (also gives us the refusal threshold to draw on the relevance bars)
async function checkHealth() {
  try {
    const h = await health();
    state.threshold = h.refusal_threshold ?? null;
    $('apiDot').className = 'dot ok';
    const rr = h.reranker_model ? h.reranker_model.split('/').pop() : 'reranker idle';
    $('apiText').textContent = `${h.gpu ? 'GPU' : 'CPU'} · ${rr}${h.groq_configured ? '' : ' · no groq key'}`;
  } catch {
    $('apiDot').className = 'dot bad';
    $('apiText').textContent = 'server offline';
  }
}

// ---- pipeline checklist: every state is derived from the real /upload response
const STEPS = [
  { id: 'layout', label: 'Layout detected', tag: ['CV', 'tag-cv'], done: (d) => d.stages.ocr === 'done' && d.regions_count > 0, meta: (d) => `${d.regions_count} regions` },
  { id: 'ocr', label: 'OCR complete', tag: ['CV', 'tag-cv'], done: (d) => d.stages.ocr === 'done', meta: (d) => `${d.page_count} page${d.page_count === 1 ? '' : 's'}` },
  { id: 'nlp', label: 'Text cleaned', tag: ['NLP', 'tag-nlp'], done: (d) => d.stages.nlp === 'done', meta: () => '' },
  { id: 'entities', label: 'Entities extracted', tag: ['NLP', 'tag-nlp'], done: (d) => d.stages.nlp === 'done' && Array.isArray(d.entities), meta: (d) => `${d.entities.length} facts` },
  { id: 'embed', label: 'Chunks embedded', tag: ['RAG', 'tag-rag'], done: (d) => d.stages.indexed === 'done', meta: () => '' },
  { id: 'index', label: 'Index ready', tag: ['RAG', 'tag-rag'], done: (d) => d.stages.indexed === 'done', meta: () => '' },
];
const CHECK_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12.5 4.5 4.5L19 7.5"/></svg>';

// mode: 'idle' (nothing loaded) | 'working' (request in flight) | doc object (reflect real stages)
function renderChecks(mode) {
  const ul = $('checks');
  ul.replaceChildren();
  for (const s of STEPS) {
    const li = document.createElement('li');
    const isDoc = mode && typeof mode === 'object';
    const done = isDoc && s.done(mode);
    li.className = `check${done ? ' done' : mode === 'working' ? ' working' : ''}`;
    li.innerHTML = `<span class="box">${CHECK_ICON}</span><span>${s.label}</span><span class="meta"></span>`;
    li.querySelector('.meta').textContent = done ? s.meta(mode) : s.tag[0];
    ul.append(li);
  }
}

// ---- facts table
const fmtDate = (iso) => {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(iso) || /^--(\d{2})-(\d{2})$/.exec(iso);
  if (!m) return iso;
  const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
  return m.length === 4 ? `${+m[3]} ${months[+m[2] - 1]} ${m[1]}` : `${+m[2]} ${months[+m[1] - 1]}`;
};
const fmtValue = (e) => (e.type === 'amount' ? `₹${Number(e.value).toLocaleString('en-IN')}` : fmtDate(String(e.value)));
const TYPE_TAG = { amount: 'tag-nlp', deadline: 'tag-red', date: 'tag-cv' };

function renderFacts(entities) {
  const table = $('facts');
  const body = table.querySelector('tbody');
  body.replaceChildren();
  const list = entities || [];
  table.hidden = !list.length;
  $('factsEmpty').hidden = !!list.length;
  $('factCount').textContent = list.length ? String(list.length) : '';
  for (const e of list) {
    const tr = document.createElement('tr');
    const type = document.createElement('td');
    const chip = document.createElement('span');
    chip.className = `tag ${TYPE_TAG[e.type] || ''}`;
    chip.textContent = e.type;
    type.append(chip);
    const val = document.createElement('td');
    val.className = 'val';
    val.textContent = fmtValue(e);
    const lbl = document.createElement('td');
    lbl.className = 'lbl';
    lbl.textContent = e.label || e.text || '';
    if (/[ऀ-ॿ]/.test(lbl.textContent)) lbl.classList.add('lang-hi');
    tr.append(type, val, lbl);
    body.append(tr);
  }
}

// ---- document list
function renderDocs() {
  const ul = $('docList');
  ul.replaceChildren();
  $('docEmpty').hidden = state.docs.length > 0;
  for (const d of state.docs) {
    const li = document.createElement('li');
    li.className = `doc${state.active?.doc_id === d.doc_id ? ' active' : ''}`;
    const name = document.createElement('span');
    name.className = 'name';
    name.textContent = d.filename || d.doc_id;
    name.title = d.doc_id;
    const pages = document.createElement('span');
    pages.className = 'mono';
    pages.textContent = `${d.page_count}p`;
    const x = document.createElement('button');
    x.className = 'x';
    x.type = 'button';
    x.setAttribute('aria-label', `Remove ${d.filename || d.doc_id} from the list`);
    x.textContent = '✕';
    x.addEventListener('click', (ev) => { ev.stopPropagation(); removeDoc(d.doc_id); });
    li.append(name, pages, x);
    li.addEventListener('click', () => openDoc(d.doc_id));
    ul.append(li);
  }
}

function rememberDoc(doc) {
  const entry = { doc_id: doc.doc_id, filename: doc.filename, page_count: doc.page_count };
  state.docs = [entry, ...state.docs.filter((d) => d.doc_id !== doc.doc_id)].slice(0, 12);
  store.set(STORE.docs, state.docs);
}

function removeDoc(docId) {
  state.docs = state.docs.filter((d) => d.doc_id !== docId);
  store.set(STORE.docs, state.docs);
  if (state.active?.doc_id === docId) { state.active = null; store.set(STORE.active, null); activate(null); }
  renderDocs();
}

function activate(doc) {
  state.active = doc;
  store.set(STORE.active, doc ? doc.doc_id : null);
  viewer.setDocument(doc ? doc.doc_id : null, doc ? doc.pages : []);
  chat.setDocument(doc);
  $('chatDoc').textContent = doc ? (doc.filename || doc.doc_id) : 'no document';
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
  $('drop').classList.toggle('busy', busy);
  $('fileInput').disabled = busy;
  $('sampleBtn').disabled = $('sampleBtn2').disabled = busy;
  $('dropTitle').textContent = title || 'Drop a scan here, or click to browse';
  $('dropSub').textContent = sub || 'PDF, PNG, JPG, TIFF · up to 25 MB · Hindi + English';
}

async function handleFile(file) {
  showUploadError('');
  if (!file) return;
  if (!ALLOWED.test(file.name)) return showUploadError('Unsupported file type. Use PDF, PNG, JPG, TIFF, BMP or WEBP.');
  if (file.size > MAX_MB * 1024 * 1024) return showUploadError(`That file is larger than ${MAX_MB} MB.`);

  const bar = $('progress');
  const fill = bar.querySelector('i');
  bar.hidden = false;
  bar.classList.remove('indeterminate');
  fill.style.width = '0%';
  setBusy(true, `Uploading ${file.name}`, '0%');
  renderChecks('working');
  try {
    const doc = await uploadDocument(file, {
      onProgress: (f) => { fill.style.width = `${Math.round(f * 100)}%`; $('dropSub').textContent = `${Math.round(f * 100)}%`; },
      onSent: () => {   // bytes are up; the server now runs OCR -> NLP -> indexing (no progress events exist for that)
        bar.classList.add('indeterminate');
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
    bar.classList.remove('indeterminate');
    setBusy(false);
    $('fileInput').value = '';
  }
}

async function useSample() {
  try {
    const res = await fetch('assets/sample_notice.png');
    if (!res.ok) throw new Error('sample missing');
    const blob = await res.blob();
    await handleFile(new File([blob], 'notice_en_hi.png', { type: 'image/png' }));
  } catch {
    showUploadError('Could not load the bundled sample notice.');
  }
}

// ---- wiring
$('fileInput').addEventListener('change', (e) => handleFile(e.target.files[0]));
$('sampleBtn').addEventListener('click', useSample);
$('sampleBtn2').addEventListener('click', useSample);
const drop = $('drop');
['dragenter', 'dragover'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add('over'); }));
['dragleave', 'drop'].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove('over'); }));
drop.addEventListener('drop', (e) => handleFile(e.dataTransfer.files[0]));
window.addEventListener('dragover', (e) => e.preventDefault());   // a missed drop must not navigate away
window.addEventListener('drop', (e) => e.preventDefault());

(async function init() {
  renderChecks('idle');
  renderFacts([]);
  renderDocs();
  chat.setDocument(null);
  viewer.setDocument(null, []);
  checkHealth();
  const last = store.get(STORE.active, null);
  if (last) await openDoc(last);   // a reload must not lose the active document
})();
