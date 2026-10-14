// Thin fetch wrapper around the backend. Every endpoint path lives here and nowhere else.
// Same-origin by default (FastAPI serves this folder). To point at another server, open the
// page with ?api=http://localhost:8000 or set window.DRISHTI_API_BASE before this module loads.

export const BASE = (new URLSearchParams(location.search).get('api')
  || window.DRISHTI_API_BASE || '').replace(/\/$/, '');

export class ApiError extends Error {
  constructor(message, { status = 0, code = '', body = null } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;   // HTTP status, 0 = could not reach the server
    this.code = code;       // e.g. timeout | rate_limited | auth | not_configured for LLM failures
    this.body = body;       // parsed JSON body when there was one (a 502 still carries retrieved_passages)
  }
}

function describe(status, body) {
  if (body && body.error && body.error.message) return { message: body.error.message, code: body.error.code || '' };
  if (body && typeof body.detail === 'string') return { message: body.detail, code: '' };
  if (body && Array.isArray(body.detail)) return { message: body.detail.map((d) => d.msg).join('; '), code: '' };
  return { message: `Request failed (HTTP ${status})`, code: '' };
}

async function request(path, options) {
  let res;
  try {
    res = await fetch(BASE + path, options);
  } catch (e) {
    throw new ApiError("Can't reach the Drishti server. Is it running?", { status: 0, code: 'network' });
  }
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON body */ }
  if (!res.ok) {
    const { message, code } = describe(res.status, body);
    throw new ApiError(message, { status: res.status, code, body });
  }
  return body;
}

export const health = () => request('/health');

export const getDocument = (docId) => request(`/documents/${encodeURIComponent(docId)}`);

export const pageUrl = (docId, page) => `${BASE}/pages/${encodeURIComponent(docId)}/${page}.png`;

export const ask = (docId, question) => request('/ask', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ doc_id: docId, question }),
});

// multipart upload via XHR so we get real upload progress (fetch has none).
// onProgress(fraction 0..1) while bytes are sent; onSent() once the upload finished and the
// server is running OCR -> NLP -> indexing (that part has no progress events).
export function uploadDocument(file, { onProgress, onSent } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', BASE + '/upload');
    xhr.responseType = 'json';
    xhr.upload.onprogress = (e) => { if (e.lengthComputable && onProgress) onProgress(e.loaded / e.total); };
    xhr.upload.onload = () => { if (onSent) onSent(); };
    xhr.onerror = () => reject(new ApiError("Can't reach the Drishti server. Is it running?", { status: 0, code: 'network' }));
    xhr.ontimeout = () => reject(new ApiError('The upload timed out.', { status: 0, code: 'timeout' }));
    xhr.onload = () => {
      const body = xhr.response;
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body);
      const { message, code } = describe(xhr.status, body);
      reject(new ApiError(message, { status: xhr.status, code, body }));
    };
    const form = new FormData();
    form.append('file', file, file.name);
    xhr.timeout = 5 * 60 * 1000; // big PDFs: OCR is the slow part
    xhr.send(form);
  });
}
