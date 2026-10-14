// Page image + cited-region overlay + zoom.
//
// bbox values from the API are normalized 0-1 (fractions of page width/height). The overlay is
// positioned in real pixels from the image's *displayed* size, and recomputed whenever that size
// changes (window resize, zoom, image load) via a ResizeObserver on the <img>.
import { pageUrl } from './api.js';

const ZOOM_STEPS = [0.5, 0.75, 1, 1.25, 1.5, 2, 3];
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

export class Viewer {
  constructor(els) {
    Object.assign(this, els); // viewer, stage, img, hl, hlPreview, noMatch, empty, pageLabel, zoomLabel, buttons...
    this.docId = null;
    this.pages = [];
    this.page = 1;
    this.zoom = 1;
    this.cited = null;       // {page, bbox}
    this.preview = null;     // {page, bbox}
    this.refused = false;

    this.img.addEventListener('load', () => { this.#fit(); this.#place(); this.#revealCited(); });
    new ResizeObserver(() => this.#place()).observe(this.img);
    new ResizeObserver(() => this.#fit()).observe(this.viewer);

    this.prevBtn.addEventListener('click', () => this.goTo(this.page - 1));
    this.nextBtn.addEventListener('click', () => this.goTo(this.page + 1));
    this.zoomIn.addEventListener('click', () => this.#step(1));
    this.zoomOut.addEventListener('click', () => this.#step(-1));
    this.zoomFit.addEventListener('click', () => this.setZoom(1));
    this.#updateToolbar();
  }

  setDocument(docId, pages) {
    this.docId = docId;
    this.pages = pages;
    this.cited = this.preview = null;
    this.refused = false;
    this.empty.hidden = !!docId;
    this.stage.hidden = !docId;
    this.setZoom(1);
    this.page = 0;
    if (docId) this.goTo(1); else this.#updateToolbar();
  }

  goTo(n) {
    if (!this.docId || n < 1 || n > this.pages.length) return;
    const changed = n !== this.page;
    this.page = n;
    if (changed) this.img.src = pageUrl(this.docId, n);
    this.#updateToolbar();
    this.#place();
  }

  setZoom(z) {
    this.zoom = Math.min(ZOOM_STEPS.at(-1), Math.max(ZOOM_STEPS[0], z));
    this.#fit();
    this.#updateToolbar();
  }

  // Show the cited region (source from /ask), or the "no matching region" state when refused.
  showCited(source, { refused = false } = {}) {
    this.refused = refused;
    this.preview = null;
    this.cited = source ? { page: source.page, bbox: source.bbox } : null;
    this.noMatch.hidden = !(refused && !source);
    if (refused && !source) this.viewer.scrollTo({ top: 0, behavior: 'auto' });
    if (source) {
      const wasOnPage = source.page === this.page;
      this.goTo(source.page);
      if (wasOnPage) this.#revealCited();
    }
    this.#place();
  }

  // Dashed preview of any retrieved passage (click a passage in the chat).
  showPreview(passage) {
    this.preview = passage ? { page: passage.page, bbox: passage.bbox } : null;
    if (passage) this.goTo(passage.page);
    this.#place();
  }

  clearHighlights() {
    this.cited = this.preview = null;
    this.noMatch.hidden = true;
    this.#place();
  }

  // ---- internals
  #step(dir) {
    const i = ZOOM_STEPS.findIndex((s) => s >= this.zoom - 1e-6);
    const next = ZOOM_STEPS[Math.min(ZOOM_STEPS.length - 1, Math.max(0, i + dir))];
    this.setZoom(next);
  }

  // zoom 100% = page fits the panel width; larger zooms widen the image and the panel scrolls
  #fit() {
    if (!this.img.naturalWidth) return;
    const avail = Math.max(240, this.viewer.clientWidth - 48);
    this.img.style.width = `${Math.round(avail * this.zoom)}px`;
  }

  #box(el, target) {
    const w = this.img.clientWidth, h = this.img.clientHeight;
    if (!target || target.page !== this.page || !w || !h) { el.hidden = true; return; }
    const [x0, y0, x1, y1] = target.bbox;
    const pad = 3; // breathing room around the OCR box
    el.style.left = `${x0 * w - pad}px`;
    el.style.top = `${y0 * h - pad}px`;
    el.style.width = `${(x1 - x0) * w + pad * 2}px`;
    el.style.height = `${(y1 - y0) * h + pad * 2}px`;
    el.hidden = false;
  }

  #place() {
    this.#box(this.hl, this.cited);
    this.#box(this.hlPreview, this.preview);
  }

  #revealCited() {
    if (!this.cited || this.cited.page !== this.page) return;
    requestAnimationFrame(() => this.hl.scrollIntoView({
      block: 'center', inline: 'nearest', behavior: reduceMotion ? 'auto' : 'smooth' }));
  }

  #updateToolbar() {
    const n = this.pages.length;
    this.pageLabel.textContent = n ? `Page ${this.page || 1} / ${n}` : 'No document';
    this.zoomLabel.textContent = `${Math.round(this.zoom * 100)}%`;
    const has = !!this.docId;
    this.prevBtn.disabled = !has || this.page <= 1;
    this.nextBtn.disabled = !has || this.page >= n;
    this.zoomIn.disabled = !has || this.zoom >= ZOOM_STEPS.at(-1);
    this.zoomOut.disabled = !has || this.zoom <= ZOOM_STEPS[0];
    this.zoomFit.disabled = !has;
  }
}
