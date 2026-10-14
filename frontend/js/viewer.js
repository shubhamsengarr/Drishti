// Page image + layout-region outlines + cited-region highlight + zoom + page thumbnails.
//
// REAL behaviour (unchanged from the working Phase 5 viewer): every bbox from the API is normalized
// 0-1 (fractions of the page), so all overlays are positioned in pixels from the image's *displayed*
// size and re-positioned whenever that size changes (resize, zoom, page load) via a ResizeObserver.
// VISUALS come from the reference: dashed teal outlines with a mono type label for detected regions,
// a #FFE066 fill + accent outline + "cited" pill for the answer's region, and a red "NO MATCHING
// REGION" pill centred over the page when a question is refused.
import { pageUrl } from './api.js';

const ZOOM_STEPS = [0.5, 0.75, 1, 1.25, 1.5, 2, 3];
const BASE_MAX = 600;   // the reference's page card is max 600px wide at 100%
const HEADER_H = 64;
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const TYPE_LABEL = { heading: 'heading', paragraph: 'paragraph', table_row: 'table row' };

const make = (cls, text) => {
  const n = document.createElement('div');
  n.className = cls;
  if (text) n.textContent = text;
  return n;
};

export class Viewer {
  constructor(els) {
    Object.assign(this, els);
    this.docId = null;
    this.pages = [];
    this.regions = [];
    this.page = 0;
    this.zoom = 1;
    this.cited = null;      // {page, bbox}
    this.preview = null;    // {page, bbox}

    this.regionLayer = make('');
    this.regionLayer.style.cssText = 'position:absolute;inset:0';
    this.citedEl = make('rbox cited region');
    this.badgeEl = make('citebadge pop');
    this.previewEl = make('rbox preview');
    this.overlay.append(this.regionLayer, this.previewEl, this.citedEl, this.badgeEl);
    [this.citedEl, this.badgeEl, this.previewEl].forEach((e) => { e.hidden = true; });

    this.img.addEventListener('load', () => { this.#fit(); this.#place(); this.#reveal(); });
    new ResizeObserver(() => this.#place()).observe(this.img);
    new ResizeObserver(() => this.#fit()).observe(this.scroll);

    this.zoomIn.addEventListener('click', () => this.#step(1));
    this.zoomOut.addEventListener('click', () => this.#step(-1));
    this.zoomLabel.addEventListener('click', () => this.setZoom(1));
    this.#toolbar();
  }

  setDocument(docId, pages, regions = []) {
    this.docId = docId;
    this.pages = pages;
    this.regions = regions;
    this.cited = this.preview = null;
    this.noMatch.hidden = true;
    this.empty.hidden = !!docId;
    this.scroll.hidden = this.pager.hidden = !docId;
    this.zoom = 1;
    this.page = 0;
    this.#thumbs();
    if (docId) this.goTo(1); else { this.img.removeAttribute('src'); this.#toolbar(); }
  }

  goTo(n) {
    if (!this.docId || n < 1 || n > this.pages.length) return;
    const changed = n !== this.page;
    this.page = n;
    if (changed) this.img.src = pageUrl(this.docId, n);
    this.#toolbar();
    this.#place();
  }

  setZoom(z) {
    this.zoom = Math.min(ZOOM_STEPS.at(-1), Math.max(ZOOM_STEPS[0], z));
    this.#fit();
    this.#toolbar();
  }

  // source from /ask ({page, bbox}) or null; refused -> the red "no matching region" pill
  showCited(source, { refused = false } = {}) {
    this.preview = null;
    this.cited = source ? { page: source.page, bbox: source.bbox } : null;
    this.noMatch.hidden = !(refused && !source);
    if (!this.noMatch.hidden) {   // replay the pill's pop-in each time
      const pill = this.noMatch.firstElementChild;
      pill.style.animation = 'none'; void pill.offsetWidth; pill.style.animation = '';
    }
    if (source) {
      const same = source.page === this.page;
      this.goTo(source.page);
      if (same) this.#reveal();
    }
    this.#place();
  }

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
    this.setZoom(ZOOM_STEPS[Math.min(ZOOM_STEPS.length - 1, Math.max(0, i + dir))]);
  }

  // 100% = the reference's 600px card (or the panel width if narrower); zoom scales the image width
  #fit() {
    if (!this.img.naturalWidth) return;
    const base = Math.min(BASE_MAX, Math.max(240, this.scroll.clientWidth - 8));
    this.img.style.width = `${Math.round(base * this.zoom)}px`;
  }

  #px(el, bbox, pad) {
    const w = this.img.clientWidth, h = this.img.clientHeight;
    const [x0, y0, x1, y1] = bbox;
    el.style.left = `${x0 * w - pad}px`;
    el.style.top = `${y0 * h - pad}px`;
    el.style.width = `${(x1 - x0) * w + pad * 2}px`;
    el.style.height = `${(y1 - y0) * h + pad * 2}px`;
  }

  #place() {
    const w = this.img.clientWidth, h = this.img.clientHeight;
    const ready = this.docId && w && h;

    // detected layout regions: dashed teal outline + type label (the reference's .region)
    this.regionLayer.replaceChildren();
    if (ready) {
      const c = this.cited && this.cited.page === this.page ? this.cited.bbox : null;
      for (const r of this.regions) {
        if (r.page !== this.page) continue;
        if (c && r.bbox[0] >= c[0] - 0.01 && r.bbox[1] >= c[1] - 0.01 && r.bbox[2] <= c[2] + 0.01 && r.bbox[3] <= c[3] + 0.01) continue; // drawn as the cited region instead
        const box = make('rbox dash region');
        this.#px(box, r.bbox, 3);
        // table rows sit too close together for a label above each one; their outline is enough
        if (r.type !== 'table_row') box.append(make('rtag', TYPE_LABEL[r.type] || r.type));
        this.regionLayer.append(box);
      }
    }

    const show = (el, target, pad) => {
      if (!ready || !target || target.page !== this.page) { el.hidden = true; return false; }
      this.#px(el, target.bbox, pad);
      el.hidden = false;
      return true;
    };
    show(this.previewEl, this.preview, 3);
    if (show(this.citedEl, this.cited, 3)) {
      this.badgeEl.textContent = `cited · page ${this.cited.page}`;
      const x1 = this.cited.bbox[2] * w + 3, y0 = this.cited.bbox[1] * h - 3;
      this.badgeEl.style.left = 'auto';
      this.badgeEl.style.right = `${Math.max(0, w - x1) - 6}px`;
      this.badgeEl.style.top = `${y0 - 28}px`;
      this.badgeEl.hidden = false;
    } else {
      this.badgeEl.hidden = true;
    }
  }

  // scroll the highlight into view, but only when it is not already comfortably visible
  #reveal() {
    if (!this.cited || this.cited.page !== this.page) return;
    requestAnimationFrame(() => {
      const r = this.citedEl.getBoundingClientRect();
      if (!r.height || (r.top > HEADER_H + 24 && r.bottom < window.innerHeight - 24)) return;
      this.citedEl.scrollIntoView({ block: 'center', behavior: reduceMotion ? 'auto' : 'smooth' });
    });
  }

  #thumbs() {
    this.thumbs.replaceChildren();
    this.pages.forEach((p) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'thumb';
      b.dataset.page = p.page;
      b.setAttribute('aria-label', `Page ${p.page}`);
      b.style.backgroundImage = `url("${pageUrl(this.docId, p.page)}")`;
      b.addEventListener('click', () => this.goTo(p.page));
      this.thumbs.append(b);
    });
  }

  #toolbar() {
    const n = this.pages.length;
    this.pageLabel.textContent = n ? `Page ${this.page || 1} of ${n}` : 'No document';
    this.zoomLabel.textContent = `${Math.round(this.zoom * 100)}%`;
    const has = !!this.docId;
    this.zoomIn.disabled = !has || this.zoom >= ZOOM_STEPS.at(-1);
    this.zoomOut.disabled = !has || this.zoom <= ZOOM_STEPS[0];
    this.zoomLabel.disabled = !has;
    for (const b of this.thumbs.children) {
      const on = Number(b.dataset.page) === this.page;
      b.style.outline = on ? '2px solid var(--accent)' : 'none';   // the reference's current-page thumbnail
      b.style.outlineOffset = '2px';
      b.style.opacity = on ? '1' : '.55';
    }
  }
}
