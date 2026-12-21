// The proof desk: the asset on the left, the verbatim source of the selected line on the right.
import { announce, copyButton, emptyState, h, reducedMotion } from '../dom.js';
import { bannerUrl } from '../api.js';
import { count, isRunning, sentence } from '../format.js';
import { copySections, markLine, markShared, splitSource } from '../evidence.js';
import { keepSelection } from '../listing.js';
import { approval, verdictLine } from './overview.js';

const CHECKS = {
  dims: 'The banner has the wrong size.', char_limit: 'The copy is too long for the platform.',
  uncited_claim: 'A product claim has no source.', brand_rule: 'A brand rule is broken.',
  budget_math: 'The budget does not add up.', cta_present: 'The call to action is missing.',
  implied_claim: 'The copy implies something the sources do not support.', no_product_line: 'The post cites no product fact.',
  banned_topic: 'The copy mentions a topic the brand rules forbid.',
};
const RUBRIC = { visual_text_alignment: 'Banner matches the copy', cta_strength: 'Call to action' };
const FILTERS = [['all', 'All lines'], ['with', 'With a source'], ['without', 'Without a source']];
const chosen = new Map();                       // "campaign/platform" -> { id, text }, kept while polling redraws
const filters = new Map();                      // campaign id -> one of FILTERS
const narrow = matchMedia('(max-width: 60rem)');
let place = () => {};

// The connector: one line from the selected copy to its source, across the gap between the columns.
let wire = null;                                // { review, side, source, svg, path, from }
let frame = 0;
const follow = () => { frame ||= requestAnimationFrame(() => { frame = 0; trace(); }); };
const watcher = new ResizeObserver(follow);     // images and fonts arriving also move both ends
addEventListener('scroll', follow, { capture: true, passive: true });   // capture: the side panel scrolls on its own
addEventListener('resize', follow);
narrow.addEventListener('change', () => { place(); follow(); });

function trace(draw = false) {
  if (!wire?.review.isConnected) return;
  const { review, side, source, svg, path, from } = wire;
  let shown = false;
  if (from && !narrow.matches && source.isConnected) {
    const [area, a, b, panel] = [review, from, source, side].map((el) => el.getBoundingClientRect());
    const top = document.querySelector('.topbar').getBoundingClientRect().bottom;
    const y1 = a.top + a.height / 2;
    // The part of the source that can be seen; the line joins it beside the heading, or as near as it shows.
    const sourceTop = Math.max(b.top, top, panel.top);
    const sourceEnd = Math.min(b.bottom, innerHeight, panel.bottom);
    const y2 = Math.min(Math.max(b.top + 36, sourceTop + 12), sourceEnd - 12);
    shown = y1 > top && y1 < innerHeight && sourceEnd - sourceTop >= 48;
    const middle = (a.right + b.left) / 2 - area.left;
    path.setAttribute('d', `M${a.right - area.left} ${y1 - area.top}H${middle}V${y2 - area.top}H${b.left - area.left}`);
  }
  svg.classList.toggle('is-on', shown);
  path.getAnimations().forEach((x) => x.cancel());
  if (shown && draw && !reducedMotion()) {
    path.animate([{ strokeDasharray: '1', strokeDashoffset: 1 }, { strokeDasharray: '1', strokeDashoffset: 0 }], { duration: 220, easing: 'cubic-bezier(0.16, 1, 0.3, 1)' });
  }
}

function connector() {
  const NS = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(NS, 'svg');
  svg.setAttribute('class', 'wire');
  svg.setAttribute('aria-hidden', 'true');
  const path = document.createElementNS(NS, 'path');
  path.setAttribute('pathLength', '1');
  svg.append(path);
  return { svg, path };
}

const refText = (refs) => refs.map((r) => `${r.doc}, page ${r.page}`).join('; ');

export function reviewTab(c, sub) {
  if (!c.platforms.length) {
    return isRunning(c)
      ? emptyState('No assets to review yet', 'Copy and banners appear here as the agents finish them.', null)
      : emptyState('No assets to review', 'This run stopped before it made any assets. The run log shows why.',
        h('a', { class: 'btn btn--quiet', href: `#/c/${c.id}/log` }, 'Open the run log'));
  }
  const p = c.platforms.find((x) => x.platform === sub) ?? c.platforms[0];
  const key = `${c.id}/${p.platform}`;
  const sections = copySections(p);
  const lines = sections.flatMap((s) => s.lines);
  const cited = lines.filter((l) => l.citation || l.label);
  const source = h('section', { class: 'source', 'aria-label': 'Source of the selected line', 'aria-live': 'polite' });
  const side = h('aside', { class: 'review__side', 'aria-label': 'Evidence and critic', 'data-scroll': 'side' }, scorecard(p));

  const nodes = new Map();
  const groups = sections.map((s) => ({ lines: s.lines, el: h('section', { class: 'copy' }, h('h3', {}, s.title),
    h('ul', {}, s.lines.map((l) => {
      const words = h('span', { class: 'line__words' }, l.text);
      const button = h('button', { type: 'button', id: l.id, class: `line${cited.includes(l) ? ' line--cited' : ''}`, onclick: () => select(l, true) },
        l.mark ? h('span', { class: 'line__mark' }, l.mark) : null,
        h('span', { class: 'line__text' }, words, l.onScreen ? h('span', { class: 'line__screen' }, `On screen: ${l.onScreen}`) : null),
        h('span', { class: 'line__ref' }, cited.includes(l) ? 'Source' : ''));
      const item = h('li', { class: l.mark ? (l.mark.length > 2 ? 'has-mark' : 'has-mark has-mark--short') : null }, button);
      nodes.set(l.id, { line: l, button, item, words });
      return item;
    }))) }));
  const none = h('div', { class: 'copy copy__none', hidden: true }, h('p', {}, ''),
    h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => { setFilter('all'); document.getElementById('lines-all').focus(); } }, 'Show all lines'));
  const review = h('div', { class: 'review' });
  const { svg, path } = connector();
  wire = { review, side, source, svg, path, from: null };
  watcher.disconnect();
  watcher.observe(review);
  watcher.observe(side);

  const filter = () => filters.get(c.id) ?? 'all';
  const visible = () => lines.filter((l) => filter() === 'all' || cited.includes(l) === (filter() === 'with'));

  function select(l, byUser) {
    if (l) chosen.set(key, { id: l.id, text: l.text });
    nodes.forEach(({ line, button, words }) => {
      const on = line === l;
      button.setAttribute('aria-pressed', String(on));
      const quotes = on && l.citation ? l.citation.sources.map((s) => splitSource(s).quote) : [];
      words.classList.toggle('is-new', on && Boolean(byUser));
      words.replaceChildren(...(quotes.length ? marked(markLine(l.text, quotes)) : [line.text]));
    });
    source.remove();
    place = () => {};
    if (l) {
      source.replaceChildren(h('div', { class: byUser ? 'source__body is-new' : 'source__body' }, sourceBody(l)));
      // Wide: beside the copy. Narrow: straight under the line it explains.
      place = () => { if (narrow.matches) nodes.get(l.id).item.append(source); else side.prepend(source); };
      place();
      if (byUser) side.scrollTop = 0;
    }
    wire.from = l && cited.includes(l) ? nodes.get(l.id).button : null;
    if (byUser) trace(true); else follow();
  }

  function applyFilter(byUser) {
    const now = visible();
    nodes.forEach(({ line, item }) => { item.hidden = !now.includes(line); });
    groups.forEach((g) => { g.el.hidden = !g.lines.some((l) => now.includes(l)); });
    none.hidden = now.length > 0;
    none.firstChild.textContent = filter() === 'with' ? `No ${p.name} line has a source.` : `Every ${p.name} line has a source.`;
    const before = chosen.get(key);
    const next = keepSelection(now, before ?? (now.find((l) => cited.includes(l)) || null));
    select(next, byUser && next?.id !== before?.id);
    if (byUser) announce(`${now.length} of ${count(lines.length, 'line')} shown`);
  }
  function setFilter(value) {
    filters.set(c.id, value);
    document.getElementById(`lines-${value}`).checked = true;
    applyFilter(true);
  }

  // Up and Down step through the lines that are shown, but only from a line, so the page still scrolls elsewhere.
  const step = (e) => {
    const by = { ArrowUp: -1, ArrowDown: 1 }[e.key];
    if (!by || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || !e.target.matches('.line')) return;
    e.preventDefault();
    const now = visible();
    const next = now[now.findIndex((l) => l.id === e.target.id) + by];
    if (!next) return;
    select(next, true);
    nodes.get(next.id).button.focus();
  };
  const copy = h('div', { class: 'lines', onkeydown: step }, groups.map((g) => g.el), none);
  const tools = h('fieldset', { class: 'line-filter' }, h('legend', { class: 'visually-hidden' }, 'Show'),
    h('div', { class: 'seg seg--text' }, FILTERS.map(([value, label]) => h('label', {},
      h('input', { type: 'radio', name: 'lines', id: `lines-${value}`, value, checked: filter() === value, onchange: () => setFilter(value) }),
      h('span', {}, label)))));
  applyFilter(false);

  return [
    h('nav', { class: 'switch', 'aria-label': 'Platform' }, c.platforms.map((x) => h('a', {
      id: `to-${x.platform}`, href: `#/c/${c.id}/review/${x.platform}`, 'aria-current': x === p ? 'true' : null }, x.name))),
    fill(review,
      h('article', { class: 'sheet proof', 'aria-label': `${p.name} asset` },
        p.banner ? h('figure', { class: 'proof__banner' },
          h('img', { src: bannerUrl(c.id, p.banner), alt: `${p.name} banner. Headline: ${p.headline}. Button: ${p.cta}.`, width: 1200, height: 628 }),
          h('figcaption', {}, h('a', { href: bannerUrl(c.id, p.banner), target: '_blank', rel: 'noopener' }, 'Open the banner at full size')))
          : h('p', { class: 'proof__none muted' }, isRunning(c) ? 'The designer has not made this banner yet.' : 'This run made no banner for this platform.'),
        h('div', { class: 'proof__head' },
          h('div', {}, h('h2', {}, p.headline), h('p', { class: 'muted' }, cited.length
            ? `${count(cited.length, 'line')} with a source. Select any line to check it.` : 'No line has a source.')),
          copyButton('Copy text', p.post_text, { id: 'copy-text' })),
        tools, copy),
      side, svg),
    isRunning(c) ? null : approval(c),
  ];
}

const fill = (el, ...children) => { el.append(...children); return el; };
const marked = (parts) => parts.map((x) => (x.match ? h('mark', {}, x.text) : x.text));

function sourceBody(l) {
  if (!l.citation && l.label) {
    return [h('h2', {}, 'Source'), h('p', {}, `Cites ${refText(splitSource(l.label).refs) || l.label}. The API sent no quote for this line.`)];
  }
  if (!l.citation) {
    return [h('h2', {}, 'No source'),
      h('p', {}, 'No source is attached to this line. Read it as ad copy, and check that it makes no product claim.')];
  }
  return [h('h2', {}, l.citation.sources.length > 1 ? 'Sources' : 'Source'),
    l.citation.sources.map((s) => {
      const { quote, refs } = splitSource(s);
      return h('figure', { class: 'quote' },
        h('blockquote', {}, marked(markShared(quote, l.text))),
        h('figcaption', {}, refText(refs) || 'No page given'));
    }),
    h('p', { class: 'small muted' }, 'Quoted word for word from your brand documents. Wording shared with the line is marked.')];
}

function scorecard(p) {
  return h('section', { class: 'score' }, h('h2', {}, 'Critic'), verdictLine(p),
    h('dl', { class: 'rubric' }, Object.entries(p.rubric).map(([k, v]) => h('div', {}, h('dt', {}, RUBRIC[k] ?? sentence(k)), h('dd', {}, `${v} of 2`)))),
    p.hard_failures.length ? [h('h3', {}, 'Failed checks'), h('ul', {}, p.hard_failures.map((f) => h('li', {}, CHECKS[f] ?? sentence(f))))] : null,
    p.fixes.length ? [h('h3', {}, 'Suggested fixes'), h('ul', {}, p.fixes.map((f) => h('li', {}, f)))] : null);
}
