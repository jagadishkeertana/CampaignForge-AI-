// The proof desk: the asset on the left, the verbatim source of the selected line on the right.
import { copyButton, emptyState, h } from '../dom.js';
import { bannerUrl } from '../api.js';
import { count, isRunning, sentence } from '../format.js';
import { copySections, markShared, splitSource } from '../evidence.js';
import { verdictLine } from './overview.js';

const CHECKS = {
  dims: 'The banner has the wrong size.', char_limit: 'The copy is too long for the platform.',
  uncited_claim: 'A product claim has no source.', brand_rule: 'A brand rule is broken.',
  budget_math: 'The budget does not add up.', cta_present: 'The call to action is missing.',
  implied_claim: 'The copy implies something the sources do not support.', no_product_line: 'The post cites no product fact.',
  banned_topic: 'The copy mentions a topic the brand rules forbid.',
};
const RUBRIC = { visual_text_alignment: 'Banner matches the copy', cta_strength: 'Call to action' };
const chosen = new Map();                       // "campaign/platform" -> line id, kept while polling redraws
const narrow = matchMedia('(max-width: 60rem)');
let place = () => {};
narrow.addEventListener('change', () => place());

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
  const side = h('aside', { class: 'review__side', 'aria-label': 'Evidence and critic' }, scorecard(p));

  const nodes = new Map();
  const copy = sections.map((s) => h('section', { class: 'copy' }, h('h3', {}, s.title),
    h('ul', {}, s.lines.map((l) => {
      const button = h('button', { type: 'button', id: l.id, class: `line${cited.includes(l) ? ' line--cited' : ''}`, onclick: () => select(l, true) },
        l.mark ? h('span', { class: 'line__mark' }, l.mark) : null,
        h('span', { class: 'line__text' }, l.text, l.onScreen ? h('span', { class: 'line__screen' }, `On screen: ${l.onScreen}`) : null),
        h('span', { class: 'line__ref' }, cited.includes(l) ? 'Source' : ''));
      const item = h('li', { class: l.mark ? (l.mark.length > 2 ? 'has-mark' : 'has-mark has-mark--short') : null }, button);
      nodes.set(l.id, { button, item });
      return item;
    }))));

  function select(l, byUser) {
    chosen.set(key, l.id);
    nodes.forEach(({ button }, id) => button.setAttribute('aria-pressed', String(id === l.id)));
    source.replaceChildren(h('div', { class: byUser ? 'source__body is-new' : 'source__body' }, sourceBody(l)));
    // Wide: beside the copy. Narrow: straight under the line it explains.
    place = () => { if (narrow.matches) nodes.get(l.id).item.append(source); else side.prepend(source); };
    place();
  }
  const start = lines.find((l) => l.id === chosen.get(key)) ?? cited[0] ?? lines[0];
  if (start) select(start, false);

  return [
    h('nav', { class: 'switch', 'aria-label': 'Platform' }, c.platforms.map((x) => h('a', {
      id: `to-${x.platform}`, href: `#/c/${c.id}/review/${x.platform}`, 'aria-current': x === p ? 'true' : null }, x.name))),
    h('div', { class: 'review' },
      h('article', { class: 'sheet proof', 'aria-label': `${p.name} asset` },
        p.banner ? h('figure', { class: 'proof__banner' },
          h('img', { src: bannerUrl(c.id, p.banner), alt: `${p.name} banner. Headline: ${p.headline}. Button: ${p.cta}.`, width: 1200, height: 628 }),
          h('figcaption', {}, h('a', { href: bannerUrl(c.id, p.banner), target: '_blank', rel: 'noopener' }, 'Open the banner at full size')))
          : h('p', { class: 'proof__none muted' }, isRunning(c) ? 'The designer has not made this banner yet.' : 'This run made no banner for this platform.'),
        h('div', { class: 'proof__head' },
          h('div', {}, h('h2', {}, p.headline), h('p', { class: 'muted' }, cited.length
            ? `${count(cited.length, 'line')} with a source. Select any line to check it.` : 'No line has a source.')),
          copyButton('Copy text', p.post_text)),
        copy),
      side),
  ];
}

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
        h('blockquote', {}, markShared(quote, l.text).map((x) => (x.match ? h('mark', {}, x.text) : x.text))),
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
