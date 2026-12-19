// Schedule, research and run log.
import { emptyState, h } from '../dom.js';
import { agentName, count, duration, isRunning, money, notice, scheduleSummary } from '../format.js';
import { researchSections } from '../evidence.js';
import { longText } from './overview.js';

const capital = (text) => text[0].toUpperCase() + text.slice(1);
const num = (n) => n.toLocaleString('en-US', { maximumFractionDigits: 1 });
const table = (label, className, ...rows) => h('div', { class: 'table-wrap', tabindex: 0, role: 'group', 'aria-label': label },
  h('table', { class: className }, rows));
const cells = (values) => values.map((v) => h('td', { class: 'num' }, String(v)));

export function scheduleTab(c) {
  if (!c.schedule.length) {
    return emptyState('No schedule yet', isRunning(c) ? 'The strategist plans the budget after the banners are made.'
      : 'This run stopped before the budget was planned.', null);
  }
  const s = scheduleSummary(c.schedule);
  const name = (key) => c.platforms.find((p) => p.platform === key)?.name ?? key;
  const sum = (key) => s.platforms.reduce((t, p) => t + p[key], 0);
  const dayCell = (cell) => h('td', { class: `num${cell?.post ? ' is-post' : ''}` },
    cell ? money(cell.spend_usd) : '–', cell?.post ? h('span', { class: 'post-tag' }, 'Post') : null);
  return [
    h('section', { class: 'block' }, h('h2', {}, 'Budget by platform'),
      table('Budget by platform', null,
        h('thead', {}, h('tr', {}, ['Platform', 'Budget', 'Share', 'Posting days', 'Est. clicks', 'Est. leads']
          .map((t, i) => h('th', { scope: 'col', class: i ? 'num' : null }, t)))),
        h('tbody', {}, s.platforms.map((p) => h('tr', {}, h('th', { scope: 'row' }, name(p.platform)),
          cells([money(p.spend), `${num((p.spend / s.total) * 100)}%`, p.posts, num(p.clicks), num(p.leads)])))),
        h('tfoot', {}, h('tr', {}, h('th', { scope: 'row' }, 'Total'),
          cells([money(s.total), '100%', sum('posts'), num(sum('clicks')), num(sum('leads'))])))),
      h('p', { class: 'muted small' }, `The plan has ${count(sum('posts'), 'posting day')}; ${count(c.queued_posts, 'post')} ${c.queued_posts === 1 ? 'is' : 'are'} queued. Clicks and leads are estimates, not results.`)),
    h('section', { class: 'block' }, h('h2', {}, `${count(s.days.length, 'day')}, day by day`),
      table('Day by day schedule', 'days',
        h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Day'),
          [...s.platforms.map((p) => name(p.platform)), 'Total'].map((t) => h('th', { scope: 'col', class: 'num' }, t)))),
        h('tbody', {}, s.days.map((d) => h('tr', {}, h('th', { scope: 'row' }, String(d.day)),
          s.platforms.map((p) => dayCell(d.cells[p.platform])), cells([money(d.total)])))))),
  ];
}

export function researchTab(c) {
  const sections = researchSections(c.research_notes);
  if (!sections.length) {
    return emptyState('No research notes', isRunning(c) ? 'Notes appear here if web research is on and the researcher has finished.'
      : 'Web research was off for this run, or it returned nothing.', null);
  }
  return [
    h('p', { class: 'note' }, 'These notes come from web search and have not been verified. They are never used as product claims.'),
    h('div', { class: 'research' }, sections.map((s) => h('section', { class: 'block' }, h('h2', {}, s.title),
      h('ul', {}, s.items.map((item) => h('li', {}, h('p', {}, item.text), item.urls.map(sourceLink))))))),
  ];
}

function sourceLink(url) {
  let host;
  try { host = new URL(url).hostname.replace(/^www\./, ''); } catch { return null; }
  return h('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, host === 'duckduckgo.com' ? 'Source, through a search redirect' : host);
}

export function logTab(c) {
  const messages = (title, items) => h('section', { class: 'block' }, h('h2', {}, title), h('ul', { class: 'messages' }, items));
  return h('div', { class: 'split split--log' },
    h('section', { class: 'block' }, h('h2', {}, 'What each agent did'), c.events.length
      ? h('ol', { class: 'log' }, c.events.map((e) => h('li', {}, h('span', { class: 'mono' }, `+${duration(c.created_at, e.at)}`),
        h('div', {}, h('p', {}, h('strong', {}, agentName(e.agent)), e.status === 'done' ? null : ` (${e.status})`), h('p', { class: 'muted' }, e.message)))))
      : h('p', { class: 'muted' }, isRunning(c) ? 'The director is starting.' : 'No agent reported anything.')),
    h('div', {},
      c.errors.length ? messages('Errors', c.errors.map((t, i) => h('li', {}, message(t, `error-${i}`)))) : null,
      c.warnings.length ? messages('Warnings', c.warnings.map((t, i) => h('li', {}, message(t, `warning-${i}`)))) : null,
      c.notices.length ? messages('Assumptions', c.notices.map((t) => h('li', {}, notice(t)))) : null,
      h('section', { class: 'block' }, h('h2', {}, 'Output folder'), h('code', { class: 'command' }, c.output_dir))));
}

// "critic could not score linkedin: <long provider error>" keeps its first clause readable.
const message = (text, id) => (text.length < 200 ? h('p', {}, capital(text)) : [h('p', {}, `${capital(text.split(':')[0])}.`), longText(text, id)]);
