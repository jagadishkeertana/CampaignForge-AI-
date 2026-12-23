// Schedule, research and run log.
import { announce, arrive, emptyState, h } from '../dom.js';
import { AGENTS, agentName, count, duration, isRunning, money, notice, postLabel, scheduleSummary } from '../format.js';
import { researchSections } from '../evidence.js';
import { longText } from './overview.js';

const capital = (text) => text[0].toUpperCase() + text.slice(1);
const num = (n) => n.toLocaleString('en-US', { maximumFractionDigits: 1 });
const exact = (n) => n.toLocaleString('en-US', { maximumFractionDigits: 2 });
const table = (label, className, ...rows) => h('div', { class: 'table-wrap', 'data-scroll': className ?? 'totals', tabindex: 0, role: 'group', 'aria-label': label },
  h('table', { class: className }, rows));
const LONG_PLAN = 7;        // days; a shorter plan fits on a screen and needs no filter
const LONG_LOG = 12;        // entries
const opened = new Set();   // rows opened by the reader, kept across updates and tabs
const postsOnly = new Set();    // campaign ids
const agentShown = new Map();   // campaign id -> agent key

/** A button that shows and hides a row's details. They open at once; only their content fades in. */
function expander(key, detail, label, { row, name } = {}) {
  const id = `more-${key.replace(/\W+/g, '-')}`;
  const button = h('button', { type: 'button', class: 'expand', id, 'aria-controls': `${id}-detail`, 'aria-label': name }, label);
  detail.id = `${id}-detail`;
  const set = () => {
    const open = opened.has(key);
    button.setAttribute('aria-expanded', String(open));
    detail.hidden = !open;
    row?.classList.toggle('is-open', open);
  };
  button.addEventListener('click', () => {
    if (!opened.delete(key)) opened.add(key);
    set();
    if (opened.has(key)) [...detail.children].forEach((el) => arrive(el));
  });
  set();
  return button;
}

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
    cell ? money(cell.spend_usd) : '–', cell?.post ? h('span', { class: 'post-tag' }, postLabel(cell)) : null);
  const estimates = (clicks, leads) => [h('span', {}, `${num(clicks)} est. clicks`), h('span', {}, `${exact(leads)} est. leads`)];
  const days = s.days.map((d) => {
    const all = Object.values(d.cells);
    const detail = h('tr', { class: 'more' }, h('th', { scope: 'row' }, h('span', { class: 'visually-hidden' }, `Estimates for day ${d.day}`)),
      s.platforms.map(({ platform }) => h('td', { class: 'num' }, d.cells[platform] ? estimates(d.cells[platform].est_clicks, d.cells[platform].est_leads) : null)),
      h('td', { class: 'num' }, estimates(all.reduce((t, x) => t + x.est_clicks, 0), all.reduce((t, x) => t + x.est_leads, 0))));
    const row = h('tr', {});
    row.append(h('th', { scope: 'row' }, expander(`${c.id}/day/${d.day}`, detail, String(d.day), { row, name: `Day ${d.day}, estimates` })),
      ...s.platforms.map((p) => dayCell(d.cells[p.platform])), ...cells([money(d.total)]));
    return { row, detail, posts: all.some((x) => x.post) };
  });
  const body = h('tbody');
  const shown = h('p', { class: 'muted small' });
  const noPosts = h('p', { class: 'muted', hidden: true }, 'No day in this plan has a post.');
  const fill = () => {
    const now = days.filter((d) => d.posts || !postsOnly.has(c.id));
    body.replaceChildren(...now.flatMap((d) => [d.row, d.detail]));
    shown.textContent = `${now.length} of ${count(days.length, 'day')} shown`;
    noPosts.hidden = now.length > 0;
  };
  fill();
  const filter = s.days.length > LONG_PLAN ? h('div', { class: 'list-tools' },
    h('label', { class: 'check' }, h('input', { type: 'checkbox', id: 'posts-only', checked: postsOnly.has(c.id), onchange: (e) => {
      if (e.target.checked) postsOnly.add(c.id); else postsOnly.delete(c.id);
      fill();
      announce(shown.textContent);
    } }), 'Posting days only'), shown) : null;
  return [
    h('section', { class: 'block' }, h('h2', {}, 'Budget by platform'),
      table('Budget by platform', null,
        h('thead', {}, h('tr', {}, ['Platform', 'Budget', 'Share', 'Posting days', 'Est. clicks', 'Est. leads']
          .map((t, i) => h('th', { scope: 'col', class: i ? 'num' : null }, t)))),
        h('tbody', {}, s.platforms.map((p) => h('tr', {}, h('th', { scope: 'row' }, name(p.platform)),
          cells([money(p.spend), `${num((p.spend / s.total) * 100)}%`, p.posts, num(p.clicks), num(p.leads)])))),
        h('tfoot', {}, h('tr', {}, h('th', { scope: 'row' }, 'Total'),
          cells([money(s.total), '100%', sum('posts'), num(sum('clicks')), num(sum('leads'))])))),
      h('p', { class: 'muted small' }, `The plan has ${count(sum('posts'), 'posting day')}; ${count(c.queued_posts, 'post')} ${c.queued_posts === 1 ? 'is' : 'are'} queued. Clicks and leads are estimates, not results.`),
      (c.assumptions ?? []).length ? [h('h3', { class: 'assumed' }, 'Assumptions'),
        h('ul', { class: 'messages' }, c.assumptions.map((t) => h('li', {}, t)))] : null),
    h('section', { class: 'block' }, h('h2', {}, `${count(s.days.length, 'day')}, day by day`),
      c.schedule.some((r) => r.queue_status) ? h('p', { class: 'muted small' },
        'Queued: a post waits for approval. Held: it needs review and cannot be approved yet. Planned: a posting day with nothing in the queue.') : null,
      filter,
      table('Day by day schedule', 'days',
        h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Day'),
          [...s.platforms.map((p) => name(p.platform)), 'Total'].map((t) => h('th', { scope: 'col', class: 'num' }, t)))),
        body), noPosts),
  ];
}

export function researchTab(c) {
  const sections = researchSections(c.research_notes);
  const gaps = new Map((c.research_gaps || []).map((g) => [g.topic, g.reason]));
  if (!sections.length) {
    return emptyState('No research notes', isRunning(c) ? 'Notes appear here if web research is on and the researcher has finished.'
      : gaps.size ? [...gaps].map(([t, r]) => `${t}: ${r}.`).join(' ') : 'Web research was off for this run, or it returned nothing.', null);
  }
  return [
    h('p', { class: 'note' }, 'These notes come from web search and have not been verified. They are never used as product claims.'),
    h('div', { class: 'research' }, sections.map((s, n) => h('section', { class: 'block' }, h('h2', {}, s.title),
      gaps.has(s.title)
        ? h('p', { class: 'gap', role: 'status' }, h('strong', {}, 'Empty. '), `Why: ${gaps.get(s.title)}.`)
        : h('ul', {}, s.items.map((item, i) => note(c, item, `${n}-${i}`)))))),
  ];
}

/** Two lines of the note and its links; opened, the whole note and each full address. */
function note(c, item, at) {
  const text = h('p', { class: 'clip' }, item.text);
  const row = h('li', {}, text, item.urls.map(sourceLink));
  if (!item.urls.length && item.text.length < 60) { text.classList.remove('clip'); return row; }
  const detail = h('div', { class: 'more' }, h('p', { class: 'small muted' },
    item.urls.length ? item.urls.map((url) => h('span', { class: 'address' }, url)) : 'The researcher gave no link for this note.'));
  row.append(expander(`${c.id}/research/${at}`, detail, 'Details', { row, name: `Details: ${item.text.slice(0, 60)}` }), detail);
  return row;
}

function sourceLink(url) {
  let host;
  try { host = new URL(url).hostname.replace(/^www\./, ''); } catch { return null; }
  return h('a', { href: url, target: '_blank', rel: 'noopener noreferrer' }, host === 'duckduckgo.com' ? 'Source, through a search redirect' : host);
}

export function logTab(c) {
  const messages = (title, items) => h('section', { class: 'block' }, h('h2', {}, title), h('ul', { class: 'messages' }, items));
  const pick = agentShown.get(c.id) ?? 'all';
  const entries = c.events.map((e, i) => ({ agent: e.agent, el: logEntry(c, e, i) }));
  const list = h('ol', { class: 'log' });
  const shown = h('p', { class: 'muted small' });
  const fill = (agent) => {
    const now = entries.filter((e) => agent === 'all' || e.agent === agent);
    list.replaceChildren(...now.map((e) => e.el));
    shown.textContent = `${now.length} of ${count(entries.length, 'entry', 'entries')} shown`;
  };
  fill(pick);
  const agents = AGENTS.map(([k]) => k).filter((k) => entries.some((e) => e.agent === k));
  const select = h('select', { id: 'log-agent', onchange: () => { agentShown.set(c.id, select.value); fill(select.value); announce(shown.textContent); } },
    h('option', { value: 'all' }, 'All agents'), agents.map((k) => h('option', { value: k }, agentName(k))));
  select.value = pick;
  const filter = entries.length > LONG_LOG
    ? h('div', { class: 'list-tools' }, h('div', { class: 'tool tool--inline' }, h('label', { for: 'log-agent' }, 'Agent'), select), shown) : null;
  return h('div', { class: 'split split--log' },
    h('section', { class: 'block' }, h('h2', {}, 'What each agent did'), filter, c.events.length ? list
      : h('p', { class: 'muted' }, isRunning(c) ? 'The director is starting.' : 'No agent reported anything.')),
    h('div', {},
      c.errors.length ? messages('Errors', c.errors.map((t, i) => h('li', {}, message(t, `error-${i}`)))) : null,
      c.warnings.length ? messages('Warnings', c.warnings.map((t, i) => h('li', {}, message(t, `warning-${i}`)))) : null,
      c.notices.length ? messages('Assumptions', c.notices.map((t) => h('li', {}, notice(t)))) : null,
      h('section', { class: 'block' }, h('h2', {}, 'Output folder'), h('code', { class: 'command' }, c.output_dir))));
}

function logEntry(c, e, i) {
  const before = c.events[i - 1]?.at ?? c.created_at;
  const text = h('p', { class: 'muted clip' }, e.message);
  const detail = h('div', { class: 'more' }, h('p', { class: 'small muted' },
    `Reported at ${new Date(e.at).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit', second: '2-digit' })}, ${duration(before, e.at)} after ${i ? 'the entry before it' : 'the run was created'}.`));
  const row = h('li', {});
  const name = [h('strong', {}, agentName(e.agent)), e.status === 'done' ? null : ` (${e.status})`];
  row.append(h('span', { class: 'mono' }, `+${duration(c.created_at, e.at)}`),
    h('div', {}, expander(`${c.id}/log/${i}`, detail, name, { row }), text, detail));
  return row;
}

// "critic could not score linkedin: <long provider error>" keeps its first clause readable.
const message = (text, id) => (text.length < 200 ? h('p', {}, capital(text)) : [h('p', {}, `${capital(text.split(':')[0])}.`), longText(text, id)]);
