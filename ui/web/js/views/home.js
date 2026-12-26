import { arrive, emptyState, h, reducedMotion } from '../dom.js';
import { bannerUrl, getCampaign, getCampaigns } from '../api.js';
import { indexNote } from '../companies.js';
import { STATUS, agentName, companyHref, count, isRunning, money, scheduleSummary, when } from '../format.js';
import { campaignScore, verdict } from '../evidence.js';
import { DEFAULT_VIEW, SORTS, STATUS_FILTERS, arrange, isFiltered } from '../listing.js';

const POLL_MS = 2000;                   // as often as a campaign's own page
const STEP = 50;                        // rows asked for at a time
const MOST = 200;                       // the most the API lists
const views = new Map();                // one per company, kept while the page is open, so coming back finds the same list

/** The campaigns of one company, or of the default documents when there is no company. */
export function homeView(company = null) {
  const key = company?.id ?? '';
  if (!views.has(key)) views.set(key, { ...DEFAULT_VIEW });
  const create = h('a', { class: 'btn', href: companyHref(company?.id, 'new') }, 'New campaign');
  const body = h('div', {});
  const page = h('div', {},
    h('div', { class: 'page-head' }, h('div', {}, h('h1', {}, 'Campaigns'), company ? h('p', { class: 'muted' }, company.name) : null),
      h('div', { class: 'actions' }, company ? h('a', { class: 'btn btn--quiet', href: companyHref(company.id, 'setup') }, 'Documents') : null, create)),
    indexNote(company), body);
  const load = async (limit) => {
    body.replaceChildren(h('p', { class: 'muted' }, 'Loading…'));
    body.setAttribute('aria-busy', 'true');
    try {
      const { campaigns, total } = await getCampaigns(company?.id, limit);
      create.hidden = !campaigns.length;        // the first one has its own button below
      body.replaceChildren(...(campaigns.length ? listing(campaigns, views.get(key), () => page.isConnected) : [firstRun(company)]));
      if (total > campaigns.length) body.append(older(campaigns.length, total, () => load(limit + STEP)));
    } catch (error) {
      body.replaceChildren(h('div', { class: 'note note--error', role: 'alert' }, h('p', {}, error.message),
        h('button', { class: 'link', type: 'button', onclick: () => load(limit) }, 'Try again')));
    } finally { body.removeAttribute('aria-busy'); }
  };
  load(STEP);
  return page;
}

const older = (shown, total, more) => h('div', { class: 'older' }, h('p', { class: 'muted small' }, `The newest ${shown} of ${total} campaigns are listed.`),
  shown < MOST ? h('button', { class: 'btn btn--quiet', type: 'button', onclick: more }, 'List older campaigns') : null);

/** The search tools and the rows, for the campaigns the API listed. */
function listing(saved, view, onPage) {
  const list = h('ul', { class: 'campaigns' });
  const result = h('p', { class: 'results muted', role: 'status' });
  const nothing = h('div', { class: 'empty', hidden: true }, h('h2', {}, 'No campaigns match'),
    h('p', {}, 'Nothing here fits this search and status together.'),
    h('button', { class: 'btn', type: 'button', onclick: () => {
      Object.assign(view, { query: '', status: 'all' });
      search.value = ''; status.value = 'all';
      show(true);
      search.focus();
    } }, 'Clear filters'));
  const search = h('input', { id: 'find', type: 'search', autocomplete: 'off', placeholder: 'Brief or headline', value: view.query,
    oninput: () => { view.query = search.value; show(true); } });
  const pick = (id, options, key) => {
    const el = h('select', { id, onchange: () => { view[key] = el.value; show(true); } }, options.map(([v, label]) => h('option', { value: v }, label)));
    el.value = view[key];
    return el;
  };
  const status = pick('filter-status', STATUS_FILTERS, 'status');
  const sort = pick('sort', SORTS, 'sort');
  const tools = h('div', { class: 'tools', role: 'search', 'aria-label': 'Find campaigns' },
    h('div', { class: 'tool tool--wide' }, h('label', { for: 'find' }, 'Search'), search),
    h('div', { class: 'tool' }, h('label', { for: 'filter-status' }, 'Status'), status),
    h('div', { class: 'tool' }, h('label', { for: 'sort' }, 'Sort by'), sort));

  const entries = saved.map((s) => ({ id: s.id, created: s.created_at, text: s.request, status: null, scoring: 'pending', lowest: null, loading: true }));

  /** Put the matching rows on the page in order. `moved`: the reader asked for it, so rows slide to their places. */
  function show(moved = false) {
    const loading = entries.filter((e) => e.loading).length;
    // A run that is still loading has no status yet: keep its row until it can be judged.
    const visible = arrange(entries, view);
    const unknown = view.status === 'all' ? [] : arrange(entries.filter((e) => e.loading), { ...view, status: 'all' });
    const rows = [...visible, ...unknown].map((e) => e.row);
    const before = new Map([...list.children].map((el) => [el, el.getBoundingClientRect().top]));
    if (rows.length !== list.children.length || rows.some((el, i) => el !== list.children[i])) {
      const focused = list.contains(document.activeElement) ? document.activeElement : null;
      list.replaceChildren(...rows);
      // A run that has just finished leaves the Running filter: go on from the next row, not from the top of the page.
      if (focused) (focused.isConnected ? focused : list.querySelector('a, button') ?? search).focus({ preventScroll: true });
      if (moved && !reducedMotion()) {
        for (const el of rows) {
          const shift = before.has(el) ? before.get(el) - el.getBoundingClientRect().top : null;
          if (shift === null) arrive(el, { ms: 220 });
          else if (shift) el.animate([{ transform: `translateY(${shift}px)` }, { transform: 'none' }], { duration: 220, easing: 'cubic-bezier(0.65, 0, 0.35, 1)' });
        }
      }
    }
    nothing.hidden = rows.length > 0;
    list.hidden = rows.length === 0;
    const text = loading && view.status !== 'all' ? 'Loading…'
      : isFiltered(view) ? `${visible.length} of ${count(entries.length, 'campaign')}` : count(entries.length, 'campaign');
    if (result.textContent !== text) result.textContent = text;
  }

  entries.forEach((entry, i) => { entry.row = row(saved[i], entry, show, onPage); });
  show();
  return [tools, result, list, nothing];
}

const firstRun = (company) => emptyState(company ? `No campaigns for ${company.name} yet` : 'No campaigns yet',
  'Write one brief and get cited copy, banners and a budget schedule to check.',
  h('a', { class: 'btn', href: companyHref(company?.id, 'new') }, 'Create your first campaign'));

/** One row. A running campaign is asked for again until it ends; its row is redrawn only when something changed. */
function row(saved, entry, show, onPage) {
  const item = h('li', { class: 'campaign', 'aria-busy': 'true' },
    h('div', { class: 'campaign__thumbs skeleton' }),
    h('div', { class: 'campaign__text' }, h('p', { class: 'campaign__title' }, saved.request), h('p', { class: 'muted' }, 'Loading…')));
  let shown = '';
  const fill = (...content) => {
    const focused = item.contains(document.activeElement);
    item.replaceChildren(...content);
    if (focused) item.querySelector('a, button')?.focus({ preventScroll: true });
  };
  const again = (ms) => setTimeout(() => { if (onPage()) load(); }, ms);
  const load = () => getCampaign(saved.id).then((c) => {
    if (isRunning(c)) again(POLL_MS);
    const json = JSON.stringify(c);
    if (json === shown) return;
    shown = json;
    Object.assign(entry, { created: c.created_at, status: c.status, ...campaignScore(c.platforms, isRunning(c)),
      text: [c.request, ...c.platforms.map((p) => p.headline)].join('\n') });
    fill(...full(c, entry));
  }, (e) => {
    if (shown && e.status !== 404) { again(POLL_MS * 2); return; }      // keep the last answer and keep trying
    Object.assign(entry, { status: null, scoring: 'pending', lowest: null });
    fill(...missing(saved, e));
  }).finally(() => {
    item.removeAttribute('aria-busy');
    entry.loading = false;
    show();
  });
  load();
  return item;
}

function full(c, { scoring, lowest }) {
  const banners = c.platforms.filter((p) => p.banner);
  const { total } = scheduleSummary(c.schedule);
  const facts = isRunning(c)
    ? [c.current_agent ? `${agentName(c.current_agent)} is working` : 'Starting']
    : [total ? money(total) : null, c.platforms.length ? `${count(c.queued_posts, 'post')} queued` : null].filter(Boolean);
  if (scoring === 'partly') facts.push('Partly scored');
  // Narrow screens hide the score column, so the value the list sorts by is written here instead.
  const score = scoring === 'none' ? 'Not scored' : lowest === null ? null : `lowest score ${lowest}/10`;
  return [
    h('div', { class: 'campaign__thumbs' }, banners.length
      ? banners.map((p) => h('img', { src: bannerUrl(c.id, p.banner), alt: `${p.name} banner`, width: 64, height: 44, loading: 'lazy' }))
      : h('span', { class: 'muted' }, 'No banners')),
    h('div', { class: 'campaign__text' },
      h('a', { class: 'campaign__title', href: `#/c/${c.id}/overview` }, c.request),
      h('p', { class: 'muted' }, [when(c.created_at), ...facts].join(', '),
        score ? h('span', { class: 'campaign__lowest' }, `, ${score}`) : null)),
    h('ul', { class: 'campaign__scores' }, c.platforms.filter((p) => p.score !== null).map((p) =>
      h('li', {}, h('span', { class: 'muted' }, p.name), h('span', {}, verdict(p).score ?? 'Not scored')))),
    h('span', { class: `state state--${c.status}` }, STATUS[c.status] ?? c.status),
  ];
}

function missing(saved, error) {
  return [
    h('div', { class: 'campaign__thumbs' }, h('span', { class: 'muted' }, 'No answer')),
    h('div', { class: 'campaign__text' }, h('p', { class: 'campaign__title' }, saved.request), h('p', { class: 'muted' }, error.message)),
    h('span', { class: `state state--${saved.status}` }, STATUS[saved.status] ?? saved.status),
  ];
}
