import { emptyState, h } from '../dom.js';
import { bannerUrl, forget, getCampaign, recent } from '../api.js';
import { STATUS, agentName, count, isRunning, money, scheduleSummary, when } from '../format.js';
import { verdict } from '../evidence.js';

export function homeView() {
  const list = recent();
  if (!list.length) return h('div', {}, h('div', { class: 'page-head' }, h('h1', {}, 'Campaigns')), firstRun());
  return h('div', {},
    h('div', { class: 'page-head' }, h('div', {}, h('h1', {}, 'Campaigns'),
      h('p', { class: 'muted' }, 'Started or opened in this browser.')),
    h('a', { class: 'btn', href: '#/new' }, 'New campaign')),
    h('ul', { class: 'campaigns' }, list.map(row)));
}

const firstRun = () => emptyState('No campaigns in this browser yet',
  'Write one brief and get cited copy, banners and a budget schedule to check.',
  h('a', { class: 'btn', href: '#/new' }, 'Create your first campaign'));

function row(saved) {
  const item = h('li', { class: 'campaign', 'aria-busy': 'true' },
    h('div', { class: 'campaign__thumbs skeleton' }),
    h('div', { class: 'campaign__text' }, h('p', { class: 'campaign__title' }, saved.request), h('p', { class: 'muted' }, 'Loading…')));
  getCampaign(saved.id)
    .then((c) => item.replaceChildren(...full(c)), (e) => item.replaceChildren(...missing(saved, e, item)))
    .finally(() => item.removeAttribute('aria-busy'));
  return item;
}

function full(c) {
  const banners = c.platforms.filter((p) => p.banner);
  const { total } = scheduleSummary(c.schedule);
  const facts = isRunning(c)
    ? [c.current_agent ? `${agentName(c.current_agent)} is working` : 'Starting']
    : [total ? money(total) : null, c.platforms.length ? `${count(c.queued_posts, 'post')} queued` : null].filter(Boolean);
  return [
    h('div', { class: 'campaign__thumbs' }, banners.length
      ? banners.map((p) => h('img', { src: bannerUrl(c.id, p.banner), alt: `${p.name} banner`, width: 64, height: 44, loading: 'lazy' }))
      : h('span', { class: 'muted' }, 'No banners')),
    h('div', { class: 'campaign__text' },
      h('a', { class: 'campaign__title', href: `#/c/${c.id}/overview` }, c.request),
      h('p', { class: 'muted' }, [when(c.created_at), ...facts].join(', '))),
    h('ul', { class: 'campaign__scores' }, c.platforms.filter((p) => p.score !== null).map((p) =>
      h('li', {}, h('span', { class: 'muted' }, p.name), h('span', {}, verdict(p).score ?? 'Not scored')))),
    h('span', { class: `state state--${c.status}` }, STATUS[c.status] ?? c.status),
  ];
}

function missing(saved, error, item) {
  const gone = error.status === 404;
  const remove = () => {
    forget(saved.id);
    const list = item.parentElement;
    item.remove();
    if (!list.children.length) list.replaceWith(firstRun());
  };
  return [
    h('div', { class: 'campaign__thumbs' }, h('span', { class: 'muted' }, gone ? 'Not loaded' : 'No answer')),
    h('div', { class: 'campaign__text' }, h('p', { class: 'campaign__title' }, saved.request),
      h('p', { class: 'muted' }, gone
        ? ['The API restarted and no longer holds this run. Files: ', h('code', {}, saved.output_dir ?? 'outputs')]
        : error.message)),
    gone ? h('button', { class: 'btn btn--quiet', type: 'button', onclick: remove }, 'Remove from list') : '',
  ];
}
