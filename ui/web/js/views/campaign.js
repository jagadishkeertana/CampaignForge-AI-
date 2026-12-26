// The frame around one campaign: title, status, kit download, tabs.
import { emptyState, h } from '../dom.js';
import { kitUrl } from '../api.js';
import { companyName } from '../companies.js';
import { STATUS, companyHref, duration, isRunning, when } from '../format.js';
import { overviewTab } from './overview.js';
import { reviewTab } from './review.js';
import { logTab, researchTab, scheduleTab } from './details.js';

const TABS = [['overview', 'Overview', overviewTab], ['review', 'Review', reviewTab], ['schedule', 'Schedule', scheduleTab],
  ['research', 'Research', researchTab], ['log', 'Run log', logTab]];

const clock = (c) => (isRunning(c) ? `Running for ${duration(c.created_at, Date.now())}`
  : `${when(c.created_at)}${c.finished_at && c.status !== 'interrupted' ? `, took ${duration(c.created_at, c.finished_at)}` : ''}`);

export function refreshClock(c) {
  const el = document.getElementById('clock');
  if (el) el.textContent = clock(c);
}

export function campaignView(c, { tab, sub }) {
  const [key, , view] = TABS.find(([k]) => k === tab) ?? TABS[0];
  return h('div', {},
    h('div', { class: 'campaign-head' },
      h('div', {}, h('h1', { title: c.request }, c.request),
        h('p', { class: 'campaign-head__meta' }, h('span', { class: `state state--${c.status}` }, STATUS[c.status] ?? c.status),
          c.company ? h('a', { href: companyHref(c.company), 'data-company': c.company }, companyName(c.company)) : null,
          h('span', { id: 'clock', class: 'muted' }, clock(c)))),
      c.kit_ready ? h('a', { class: 'btn', id: 'kit', href: kitUrl(c.id), download: '' }, 'Download kit') : null),
    h('nav', { class: 'tabs', 'aria-label': 'Campaign', 'data-scroll': 'tabs' }, TABS.map(([k, label]) => h('a', {
      id: `tab-${k}`, href: `#/c/${c.id}/${k}`, 'aria-current': k === key ? 'page' : null }, label))),
    h('div', { class: 'tab-body' }, view(c, sub)));
}

export function campaignSkeleton(text = 'Loading campaign') {
  return h('div', { 'aria-busy': 'true' }, h('p', { class: 'visually-hidden' }, text),
    h('div', { class: 'skeleton skeleton--title' }), h('div', { class: 'skeleton skeleton--tabs' }), h('div', { class: 'skeleton skeleton--body' }));
}

export const goneView = (id) => emptyState('This campaign is no longer available',
  `The API has no campaign with this id. If it was made before campaigns were saved, its files are still in the output folder whose name ends in ${id}.`,
  h('a', { class: 'btn', href: '#/' }, 'See all campaigns'));

export const problemView = (message, title = 'This campaign could not be loaded') => emptyState(title, `${message} This page keeps trying.`, null);
