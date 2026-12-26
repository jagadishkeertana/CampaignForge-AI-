// Router and polling. The address holds the state: #/ , #/new , #/c/<id>/<tab>/<platform> ,
// #/companies , and for one company #/co/<company>/ , #/co/<company>/new , #/co/<company>/setup
import { announce, h, redraw } from './dom.js';
import { getCampaign, getCompany } from './api.js';
import { refreshCompanies, showCompany } from './companies.js';
import { STATUS, isRunning } from './format.js';
import { homeView } from './views/home.js';
import { createView } from './views/create.js';
import { companiesView, noCompanyView } from './views/companies.js';
import { setupView } from './views/setup.js';
import { campaignSkeleton, campaignView, goneView, problemView, refreshClock } from './views/campaign.js';

const POLL_MS = 2000;
const main = document.getElementById('main');
const PAGES = { home: ['Campaigns', homeView], new: ['New campaign', createView], setup: ['Documents', setupView] };
let visit = 0;          // a new number per navigation, so late answers for an old page are dropped
let timer = 0;
let current = null;     // { id, data, json }

function parse() {
  let parts;
  try { parts = location.hash.replace(/^#\/?/, '').split('/').map(decodeURIComponent); } catch { parts = []; }
  const [page = '', id = '', tab = 'overview', sub = ''] = parts;
  if (page === 'c' && id) return { page: 'campaign', id, tab, sub };
  if (page === 'co' && id) return { page: tab === 'new' || tab === 'setup' ? tab : 'home', company: id };
  if (page === 'companies' || page === 'co') return { page: 'companies' };
  return { page: page === 'new' ? 'new' : 'home', company: null };
}

function setTitle(text) { document.title = `${text} – CampaignForge`; }

function route() {
  const now = parse();
  if (now.page === 'campaign' && current?.id === now.id && current.data) {   // only the tab changed
    // The link that opened this tab is gone: carry on from the tab itself, not from the top of the page.
    if (redraw(main, campaignView(current.data, now))) document.querySelector('.tabs [aria-current]')?.focus();
    return;
  }
  visit += 1;
  clearTimeout(timer);
  current = null;
  scrollTo(0, 0);
  showCompany(now.company ?? null, now.page);      // a campaign names its company once it is loaded
  refreshCompanies();
  if (now.page === 'campaign') {
    current = { id: now.id, data: null, json: '' };
    setTitle('Campaign');
    redraw(main, campaignSkeleton());
    load(visit, 0);
  } else if (now.page === 'companies') {
    setTitle('Companies');
    redraw(main, companiesView());
  } else if (now.company) {
    setTitle(PAGES[now.page][0]);
    redraw(main, campaignSkeleton('Loading company'));
    openCompany(visit, now);
  } else {
    const [title, view] = PAGES[now.page];
    setTitle(title);
    redraw(main, view());
  }
  main.focus({ preventScroll: true });
}

async function openCompany(mine, { page, company }) {
  let data;
  try {
    data = await getCompany(company);
  } catch (error) {
    if (mine !== visit) return;
    redraw(main, error.status === 404 ? noCompanyView(company) : problemView(error.message, 'This company could not be loaded'));
    if (error.status !== 404) timer = setTimeout(() => openCompany(mine, { page, company }), POLL_MS * 2);
    return;
  }
  if (mine !== visit) return;
  const [title, view] = PAGES[page];
  setTitle(`${title}, ${data.name}`);
  redraw(main, view(data));
}

async function load(mine, settled) {
  const { id } = current;
  let data;
  try {
    data = await getCampaign(id);
  } catch (error) {
    if (mine !== visit) return;
    if (error.status === 404) { current.data = null; redraw(main, goneView(id)); return; }
    if (current.data) showLost(); else redraw(main, problemView(error.message));
    timer = setTimeout(() => load(mine, settled), POLL_MS * 2);
    return;
  }
  if (mine !== visit) return;
  document.getElementById('lost')?.remove();
  const json = JSON.stringify(data);
  if (json !== current.json) {          // redraw only when something changed
    const before = current.data?.status;
    if (!current.data) showCompany(data.company, 'campaign');
    current.data = data;
    current.json = json;
    setTitle(`${STATUS[data.status] ?? data.status} campaign`);
    redraw(main, campaignView(data, parse()));
    if (before && before !== data.status) announce(`Campaign ${(STATUS[data.status] ?? data.status).toLowerCase()}`);
  }
  // The API marks a run finished a moment before it records the finish time: look again, briefly.
  if (isRunning(data) || (!data.finished_at && settled < 3)) {
    timer = setTimeout(() => load(mine, isRunning(data) ? 0 : settled + 1), POLL_MS);
  }
}

function showLost() {
  if (document.getElementById('lost')) return;
  main.prepend(h('p', { id: 'lost', class: 'note note--error', role: 'alert' },
    'Lost contact with the API. This page shows the last update and keeps trying.'));
}

document.querySelector('[data-skip]').addEventListener('click', (e) => { e.preventDefault(); main.focus(); });
addEventListener('hashchange', route);
setInterval(() => { if (current?.data && isRunning(current.data)) refreshClock(current.data); }, 1000);
route();
