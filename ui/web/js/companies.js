// The company in use. It lives in the address (#/co/<id>/...), never in storage, so two tabs with two
// companies cannot mix. This file draws the picker and the links in the top bar.
import { h } from './dom.js';
import { getCompanies } from './api.js';
import { chunksText, companyHref } from './format.js';

let list = [];
let now = { company: null, page: 'home' };
const picker = document.getElementById('company');

export const companyName = (id) => list.find((c) => c.id === id)?.name ?? id;

/** Point the top bar at a company (null: the default documents) and mark the page that is open. */
export function showCompany(company, page) {
  now = { company, page };
  document.querySelectorAll('[data-nav]').forEach((a) => {
    const to = a.dataset.nav;
    if (to !== 'companies') a.setAttribute('href', companyHref(company, to === 'new' ? 'new' : ''));
    if (to === page) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  draw();
}

function draw() {
  // Until the first company exists there is nothing to pick, and the bar looks as it always did.
  picker.parentElement.hidden = !list.length && !now.company;
  const known = !now.company || list.some((c) => c.id === now.company);
  const options = [{ id: '', name: 'Default documents' }, ...list, ...(known ? [] : [{ id: now.company, name: now.company }])];
  picker.replaceChildren(...options.map((c) => h('option', { value: c.id }, c.name)));
  picker.value = now.company ?? '';
  document.querySelectorAll('[data-company]').forEach((el) => { el.textContent = companyName(el.dataset.company); });
}

export async function refreshCompanies() {
  try { list = (await getCompanies()).companies; } catch { return; }     // the page itself reports a silent API
  draw();
}

picker.addEventListener('change', () => {
  const id = picker.value || null;
  const page = now.page === 'new' || (now.page === 'setup' && id) ? now.page : '';
  location.hash = companyHref(id, page);
});

/** Why this company cannot start a campaign yet, with the way to fix it; null when it can. */
export function indexNote(company) {
  if (!company || company.index.state === 'ready') return null;
  const { job, message } = company.index;
  const building = job?.status === 'running';
  return h('p', { class: `note${building ? '' : ' note--error'}` },
    building ? `The index of ${company.name} is being built: ${chunksText(job)}. ` : `${message} `,
    h('a', { href: companyHref(company.id, 'setup') }, building ? 'See its progress' : 'Open its documents and index'));
}
