// Every company, and the form that adds one.
import { announce, emptyState, h } from '../dom.js';
import { createCompany, getCompanies } from '../api.js';
import { INDEX_STATE, companyHref, count } from '../format.js';

export function companiesView() {
  const list = h('div', { 'aria-busy': 'true' }, h('p', { class: 'muted' }, 'Loading…'));
  getCompanies().then(({ companies }) => list.replaceChildren(companies.length
    ? h('ul', { class: 'companies' }, companies.map(row))
    : h('p', { class: 'muted' }, 'No companies yet. Without one, campaigns use the default documents.')),
  (error) => list.replaceChildren(h('p', { class: 'note note--error', role: 'alert' }, error.message)))
    .finally(() => list.removeAttribute('aria-busy'));

  const name = h('input', { id: 'company-name', type: 'text', maxlength: 100, autocomplete: 'off', 'aria-describedby': 'company-said' });
  const said = h('p', { class: 'help', id: 'company-said', role: 'status' }, 'Its documents, logo and campaigns stay apart from every other company.');
  const button = h('button', { class: 'btn', type: 'submit' }, 'Create company');
  const form = h('form', { class: 'sheet upload', novalidate: true, 'aria-label': 'New company', onsubmit: async (event) => {
    event.preventDefault();
    if (button.disabled) return;
    const refuse = (text) => { said.textContent = text; said.classList.toggle('help--error', true); name.focus(); };
    if (!name.value.trim()) { refuse('Write the name of the company first.'); return; }
    button.disabled = true;
    try {
      const made = await createCompany(name.value.trim());
      announce(`${made.name} created`);
      if (form.isConnected) location.hash = companyHref(made.id, 'setup');
    } catch (error) { refuse(error.message); } finally { button.disabled = false; }
  } }, h('div', { class: 'tools' }, h('div', { class: 'tool tool--wide' }, h('label', { for: 'company-name' }, 'Name of the new company'), name), button), said);

  return h('div', {}, h('div', { class: 'page-head' }, h('h1', {}, 'Companies')),
    h('p', { class: 'note' }, 'This server has no login. Everyone who can open this page can see and change every company.'),
    h('section', { class: 'block' }, h('h2', {}, 'Your companies'), list),
    h('section', { class: 'block' }, h('h2', {}, 'Add a company'), form));
}

const row = (c) => h('li', { class: 'company' },
  h('div', {}, h('a', { class: 'company__name', href: companyHref(c.id) }, c.name),
    h('p', { class: 'muted small' }, `${count(c.documents, 'document')}, ${count(c.campaigns, 'campaign')}`)),
  h('span', { class: `state state--${c.index}` }, INDEX_STATE[c.index] ?? c.index),
  h('a', { class: 'btn btn--quiet', href: companyHref(c.id, 'setup'), 'aria-label': `Documents of ${c.name}` }, 'Documents'));

export const noCompanyView = (id) => emptyState('There is no such company', `The API has no company with the id "${id}".`,
  h('a', { class: 'btn', href: '#/companies' }, 'See all companies'));
