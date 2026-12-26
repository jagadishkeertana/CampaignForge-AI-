import { announce, arrive, h } from '../dom.js';
import { createCampaign, getHealth } from '../api.js';
import { indexNote } from '../companies.js';
import { MAX_CHARS, checkBudget, checkDays, checkRequest, lengthOf } from '../checks.js';
import { companyHref, fieldError } from '../format.js';

const exampleFor = (product) => `Launch a 2-week lead-gen campaign for ${product} across LinkedIn, Instagram and YouTube`;
const PAUSE_MS = 600;      // how long typing must stop before a field is checked
const PLATFORMS = [
  ['LinkedIn', 'Post and a 1200×628 banner'],
  ['Instagram', 'Carousel, caption and a 1080×1080 banner'],
  ['YouTube', '30-second script and a 1280×720 banner'],
];
const HINT = {
  request: 'Name the product, the audience and the goal.',
  budget: 'In US dollars. Blank = amount in your request, else $5,000.',
  days: 'From 1 to 90. Blank = length in your request, else 14 days.',
};
// Kept while the page is open, so looking at another campaign does not lose a half-written brief.
// One draft per company, so a brief written for one is never sent for another. '' is the default documents.
const drafts = new Map();
const draftOf = (key) => {
  if (!drafts.has(key)) drafts.set(key, { request: '', platforms: [], budget: '', days: '', max_rounds: '2', research: true });
  return drafts.get(key);
};

/** `company`: what GET /companies/<id> answers; nothing for the default documents. */
export function createView(company = null) {
  const draft = draftOf(company?.id ?? '');
  const EXAMPLE = exampleFor(company?.name ?? 'Zentrova Flow');
  const message = h('div', { role: 'alert' });
  const submit = h('button', { class: 'btn', type: 'submit', id: 'create', form: 'brief' }, 'Create campaign');
  const plan = h('dl', { class: 'plan' });
  const counter = h('span', { class: 'mono' });
  const system = h('div', { class: 'system', 'aria-live': 'polite' }, h('p', { class: 'muted' }, 'Checking the API…'));

  const fields = {
    request: h('textarea', { id: 'request', name: 'request', rows: 5, 'aria-required': 'true', autocomplete: 'off',
      'aria-describedby': 'request-help', value: draft.request }),
    budget: h('input', { id: 'budget', name: 'budget', type: 'text', inputmode: 'decimal', autocomplete: 'off',
      placeholder: 'Blank = amount in your request, else $5,000', 'aria-describedby': 'budget-help', value: draft.budget }),
    days: h('input', { id: 'days', name: 'days', type: 'number', min: 1, max: 90, step: 1, inputmode: 'numeric',
      autocomplete: 'off', placeholder: '14', 'aria-describedby': 'days-help', value: draft.days }),
  };
  const helps = Object.fromEntries(Object.keys(fields).map((name) => [name, h('p', { class: 'help', id: `${name}-help` })]));

  const apiSaid = {};      // what the API refused, kept on the field until its value changes
  const checks = {
    request: () => checkRequest(draft.request),
    budget: () => checkBudget(draft.budget),
    days: () => checkDays(draft.days, fields.days.validity.badInput),
  };
  const errorIn = (name) => (apiSaid[name]?.value === fields[name].value ? apiSaid[name].message : checks[name]());
  function show(name, error) {
    helps[name].textContent = error || HINT[name];
    helps[name].classList.toggle('help--error', Boolean(error));
    if (error) fields[name].setAttribute('aria-invalid', 'true'); else fields[name].removeAttribute('aria-invalid');
    return !error;
  }

  const shown = new Map();
  let health = null;       // the API's answer, once it has come
  let noted = null;        // whether the notes on the page were written for a form with a brief
  function note() {        // redrawn only when that changes: screen readers read this area out
    const briefed = Boolean(draft.request.trim());
    if (!health || noted === briefed) return;
    noted = briefed;
    system.replaceChildren(...systemNotes(health, briefed, company));
  }
  function summarise() {
    const budget = draft.budget.trim();
    // The brief is read by the API, not here: say where a value will come from, once there is a brief.
    const from = (text) => (draft.request.trim() ? text : 'Waiting for your brief');
    note();
    counter.textContent = `${lengthOf(draft.request.trim())} / ${MAX_CHARS}`;
    const rows = [
      ['Platforms', draft.platforms.length ? draft.platforms.join(', ') : from('Taken from your brief')],
      ['Budget', budget ? `${/^\d/.test(budget) ? '$' : ''}${budget}` : from('From your brief, else $5,000')],
      ['Length', draft.days ? `${draft.days} day${draft.days === '1' ? '' : 's'}` : from('From your brief, else 14 days')],
      ['Revisions', draft.max_rounds === '0' ? 'None, first draft only' : `Up to ${draft.max_rounds}`],
      ['Web research', draft.research ? 'On' : 'Off'],
    ];
    for (const [name, value] of rows) {
      if (!shown.has(name)) {
        shown.set(name, h('dd', {}, value));
        plan.append(h('div', {}, h('dt', {}, name), shown.get(name)));
      } else if (shown.get(name).textContent !== value) {      // only the value that changed moves
        shown.get(name).textContent = value;
        arrive(shown.get(name), { lift: 4 });
      }
    }
  }

  const touched = new Set();
  const waiting = {};
  const check = (name) => { clearTimeout(waiting[name]); touched.add(name); return show(name, errorIn(name)); };
  for (const [name, field] of Object.entries(fields)) {
    const filled = () => Boolean(field.value) || field.validity.badInput;
    field.addEventListener('input', () => {
      draft[name] = field.value;
      clearTimeout(waiting[name]);
      if (touched.has(name)) show(name, errorIn(name));
      else if (filled()) waiting[name] = setTimeout(() => { if (!check(name)) announce(helps[name].textContent); }, PAUSE_MS);
      summarise();
    });
    field.addEventListener('blur', () => { if (filled()) check(name); });
    show(name, '');
  }

  const example = h('button', { class: 'link', type: 'button', onclick: () => {
    fields.request.value = EXAMPLE;
    draft.request = EXAMPLE;
    check('request');
    summarise();
    fields.request.focus();
  } }, 'Use an example brief');

  const platforms = h('fieldset', { class: 'field' }, h('legend', {}, 'Platforms'),
    h('div', { class: 'choices' }, PLATFORMS.map(([name, makes]) => h('label', { class: 'choice' },
      h('input', { type: 'checkbox', name: 'platforms', value: name, checked: draft.platforms.includes(name), onchange: (e) => {
        draft.platforms = PLATFORMS.map(([p]) => p).filter((p) => (p === name ? e.target.checked : draft.platforms.includes(p)));
        summarise();
      } }),
      h('span', {}, h('span', { class: 'choice__name' }, name), h('span', { class: 'choice__note' }, makes))))),
    h('p', { class: 'help' }, 'Leave all empty to use the platforms named in your brief.'));

  const rounds = h('fieldset', { class: 'field' }, h('legend', {}, 'Revision rounds'),
    h('div', { class: 'seg' }, ['0', '1', '2', '3'].map((n) => h('label', {},
      h('input', { type: 'radio', name: 'max_rounds', value: n, checked: draft.max_rounds === n, onchange: () => { draft.max_rounds = n; summarise(); } }),
      h('span', {}, n)))),
    h('p', { class: 'help' }, 'How often the critic may send weak assets back.'));

  const research = h('label', { class: 'choice' },
    h('input', { type: 'checkbox', name: 'research', checked: draft.research, onchange: (e) => { draft.research = e.target.checked; summarise(); } }),
    h('span', {}, h('span', { class: 'choice__name' }, 'Web research'),
      h('span', { class: 'choice__note' }, 'Competitors, pain points and trends. Takes longer, and is never used as a product claim.')));

  const form = h('form', { class: 'sheet brief', id: 'brief', novalidate: true, 'aria-label': 'New campaign' },
    h('div', { class: 'field' },
      h('div', { class: 'field__top' }, h('label', { for: 'request' }, 'Campaign brief'), example),
      fields.request,
      h('div', { class: 'field__top' }, helps.request, counter)),
    platforms,
    h('div', { class: 'pair' },
      h('div', { class: 'field' }, h('label', { for: 'budget' }, 'Budget (optional)'), fields.budget, helps.budget),
      h('div', { class: 'field' }, h('label', { for: 'days' }, 'Days (optional)'), fields.days, helps.days)),
    rounds, research);

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (submit.disabled) return;
    message.replaceChildren();
    const bad = Object.keys(fields).filter((name) => !check(name));
    if (bad.length) { fields[bad[0]].focus(); return; }
    const payload = { request: draft.request.trim(), max_rounds: Number(draft.max_rounds), research: draft.research };
    if (company) payload.company = company.id;
    if (draft.budget.trim()) payload.budget = draft.budget.trim();
    if (draft.days) payload.days = Number(draft.days);
    if (draft.platforms.length) payload.platforms = draft.platforms;
    submit.disabled = true;
    submit.setAttribute('aria-busy', 'true');
    submit.textContent = 'Checking your brief…';
    try {
      const made = await createCampaign(payload);
      draft.request = '';
      announce('Campaign started');
      if (form.isConnected) location.hash = `#/c/${made.id}/overview`;
    } catch (error) {
      const name = error.status === 422 ? Object.keys(fields).find((f) => new RegExp(`^(the |--)?${f}\\b`, 'i').test(error.message)) : null;
      if (name) { apiSaid[name] = { value: fields[name].value, message: fieldError(error.message) }; check(name); fields[name].focus(); }
      else message.replaceChildren(h('p', { class: 'note note--error' }, fieldError(error.message)));
    } finally {
      submit.disabled = false;
      submit.removeAttribute('aria-busy');
      submit.textContent = 'Create campaign';
    }
  });

  getHealth().then((s) => { health = s; note(); },
    (e) => system.replaceChildren(h('p', { class: 'note note--error' }, e.message)));
  summarise();

  return h('div', {},
    h('div', { class: 'page-head' }, h('div', {}, h('h1', {}, 'New campaign'),
      company ? h('p', { class: 'muted' }, `For ${company.name}`) : null)),
    h('div', { class: 'create' }, form,
      h('aside', { class: 'create__side', 'aria-label': 'Your campaign settings' }, h('h2', {}, 'Your campaign'), plan, system, message, submit)));
}

function systemNotes(s, briefed, company) {
  const notes = [];
  if (company) {
    const note = indexNote(company);
    if (note) notes.push(note);
  } else if (!s.rag_index) {
    notes.push(h('p', { class: 'note note--error' }, 'The brand document index is missing, so campaigns cannot start. Submit the form to see the command that builds it.'));
  }
  if (s.busy) {
    notes.push(h('p', { class: 'note' }, 'Another campaign is running, or an index is being built. A new campaign can start when that finishes. ',
      h('a', { href: companyHref(company?.id) }, company ? `See the campaigns of ${company.name}` : 'See your campaigns')));
  }
  if (!notes.length) notes.push(h('p', { class: 'muted' },
    `${briefed ? 'Ready to start.' : 'Write a brief to start.'} Product claims come only from ${company ? `the indexed documents of ${company.name}` : 'your indexed brand documents'}.`));
  return notes;
}
