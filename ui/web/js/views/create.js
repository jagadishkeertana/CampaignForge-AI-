import { announce, h } from '../dom.js';
import { createCampaign, getHealth, recent, remember } from '../api.js';
import { fieldError } from '../format.js';

const EXAMPLE = 'Launch a 2-week lead-gen campaign for Zentrova Flow across LinkedIn, Instagram and YouTube';
const MAX_CHARS = 2000;
const PLATFORMS = [
  ['LinkedIn', 'Post and a 1200×628 banner'],
  ['Instagram', 'Carousel, caption and a 1080×1080 banner'],
  ['YouTube', '30-second script and a 1280×720 banner'],
];
const HINT = {
  request: 'Name the product, the audience and the goal.',
  budget: 'In US dollars. Leave empty to let the planner choose.',
  days: 'From 1 to 90. Leave empty to let the planner choose.',
};
// Kept while the page is open, so looking at another campaign does not lose a half-written brief.
const draft = { request: '', platforms: [], budget: '', days: '', max_rounds: '2', research: true };

export function createView() {
  const message = h('div', { role: 'alert' });
  const submit = h('button', { class: 'btn', type: 'submit', id: 'create', form: 'brief' }, 'Create campaign');
  const plan = h('dl', { class: 'plan' });
  const counter = h('span', { class: 'mono' });
  const system = h('div', { class: 'system', 'aria-live': 'polite' }, h('p', { class: 'muted' }, 'Checking the API…'));

  const fields = {
    request: h('textarea', { id: 'request', name: 'request', rows: 5, 'aria-required': 'true', autocomplete: 'off',
      'aria-describedby': 'request-help', value: draft.request }),
    budget: h('input', { id: 'budget', name: 'budget', type: 'text', inputmode: 'decimal', autocomplete: 'off',
      placeholder: '4000', 'aria-describedby': 'budget-help', value: draft.budget }),
    days: h('input', { id: 'days', name: 'days', type: 'number', min: 1, max: 90, step: 1, inputmode: 'numeric',
      autocomplete: 'off', placeholder: '14', 'aria-describedby': 'days-help', value: draft.days }),
  };
  const helps = Object.fromEntries(Object.keys(fields).map((name) => [name, h('p', { class: 'help', id: `${name}-help` })]));

  // Same limits as the API's preflight; the API still has the last word on every field.
  const checks = {
    request() {
      const text = draft.request.trim();
      if (!text) return 'Write a brief first.';
      if (text.length > MAX_CHARS) return `The brief is ${text.length} characters. Shorten it to ${MAX_CHARS}.`;
      return (text.match(/\p{L}+/gu) ?? []).length < 3 ? 'Use at least three words to describe the campaign.' : '';
    },
    budget: () => '',   // the API owns the money format ("$4,000", "1250.50")
    days() {
      if (fields.days.validity.badInput) return 'Write the number of days as digits, such as 14.';
      const n = Number(draft.days);
      return draft.days && (!Number.isInteger(n) || n < 1 || n > 90) ? 'Use a whole number from 1 to 90.' : '';
    },
  };
  function show(name, error) {
    helps[name].textContent = error || HINT[name];
    helps[name].classList.toggle('help--error', Boolean(error));
    if (error) fields[name].setAttribute('aria-invalid', 'true'); else fields[name].removeAttribute('aria-invalid');
    return !error;
  }

  function summarise() {
    const budget = draft.budget.trim();
    const open = 'From your brief, or chosen by the planner';
    counter.textContent = `${draft.request.trim().length} / ${MAX_CHARS}`;
    const rows = [
      ['Platforms', draft.platforms.length ? draft.platforms.join(', ') : 'Taken from your brief'],
      ['Budget', budget ? `${/^\d/.test(budget) ? '$' : ''}${budget}` : open],
      ['Length', draft.days ? `${draft.days} day${draft.days === '1' ? '' : 's'}` : open],
      ['Revisions', draft.max_rounds === '0' ? 'None, first draft only' : `Up to ${draft.max_rounds}`],
      ['Web research', draft.research ? 'On' : 'Off'],
    ];
    plan.replaceChildren(...rows.map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', {}, v))));
  }

  const touched = new Set();
  for (const [name, field] of Object.entries(fields)) {
    field.addEventListener('input', () => { draft[name] = field.value; if (touched.has(name)) show(name, checks[name]()); summarise(); });
    field.addEventListener('blur', () => { if (field.value || field.validity.badInput) { touched.add(name); show(name, checks[name]()); } });
    show(name, '');
  }

  const example = h('button', { class: 'link', type: 'button', onclick: () => {
    fields.request.value = EXAMPLE;
    draft.request = EXAMPLE;
    show('request', '');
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
    const bad = Object.keys(fields).filter((name) => { touched.add(name); return !show(name, checks[name]()); });
    if (bad.length) { fields[bad[0]].focus(); return; }
    const payload = { request: draft.request.trim(), max_rounds: Number(draft.max_rounds), research: draft.research };
    if (draft.budget.trim()) payload.budget = draft.budget.trim();
    if (draft.days) payload.days = Number(draft.days);
    if (draft.platforms.length) payload.platforms = draft.platforms;
    submit.disabled = true;
    submit.setAttribute('aria-busy', 'true');
    submit.textContent = 'Checking your brief…';
    try {
      const made = await createCampaign(payload);
      remember({ ...made, request: payload.request, created_at: new Date().toISOString() });
      draft.request = '';
      announce('Campaign started');
      if (form.isConnected) location.hash = `#/c/${made.id}/overview`;
    } catch (error) {
      const name = error.status === 422 ? Object.keys(fields).find((f) => new RegExp(`^(the |--)?${f}\\b`, 'i').test(error.message)) : null;
      if (name) { show(name, fieldError(error.message)); fields[name].focus(); }
      else message.replaceChildren(h('p', { class: 'note note--error' }, fieldError(error.message)));
    } finally {
      submit.disabled = false;
      submit.removeAttribute('aria-busy');
      submit.textContent = 'Create campaign';
    }
  });

  getHealth().then((s) => system.replaceChildren(...systemNotes(s)),
    (e) => system.replaceChildren(h('p', { class: 'note note--error' }, e.message)));
  summarise();

  return h('div', {},
    h('div', { class: 'page-head' }, h('h1', {}, 'New campaign')),
    h('div', { class: 'create' }, form,
      h('aside', { class: 'create__side', 'aria-label': 'Your campaign settings' }, h('h2', {}, 'Your campaign'), plan, system, message, submit)));
}

function systemNotes(s) {
  const notes = [];
  if (!s.rag_index) {
    notes.push(h('p', { class: 'note note--error' }, 'The brand document index is missing, so campaigns cannot start. Submit the form to see the command that builds it.'));
  }
  if (s.busy) {
    const last = recent()[0];
    notes.push(h('p', { class: 'note' }, 'Another campaign is running. A new one can start when it finishes. ',
      last ? h('a', { href: `#/c/${last.id}/overview` }, 'Open your latest campaign') : null));
  }
  if (!notes.length) notes.push(h('p', { class: 'muted' }, 'Ready to start. Product claims come only from your indexed brand documents.'));
  return notes;
}
