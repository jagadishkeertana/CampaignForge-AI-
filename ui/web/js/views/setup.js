// One company's documents, index, logo and allowed words. The forms stay in place while the parts around
// them are redrawn, so a chosen file is not lost when the index makes progress.
import { announce, h, redraw } from '../dom.js';
import { addDocument, documentUrl, getCompany, logoUrl, removeDocument, setAllowedWords, setLogo, startIngest } from '../api.js';
import { checkFile } from '../checks.js';
import { DOC_TYPES, DOC_STATUS, INDEX_STATE, chunksText, companyHref, count, shortError, when } from '../format.js';

const POLL_MS = 1500;
const building = (c) => c.index.job?.status === 'running';

export function setupView(company) {
  const id = company.id;
  let now = company;
  let timer = 0;
  let asked = 0;           // an answer that arrives after a newer one was asked for is dropped
  const parts = [];
  /** A part of the page that is redrawn only when the answer it is made from changed. */
  const part = (pick, build, props = {}) => {
    const el = h('div', props);
    let shown = null;
    parts.push(() => {
      const json = JSON.stringify(pick(now));
      if (json === shown) return;
      shown = json;
      if (redraw(el, build(now))) (el.querySelector('button, a') ?? el.closest('section'))?.focus();
    });
    return el;
  };
  const lost = h('p', { class: 'note note--error', role: 'alert', hidden: true }, 'Lost contact with the API. This page keeps trying.');
  const draw = () => {
    parts.forEach((p) => p());
    clearTimeout(timer);
    if (building(now)) timer = setTimeout(refresh, POLL_MS);
  };
  async function refresh() {
    if (!page.isConnected) return;
    const mine = ++asked;
    const was = building(now);
    try {
      const data = await getCompany(id);
      if (mine !== asked) return;
      now = data;
      lost.hidden = true;
    } catch {
      if (mine !== asked) return;
      lost.hidden = false;
      clearTimeout(timer);
      timer = setTimeout(refresh, POLL_MS * 2);
      return;
    }
    draw();
    if (was && !building(now)) announce(now.index.job.status === 'done' ? 'The index is built' : 'The index was not built');
  }

  // ---------- index ----------
  const refused = h('div', { role: 'alert' });
  let starting = false;
  const build = async () => {
    if (starting || building(now)) return;
    starting = true;
    refused.replaceChildren();
    try { await startIngest(id); announce('Building the index'); } catch (error) {
      refused.replaceChildren(h('p', { class: 'note note--error' }, error.message));
    }
    starting = false;
    await refresh();
  };
  const index = part((c) => c.index, (c) => indexPart(c, build));

  // ---------- documents ----------
  const docsSaid = h('div', { role: 'status' });
  const remove = async (doc) => {
    try {
      await removeDocument(id, doc.id);
      docsSaid.replaceChildren(h('p', { class: 'note' }, `${doc.file_name} was removed. Build the index again before the next campaign.`));
    } catch (error) { docsSaid.replaceChildren(h('p', { class: 'note note--error' }, error.message)); }
    await refresh();
  };
  const documents = part((c) => c.documents, (c) => documentsPart(c, remove));
  const type = h('select', { id: 'doc-type' }, Object.entries(DOC_TYPES).map(([value, [label]]) => h('option', { value }, label)));
  const typeHelp = h('p', { class: 'help', id: 'doc-type-help' }, DOC_TYPES.facts[1]);
  type.setAttribute('aria-describedby', 'doc-type-help');
  type.addEventListener('change', () => { typeHelp.textContent = DOC_TYPES[type.value][1]; });
  const addPdf = uploadForm({ id: 'doc-file', kind: 'pdf', label: 'PDF file', accept: 'application/pdf,.pdf', button: 'Add document',
    extra: h('div', { class: 'tool' }, h('label', { for: 'doc-type' }, 'Type'), type), help: typeHelp,
    send: async (file) => {
      const { document: d, empty_pages: empty } = await addDocument(id, file, type.value);
      return [`${d.file_name} was added: ${count(d.pages, 'page')}, cited as [${d.cited_as}, Page X]. Build the index to use it.`,
        empty ? `${empty} of ${count(d.pages, 'page')} ${empty === 1 ? 'has' : 'have'} no readable text and will not be used.` : null];
    }, done: refresh });

  // ---------- logo and words ----------
  let version = Date.now();         // a new address after each upload, so the new picture is shown
  const logo = part((c) => [c.logo, version], (c) => (c.logo
    ? h('img', { class: 'logo', src: `${logoUrl(id)}?v=${version}`, alt: `Logo of ${c.name}` })
    : h('p', { class: 'muted' }, 'No logo yet. Banners are made without one.')));
  const logoForm = uploadForm({ id: 'logo-file', kind: 'logo', label: 'PNG or JPEG file', accept: 'image/png,image/jpeg', button: 'Save logo',
    send: async (file) => { await setLogo(id, file); version += 1; return ['The logo was saved. The next campaign uses it.']; }, done: refresh });
  const words = part((c) => c.allowed_words, (c) => (c.allowed_words.length
    ? h('p', { class: 'words' }, c.allowed_words.join(', ')) : h('p', { class: 'muted' }, 'No allowed words yet.')));
  const wordsForm = uploadForm({ id: 'words-file', kind: 'words', label: 'Text file', accept: 'text/plain,.txt', button: 'Save words',
    send: async (file) => {
      const { allowed_words: list, no_effect: none } = await setAllowedWords(id, file);
      return [`${count(list.length, 'allowed word')} saved. The index does not need to be built again.`,
        none.length ? `Still only allowed in a cited line: ${none.join(', ')}.` : null];
    }, done: refresh });

  const section = (title, text, ...content) => h('section', { class: 'block', tabindex: -1 }, h('h2', {}, title),
    text ? h('p', { class: 'muted small' }, text) : null, content);
  const page = h('div', { class: 'setup' },
    h('div', { class: 'page-head' }, h('h1', {}, company.name), h('div', { class: 'actions' },
      h('a', { class: 'btn btn--quiet', href: companyHref(id) }, 'Campaigns'), h('a', { class: 'btn', href: companyHref(id, 'new') }, 'New campaign'))),
    lost,
    section('Index', null, index, refused),
    section('Documents', 'Campaigns for this company use only these PDFs.', documents, docsSaid, addPdf),
    h('div', { class: 'halves' },
      section('Logo', null, logo, logoForm),
      section('Allowed words', 'Ordinary words of this field that copy may use without a citation, separated by spaces or new lines. A new file replaces the list.', words, wordsForm)));
  draw();
  return page;
}

function indexPart(c, build) {
  const { state, message, job } = c.index;
  const busy = building(c);
  const trouble = job && ['failed', 'interrupted'].includes(job.status);
  return [
    h('div', { class: 'index' },
      h('span', { class: `state state--${busy ? 'running' : state}` }, busy ? 'Building' : INDEX_STATE[state] ?? state),
      h('p', {}, busy ? (job.chunks_total ? chunksText(job) : 'Reading the documents…') : message || `The index matches the documents. Campaigns for ${c.name} can start.`),
      // While it builds the button is only marked as disabled: a disabled one would lose the keyboard focus.
      h('button', { class: `btn${state === 'ready' ? ' btn--quiet' : ''}`, type: 'button', id: 'build', disabled: state === 'no_documents',
        'aria-disabled': busy ? 'true' : null, onclick: build }, busy ? 'Building…' : state === 'ready' ? 'Build again' : 'Build the index')),
    busy ? h('progress', { class: 'progress', 'aria-label': 'Index progress', max: job.chunks_total || null, value: job.chunks_total ? job.chunks_done : null }) : null,
    trouble ? h('div', { class: `note${state === 'ready' ? '' : ' note--error'}` },
      h('strong', {}, job.status === 'failed' ? 'The last build failed.' : 'The last build was interrupted.'), h('p', {}, shortError(job.error ?? ''))) : null,
    job?.status === 'done' ? job.notes.map((n) => h('p', { class: 'note' }, n)) : null,
    h('p', { class: 'muted small' }, 'Building sends the text of the documents to the AI provider and uses its quota.'),
  ];
}

function documentsPart(c, remove) {
  if (!c.documents.length) return h('p', { class: 'muted' }, 'No documents yet. Start with a PDF of product facts: claims can only come from that type.');
  return h('div', { class: 'table-wrap', 'data-scroll': 'documents', tabindex: 0, role: 'group', 'aria-label': 'Documents' }, h('table', {},
    h('thead', {}, h('tr', {}, ['Document', 'Type', 'Pages', 'Added', 'Status'].map((t) => h('th', { scope: 'col', class: t === 'Pages' ? 'num' : null }, t)),
      h('th', { scope: 'col' }, h('span', { class: 'visually-hidden' }, 'Remove')))),
    h('tbody', {}, c.documents.map((d) => h('tr', {},
      h('th', { scope: 'row' }, h('a', { href: documentUrl(c.id, d.id), target: '_blank', rel: 'noopener' }, d.file_name)),
      h('td', {}, DOC_TYPES[d.type]?.[0] ?? d.type), h('td', { class: 'num' }, String(d.pages)), h('td', {}, when(d.uploaded_at)),
      h('td', {}, DOC_STATUS[d.status] ?? d.status), h('td', {}, removeButton(d, remove)))))));
}

/** The first click asks, the second one removes. Leaving the button takes the question back. */
function removeButton(doc, remove) {
  let asked = false;
  let sent = false;
  const button = h('button', { class: 'link', type: 'button', id: `remove-${doc.id}` });
  const set = (value) => {
    asked = value;
    button.textContent = asked ? 'Remove it?' : 'Remove';
    button.setAttribute('aria-label', asked ? `Yes, remove ${doc.file_name}` : `Remove ${doc.file_name}`);
  };
  button.addEventListener('click', () => {
    if (sent) return;
    if (asked) { sent = true; remove(doc).finally(() => { sent = false; }); return; }
    set(true);
    announce(`Press again to remove ${doc.file_name}`);
  });
  button.addEventListener('blur', () => set(false));
  set(false);
  return button;
}

/** `send(file)` uploads and returns the lines to show; `done()` runs after a successful upload. */
function uploadForm({ id, kind, label, accept, button: text, extra, help, send, done }) {
  const file = h('input', { id, type: 'file', accept });
  const button = h('button', { class: 'btn btn--quiet', type: 'submit' }, text);
  const said = h('div', { role: 'status' });
  const say = (lines, bad = false) => said.replaceChildren(...lines.filter(Boolean).map((line) => h('p', { class: `note${bad ? ' note--error' : ''}` }, line)));
  return h('form', { class: 'sheet upload', novalidate: true, 'aria-label': text, onsubmit: async (event) => {
    event.preventDefault();
    if (button.disabled) return;
    const chosen = file.files[0];
    const wrong = checkFile(chosen, kind);
    if (wrong) { say([wrong], true); file.focus(); return; }
    button.disabled = true;
    button.textContent = 'Uploading…';
    try {
      const lines = await send(chosen);
      file.value = '';
      say(lines);
      await done();
    } catch (error) { say([error.message], true); } finally {
      button.disabled = false;
      button.textContent = text;
    }
  } }, h('div', { class: 'tools' }, h('div', { class: 'tool tool--wide' }, h('label', { for: id }, label), file), extra, button), help, said);
}
