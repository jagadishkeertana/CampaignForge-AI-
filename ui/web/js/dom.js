// Small DOM helpers. Text from the API is always set as text, never parsed as HTML.

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === 'class') el.className = value;
    else if (key.startsWith('on')) el.addEventListener(key.slice(2), value);
    else if (key === 'value' || key === 'checked') el[key] = value;
    else el.setAttribute(key, value === true ? '' : value);
  }
  el.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

export function announce(message) {
  document.getElementById('announcer').textContent = message;
}

export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Fade (and lift) something in once. Decoration only: without it the content is simply there. */
export function arrive(el, { ms = 120, lift = 0 } = {}) {
  if (reducedMotion()) return;
  el.animate([{ opacity: 0, transform: `translateY(${lift}px)` }, { opacity: 1, transform: 'none' }],
    { duration: ms, easing: 'cubic-bezier(0.16, 1, 0.3, 1)' });
}

const FOCUSABLE = 'a[href], button, input, select, textarea, summary, [tabindex]';
const likeness = (el) => `${el.tagName}|${el.getAttribute('href') ?? ''}|${el.getAttribute('aria-label') ?? el.textContent}`;

/** How to find the focused control again after its page was rebuilt: by id, else as the nth one like it. */
function rememberFocus(container) {
  const el = document.activeElement;
  if (!el || el === container || !container.contains(el)) return () => null;
  if (el.id) return () => document.getElementById(el.id);
  const key = likeness(el);
  const alike = () => [...container.querySelectorAll(FOCUSABLE)].filter((x) => likeness(x) === key);
  const n = alike().indexOf(el);
  return () => alike()[n] ?? null;
}

// Replace a container's content without losing the keyboard position, open details or inner scrolling
// (polling redraws the page). Returns whether focus was inside and could not be put back.
export function redraw(container, ...nodes) {
  const had = container !== document.activeElement && container.contains(document.activeElement);
  const focused = rememberFocus(container);
  const open = new Set([...container.querySelectorAll('details[open][id]')].map((d) => d.id));
  const scrolled = [...container.querySelectorAll('[data-scroll]')].map((el) => [el.dataset.scroll, el.scrollLeft, el.scrollTop]);
  container.replaceChildren(...nodes.flat(Infinity).filter(Boolean));
  open.forEach((key) => { const d = document.getElementById(key); if (d) d.open = true; });
  for (const [key, left, top] of scrolled) container.querySelector(`[data-scroll="${key}"]`)?.scrollTo({ left, top, behavior: 'instant' });
  const target = focused();
  target?.focus({ preventScroll: true });
  return had && !target;
}

/** Copies `text`. If the browser refuses, the text is selected instead so it can be copied by hand:
    in `shown` when it is already on the page, otherwise in a field that appears under the button. */
export function copyButton(label, text, { id, shown } = {}) {
  const button = h('button', { class: 'btn btn--quiet', type: 'button', id }, label);
  let timer = 0;
  let field = null;
  const say = (word, spoken = word) => {
    button.textContent = word;
    announce(spoken);
    clearTimeout(timer);
    timer = setTimeout(() => { button.textContent = label; }, 2000);
  };
  button.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      say('Copy blocked by the browser', 'Copy blocked by the browser. The text is selected, so you can copy it by hand.');
      if (shown) { getSelection().selectAllChildren(shown); return; }
      field ??= h('textarea', { class: 'copy-by-hand', readonly: true, rows: 4, 'aria-label': 'Text to copy by hand', value: text });
      button.after(field);
      field.focus();
      field.select();
      return;
    }
    field?.remove();
    say('Copied');
  });
  return button;
}

export function emptyState(title, text, action) {
  return h('div', { class: 'empty' }, h('h2', {}, title), h('p', {}, text), action);
}
