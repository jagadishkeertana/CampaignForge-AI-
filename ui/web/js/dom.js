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

// Replace a container's content without losing the keyboard position (polling redraws the page).
export function redraw(container, ...nodes) {
  const id = container.contains(document.activeElement) ? document.activeElement.id : '';
  const open = new Set([...container.querySelectorAll('details[open][id]')].map((d) => d.id));
  container.replaceChildren(...nodes.flat(Infinity).filter(Boolean));
  open.forEach((key) => { const d = document.getElementById(key); if (d) d.open = true; });
  if (id) document.getElementById(id)?.focus({ preventScroll: true });
}

export function copyButton(label, text) {
  const button = h('button', { class: 'btn btn--quiet', type: 'button' }, label);
  button.addEventListener('click', async () => {
    let ok = true;
    try { await navigator.clipboard.writeText(text); } catch { ok = false; }
    button.textContent = ok ? 'Copied' : 'Copy blocked by the browser';
    announce(button.textContent);
    setTimeout(() => { button.textContent = label; }, 2000);
  });
  return button;
}

export function emptyState(title, text, action) {
  return h('div', { class: 'empty' }, h('h2', {}, title), h('p', {}, text), action);
}
