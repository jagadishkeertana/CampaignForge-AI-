import { copyButton, h } from '../dom.js';
import { bannerUrl } from '../api.js';
import { AGENTS, count, isRunning, money, notice, scheduleSummary, shortError } from '../format.js';
import { factsUsed, verdict } from '../evidence.js';

export function overviewTab(c) {
  const running = isRunning(c);
  const made = c.platforms.length > 0;
  return [
    problems(c),
    c.notices.map((n) => h('p', { class: 'note' }, notice(n))),
    running ? progress(c) : null,
    made && !running ? figures(c) : null,
    made ? assets(c) : null,
    made ? h('div', { class: 'split' }, evidence(c), running ? null : approval(c)) : null,
    c.request.length > 90 ? h('section', { class: 'block' }, h('h2', {}, 'Full brief'), h('p', { class: 'prewrap' }, c.request)) : null,
  ];
}

/** A long provider message as one sentence, with the full text one click away. */
export function longText(text, id) {
  const short = shortError(text);
  return short === text ? h('p', {}, text)
    : [h('p', {}, short), h('details', { id }, h('summary', {}, 'Full message'), h('p', { class: 'prewrap small' }, text))];
}

function problems(c) {
  const out = [];
  const alert = (title, ...body) => out.push(h('div', { class: 'note note--error' }, h('strong', {}, title), body));
  if (c.error) alert('The run stopped.', longText(c.error, 'why-error'));
  if (c.incomplete.length) {
    alert('The kit is incomplete.', h('p', {}, `Missing: ${c.incomplete.join(', ')}.`),
      c.errors.length ? longText(c.errors.at(-1), 'why-incomplete') : null);
  }
  const unscored = c.platforms.filter((p) => p.score !== null && verdict(p).score === null).map((p) => p.name);
  if (unscored.length) {
    const why = c.warnings.find((w) => w.startsWith('critic could not score'));
    alert(`The critic could not score ${unscored.join(', ')}.`,
      h('p', {}, 'This copy has not been judged. Check it yourself before using it.'), why ? longText(why, 'why-critic') : null);
  }
  return out;
}

const stepsSeen = new Map();         // campaign id -> Map(agent -> state), so only a real change moves

function progress(c) {
  const before = stepsSeen.get(c.id);
  const now = new Map();
  stepsSeen.set(c.id, now);
  const WORD = { done: 'Done', failed: 'Failed', skipped: 'Skipped', started: 'Started' };
  // In a revision the director starts a new round: only what happened since then counts as done.
  const round = c.revision_round ? c.events.slice(c.events.findLastIndex((e) => e.agent === 'director')) : c.events;
  const last = new Map(round.map((e) => [e.agent, e]));
  const research = c.events.findLast((e) => e.agent === 'researcher');
  if (research) last.set('researcher', research);          // research runs once, before any revision
  const furthest = Math.max(-1, ...round.map((e) => AGENTS.findIndex(([k]) => k === e.agent)));
  return h('section', { class: 'block' },
    h('h2', {}, c.revision_round ? `Revision ${c.revision_round} of ${c.max_rounds}` : 'Making your campaign'),
    h('ol', { class: 'steps' }, AGENTS.map(([key, name, job], i) => {
      const event = last.get(key);
      const working = c.current_agent === key;
      let [state, word] = ['waiting', 'Waiting'];
      if (working) [state, word] = ['working', 'Working now'];
      else if (event) [state, word] = [event.status, WORD[event.status] ?? event.status];
      else if (i < furthest) [state, word] = ['skipped', 'Not used'];
      now.set(key, state);
      const moved = before && before.get(key) !== state ? ' is-changing' : '';
      return h('li', { class: `step step--${state}${moved}`, 'aria-current': working ? 'step' : null },
        h('span', { class: 'step__state' }, word), h('span', { class: 'step__name' }, name),
        h('span', { class: 'step__note' }, event && !working ? event.message : job));
    })),
    h('p', { class: 'muted small' }, 'You can leave this page. The run continues while the API is running.'));
}

function figures(c) {
  const s = scheduleSummary(c.schedule);
  const rows = [
    ['Budget', s.total ? money(s.total) : 'Not planned', 'schedule', 'Schedule'],
    ['Length', s.days.length ? count(s.days.length, 'day') : 'Not planned', 'schedule', 'Schedule'],
    ['Posts queued', String(c.queued_posts), 'schedule', 'Schedule'],
    ['Verified facts used', String(factsUsed(c.platforms).length), 'review', 'Review'],
    ['Revision rounds used', c.max_rounds === null ? String(c.revision_round) : `${c.revision_round} of ${c.max_rounds}`, 'log', 'Run log'],
  ];
  return h('dl', { class: 'figures' }, rows.map(([k, v, tab, name]) => h('div', {}, h('dt', {}, k),
    h('dd', {}, h('a', { href: `#/c/${c.id}/${tab}`, 'aria-label': `${v}, ${k}. Open ${name}` }, v)))));
}

export function verdictLine(p) {
  const v = verdict(p);
  return h('p', { class: `verdict verdict--${v.kind}` }, v.score ? h('span', {}, v.score) : null, h('span', {}, v.word));
}

function assets(c) {
  return h('section', { class: 'block' }, h('h2', {}, 'Assets'),
    h('ul', { class: 'assets' }, c.platforms.map((p) => h('li', {},
      h('a', { class: 'asset', id: `asset-${p.platform}`, href: `#/c/${c.id}/review/${p.platform}` },
        h('span', { class: 'asset__frame' }, p.banner
          ? h('img', { src: bannerUrl(c.id, p.banner), alt: '', width: 640, height: 400 })
          : h('span', { class: 'muted' }, isRunning(c) ? 'Banner not made yet' : 'No banner')),
        h('span', { class: 'asset__name' }, `Review ${p.name}`), h('span', { class: 'asset__headline' }, p.headline)),
      verdictLine(p),
      h('p', { class: 'muted' }, p.citations.length ? count(p.citations.length, 'cited line') : 'No cited lines')))));
}

function evidence(c) {
  const facts = factsUsed(c.platforms);
  const none = isRunning(c) ? 'Sources appear when the copywriter finishes.'
    : 'No verified facts were cited. Treat every product statement as unchecked.';
  return h('section', { class: 'block' }, h('h2', {}, 'What the claims rest on'), facts.length
    ? h('ul', { class: 'facts' }, facts.map((f) => h('li', {}, h('blockquote', {}, f.quote),
      h('p', { class: 'muted' }, `${f.refs.map((r) => `${r.doc}, page ${r.page}`).join('; ')}. Used in ${f.platforms.join(', ')}.`))))
    : h('p', { class: 'muted' }, none));
}

export function approval(c) {
  if (!c.queued_posts) {
    return h('section', { class: 'block' }, h('h2', {}, 'Approval'), h('p', {}, 'No posts were queued, so there is nothing to approve.'));
  }
  const command = `python -m campaignforge.review --output-dir "${c.output_dir}"`;
  const shown = h('code', { class: 'command' }, command);
  return h('section', { class: 'block' }, h('h2', {}, 'Approval'),
    h('p', {}, `${count(c.queued_posts, 'post')} ${c.queued_posts === 1 ? 'waits' : 'wait'} for approval. Nothing has been published.`),
    h('p', { class: 'muted' }, 'Approve in a terminal on the machine that runs the API:'),
    shown, copyButton('Copy command', command, { id: 'copy-command', shown }));
}
