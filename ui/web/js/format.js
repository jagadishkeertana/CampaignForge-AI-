export const AGENTS = [
  ['director', 'Director', 'Plans the campaign'],
  ['copywriter', 'Copywriter', 'Writes cited copy'],
  ['researcher', 'Researcher', 'Looks at the market'],
  ['designer', 'Designer', 'Makes the banners'],
  ['strategist_qa', 'Strategist and QA', 'Sets the budget, scores the assets'],
  ['assemble', 'Assembly', 'Builds the kit'],
];
export const agentName = (key) => AGENTS.find(([k]) => k === key)?.[1] ?? key;
export const isRunning = (c) => c.status === 'queued' || c.status === 'running';
export const STATUS = { queued: 'Queued', running: 'Running', done: 'Complete', partial: 'Incomplete', failed: 'Failed' };

export const money = (n) => n.toLocaleString('en-US', { style: 'currency', currency: 'USD' });
export const count = (n, one, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
export const when = (iso) => (iso ? new Date(iso).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' }) : '');
export function duration(from, to) {
  const s = Math.max(0, Math.round((new Date(to) - new Date(from)) / 1000));
  return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, '0')}s`;
}
export const sentence = (key) => { const t = key.replaceAll('_', ' '); return t[0].toUpperCase() + t.slice(1); };

/** Backend notes mention CLI flags; on this page the same setting is a form field. */
export const notice = (text) => text.replace(/; pass --[\w/-]+(?:\/--\w+)? to set (it|them)\./, '. You can set $1 when you create a campaign.');

/** "--budget must be ..." reads as a field message: "Budget must be ...". */
export const fieldError = (text) => text.replace(/^--(\w)/, (_, c) => c.toUpperCase());

/** A long provider error as one plain sentence; the full text stays available beside it. */
export function shortError(text) {
  if (/\b429\b|quota/i.test(text)) return 'The AI provider refused the request because its quota is used up.';
  const first = text.split('\n')[0];
  return first.length > 180 ? `${first.slice(0, 177)}…` : first;
}

/** What the queue holds on a post day. Runs made before queue_status existed only say "Post". */
export const postLabel = (cell) => ({ queued: 'Queued', held: 'Held', planned: 'Planned' })[cell.queue_status] ?? 'Post';

export function scheduleSummary(rows) {
  const platforms = new Map();
  const days = new Map();
  for (const r of rows) {
    const p = platforms.get(r.platform) ?? { platform: r.platform, spend: 0, clicks: 0, leads: 0, posts: 0 };
    p.spend += r.spend_usd; p.clicks += r.est_clicks; p.leads += r.est_leads; p.posts += r.post ? 1 : 0;
    platforms.set(r.platform, p);
    const d = days.get(r.day) ?? { day: r.day, cells: {}, total: 0 };
    d.cells[r.platform] = r; d.total += r.spend_usd;
    days.set(r.day, d);
  }
  const list = [...platforms.values()];
  return { platforms: list, days: [...days.values()].sort((a, b) => a.day - b.day), total: list.reduce((t, p) => t + p.spend, 0) };
}
