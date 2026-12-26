// Search, filter and sort for the Campaigns page, and moving through lines. No DOM, so Node can test it.
// An entry is { id, created, text, status, scoring, lowest }. `status` is null while the run is loading
// or when the API no longer has it; `lowest` is the lowest real score, or null.

export const DEFAULT_VIEW = { query: '', status: 'all', sort: 'newest' };

export const STATUS_FILTERS = [['all', 'All statuses'], ['running', 'Running'], ['done', 'Complete'],
  ['partial', 'Incomplete'], ['failed', 'Failed'], ['interrupted', 'Interrupted'], ['unscored', 'Not scored']];
export const SORTS = [['newest', 'Newest first'], ['oldest', 'Oldest first'], ['lowest', 'Lowest platform score']];

export const isFiltered = (view) => Boolean(view.query.trim()) || view.status !== 'all';

const fold = (text) => text.toLowerCase().normalize('NFKD').replace(/\p{M}/gu, '');

function hasStatus(entry, status) {
  if (status === 'all') return true;
  if (status === 'unscored') return entry.scoring === 'none' || entry.scoring === 'partly';
  if (status === 'running') return entry.status === 'running' || entry.status === 'queued';
  return entry.status === status;
}

const time = (entry) => new Date(entry.created || 0).getTime() || 0;
const newest = (a, b) => time(b) - time(a);
const ORDER = {
  newest,
  oldest: (a, b) => time(a) - time(b),
  // No real score is not a low score: those runs go last, whatever else they hold.
  lowest: (a, b) => (a.lowest === null) - (b.lowest === null) || (a.lowest ?? 0) - (b.lowest ?? 0) || newest(a, b),
};

/** The entries to show, in order. Every word of the search must appear somewhere in the entry's text. */
export function arrange(entries, view) {
  const words = fold(view.query).split(/\s+/).filter(Boolean);
  return entries.filter((e) => hasStatus(e, view.status) && words.every((w) => fold(e.text).includes(w))).sort(ORDER[view.sort]);
}

/** Which line to select: the one chosen before, if it is still shown, else the first one shown. */
export function keepSelection(visible, chosen) {
  if (!visible.length) return null;
  if (!chosen) return visible[0];
  return visible.find((l) => l.id === chosen.id && l.text === chosen.text) ?? visible.find((l) => l.text === chosen.text)
    ?? visible.find((l) => l.id === chosen.id) ?? visible[0];
}
