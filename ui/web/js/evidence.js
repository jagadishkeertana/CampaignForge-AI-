// Pure functions that tie each line of copy to its verbatim source. No DOM, so Node can test them.

const LABEL = /\s*\[([^\[\]]+), Page (\d+)\]/g;

/** "Fact. [Product Fact Sheet, Page 1]" -> { quote, refs: [{ doc, page }] } */
export function splitSource(text) {
  const refs = [...text.matchAll(LABEL)].map((m) => ({ doc: m[1], page: Number(m[2]) }));
  return { quote: text.replace(LABEL, '').trim(), refs };
}

function findCitation(text, citations) {
  const line = text.trim();
  if (!line) return null;
  return citations.find((c) => splitSource(c.text).quote === line)
    || citations.find((c) => { const q = splitSource(c.text).quote; return q && line.includes(q); }) || null;
}

/** The asset's copy as sections of lines, each with the citation it rests on (or null). */
export function copySections(platform) {
  const { citations, slides, script } = platform;
  const used = new Set();
  let n = 0;
  const line = (text, extra = {}) => {
    const citation = findCitation(text, citations);
    if (citation) used.add(citation);
    return { id: `line-${n++}`, text, citation, label: null, ...extra };
  };
  const sections = [];
  if (slides.length) {
    sections.push({ title: 'Carousel slides', lines: slides.map((s) => line(s.text, { mark: String(s.number), label: s.source })) });
  }
  if (script.length) {
    sections.push({ title: '30-second script', lines: script.map((b) => line(b.voiceover, {
      mark: `${b.start_s}–${b.end_s}s`, label: b.source,
      onScreen: b.on_screen && b.on_screen !== b.voiceover ? b.on_screen : null })) });
  }
  const title = slides.length ? 'Caption' : script.length ? 'Video description' : 'Post';
  const post = platform.post_text.split('\n').map((t) => t.trim()).filter(Boolean).map((t) => line(t));
  if (post.length) sections.push({ title, lines: post });
  const rest = citations.filter((c) => !used.has(c));   // never hide a citation that matched no line
  if (rest.length) {
    sections.push({ title: 'Other cited lines', lines: rest.map((c) => ({ id: `line-${n++}`, text: splitSource(c.text).quote, citation: c, label: null })) });
  }
  return sections;
}

const words = (text) => [...text.matchAll(/[\p{L}\p{N}]+(?:['’.-][\p{L}\p{N}]+)*/gu)]
  .map((m) => ({ key: m[0].toLowerCase(), start: m.index, end: m.index + m[0].length }));

/** Split a source quote into parts; `match` marks runs of 2+ words the line uses in the same order. */
export function markShared(quote, line) {
  const q = words(quote);
  const joined = ` ${words(line).map((w) => w.key).join(' ')} `;
  const parts = [];
  let cursor = 0;
  for (let i = 0; i < q.length;) {
    let j = i;
    while (j < q.length && joined.includes(` ${q.slice(i, j + 1).map((w) => w.key).join(' ')} `)) j += 1;
    if (j - i >= 2) {
      if (q[i].start > cursor) parts.push({ text: quote.slice(cursor, q[i].start), match: false });
      parts.push({ text: quote.slice(q[i].start, q[j - 1].end), match: true });
      cursor = q[j - 1].end;
      i = j;
    } else i += 1;
  }
  if (cursor < quote.length) parts.push({ text: quote.slice(cursor), match: false });
  return parts;
}

/** The copy line split the same way, marking the wording it shares with any of its source quotes. */
export function markLine(line, quotes) {
  const marked = new Array(line.length).fill(false);
  for (const quote of quotes) {
    let at = 0;
    for (const part of markShared(line, quote)) {
      if (part.match) marked.fill(true, at, at + part.text.length);
      at += part.text.length;
    }
  }
  const parts = [];
  for (let i = 0; i < line.length; i += 1) {
    if (parts.length && parts.at(-1).match === marked[i]) parts.at(-1).text += line[i];
    else parts.push({ text: line[i], match: marked[i] });
  }
  return parts;
}

/** Every distinct verbatim fact in the campaign, with the platforms that rest on it. */
export function factsUsed(platforms) {
  const facts = new Map();
  for (const p of platforms) for (const c of p.citations) for (const s of c.sources) {
    if (!facts.has(s)) facts.set(s, { ...splitSource(s), platforms: new Set() });
    facts.get(s).platforms.add(p.name);
  }
  return [...facts.values()].map((f) => ({ ...f, platforms: [...f.platforms] }));
}

/** The critic's result in words. A run whose critic could not answer reports 0: that is not a score. */
export function verdict(platform) {
  const unscored = platform.score === null
    || (platform.score === 0 && !Object.keys(platform.rubric).length && !platform.hard_failures.length);
  if (platform.score === null) return { word: 'Not checked yet', kind: 'wait', score: null };
  if (unscored) return { word: 'Not scored, needs review', kind: 'warn', score: null };
  const score = `${platform.score}/10`;
  if (platform.passed) return { word: 'Passed', kind: 'ok', score };
  return { word: platform.needs_review ? 'Needs review' : 'Below the pass mark', kind: 'warn', score };
}

/** A campaign's scores as one value: the lowest real score, and how much of the campaign was scored.
    'all' | 'partly' | 'none' | 'pending' (nothing to score yet). While a run is going, a platform the
    critic has not reached is pending, not "not scored". */
export function campaignScore(platforms, running = false) {
  const judged = running ? platforms.filter((p) => p.score !== null) : platforms;
  const real = judged.filter((p) => verdict(p).score !== null).map((p) => p.score);
  const lowest = real.length ? Math.min(...real) : null;
  if (!judged.length) return { lowest, scoring: 'pending' };
  if (!real.length) return { lowest, scoring: 'none' };
  return { lowest, scoring: real.length < judged.length ? 'partly' : 'all' };
}

/** Research notes ("## Heading", "- text (url)") as sections of { text, urls }. */
export function researchSections(notes) {
  const sections = [];
  for (const raw of notes.split('\n')) {
    const row = raw.trim();
    if (!row) continue;
    const heading = row.match(/^#+\s*(.+)$/);
    if (heading) { sections.push({ title: heading[1], items: [] }); continue; }
    if (!sections.length) sections.push({ title: 'Notes', items: [] });
    const urls = [...row.matchAll(/https?:\/\/[^\s()<>\]]+/g)].map((m) => m[0]);
    const text = row.replace(/^[-*]\s+/, '').replace(/\[([^\]]*)\]\(https?:[^)]*\)/g, '$1')
      .replace(/\s*\(?https?:\/\/[^\s()<>\]]+\)?/g, '').trim();
    sections.at(-1).items.push({ text, urls });
  }
  return sections;
}
