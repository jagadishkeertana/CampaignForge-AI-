// What the form can tell before it asks the API. The API has the last word, so a check here must never
// refuse something the API accepts. No DOM, so Node can test it. Each returns a message, or '' when fine.

export const MAX_CHARS = 2000;
/** Characters as the API counts them: an emoji is one, not two. */
export const lengthOf = (text) => [...text].length;

// The largest upload of each kind, in bytes. The API checks this too, but it cuts off a far larger file,
// and then the browser can only say that the connection broke.
export const MAX_FILE = { pdf: 20 * 1024 * 1024, logo: 5 * 1024 * 1024, words: 64 * 1024 };
export function checkFile(file, kind) {
  if (!file) return 'Choose a file first.';
  const limit = MAX_FILE[kind];
  const size = limit >= 1024 * 1024 ? `${limit / 1024 / 1024} MB` : `${limit / 1024} KB`;
  return file.size > limit ? `${file.name} is over the ${size} limit.` : '';
}

export function checkRequest(value) {
  const text = value.trim();
  if (!text) return 'Write a brief first.';
  const size = lengthOf(text);
  if (size > MAX_CHARS) return `The brief is ${size} characters. Shorten it to ${MAX_CHARS}.`;
  return (text.match(/\p{L}+/gu) ?? []).length < 3 ? 'Use at least three words to describe the campaign.' : '';
}

/** Only text that cannot be a number: the API owns the format ("$4,000", "1250.50", "1e3") and the limits. */
export function checkBudget(value) {
  const text = value.trim();
  if (!text) return '';
  return !/\p{Nd}/u.test(text) || /[a-df-z]/i.test(text) ? 'Write the budget as a number, such as 4000 or 1250.50.' : '';
}

export function checkDays(value, badInput = false) {
  if (badInput) return 'Write the number of days as digits, such as 14.';
  const n = Number(value);
  return value && (!Number.isInteger(n) || n < 1 || n > 90) ? 'Use a whole number from 1 to 90.' : '';
}
