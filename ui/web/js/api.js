// The whole API surface the page uses. Same origin: ui/server.py serves both.

export class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

async function call(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError('The CampaignForge API is not answering. Check that the server is running.', 0);
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = typeof body?.detail === 'string' ? body.detail : `The API answered with an error (${response.status}).`;
    throw new ApiError(detail, response.status);
  }
  return body;
}

const id = encodeURIComponent;
export const getHealth = () => call('/health');
export const getCampaign = (campaign) => call(`/campaigns/${id(campaign)}`);
export const createCampaign = (payload) => call('/campaigns', {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
});
export const bannerUrl = (campaign, name) => `/campaigns/${id(campaign)}/banners/${id(name)}`;
export const kitUrl = (campaign) => `/campaigns/${id(campaign)}/kit`;

// The API has no "list campaigns" route, so this browser remembers the ones it started or opened.
const KEY = 'campaignforge.recent';
export function recent() {
  try {
    const list = JSON.parse(localStorage.getItem(KEY));
    return Array.isArray(list) ? list.filter((c) => typeof c?.id === 'string') : [];
  } catch { return []; }
}
export function remember({ id: campaign, request, output_dir, created_at }) {
  save([{ id: campaign, request, output_dir, created_at }, ...recent().filter((c) => c.id !== campaign)]
    .sort((a, b) => new Date(b.created_at || 0) - new Date(a.created_at || 0)).slice(0, 12));
}
export function forget(campaign) { save(recent().filter((c) => c.id !== campaign)); }
function save(list) { try { localStorage.setItem(KEY, JSON.stringify(list)); } catch { /* private mode: no history */ } }
