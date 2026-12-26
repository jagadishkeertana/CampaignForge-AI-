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
const post = (payload) => ({ method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
const upload = (fields) => {          // the browser writes the multipart header itself
  const body = new FormData();
  for (const [name, value] of Object.entries(fields)) body.append(name, value);
  return { method: 'POST', body };
};

export const getHealth = () => call('/health');
export const getCampaign = (campaign) => call(`/campaigns/${id(campaign)}`);
export const createCampaign = (payload) => call('/campaigns', post(payload));
export const bannerUrl = (campaign, name) => `/campaigns/${id(campaign)}/banners/${id(name)}`;
export const kitUrl = (campaign) => `/campaigns/${id(campaign)}/kit`;

/** Newest first, of one company, or of the default documents when `company` is null. Never of both. */
export function getCampaigns(company, limit) {
  const query = new URLSearchParams({ limit, ...(company ? { company } : {}) });
  return call('/campaigns' + `?${query}`);
}

export const getCompanies = () => call('/companies');
export const createCompany = (name) => call('/companies', post({ name }));
export const getCompany = (company) => call(`/companies/${id(company)}`);
export const addDocument = (company, file, type) => call(`/companies/${id(company)}/documents`, upload({ file, type }));
export const documentUrl = (company, doc) => `/companies/${id(company)}/documents/${id(doc)}`;
export const removeDocument = (company, doc) => call(documentUrl(company, doc), { method: 'DELETE' });
export const logoUrl = (company) => `/companies/${id(company)}/logo`;
export const setLogo = (company, file) => call(logoUrl(company), upload({ file }));
export const setAllowedWords = (company, file) => call(`/companies/${id(company)}/allowed-words`, upload({ file }));
export const startIngest = (company) => call(`/companies/${id(company)}/ingest`, { method: 'POST' });
