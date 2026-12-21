const TK = 'hp_token';

export const getToken  = () => localStorage.getItem(TK) || '';
export const setToken  = (t) => localStorage.setItem(TK, t);
export const clearToken = () => localStorage.removeItem(TK);

export async function api(path, opts = {}) {
  const tk = getToken();
  const r = await fetch('/api' + path, {
    ...opts,
    headers: {
      'Content-Type': 'application/json',
      ...(tk ? { Authorization: 'Bearer ' + tk } : {}),
      ...(opts.headers || {}),
    },
  });
  if (r.status === 401) { const e = new Error('unauthorized'); e.unauthorized = true; throw e; }
  const j = await r.json().catch(() => ({}));
  if (!r.ok && !j.error) throw new Error('HTTP ' + r.status);
  return j;
}

export async function login(username, password) {
  const tk = getToken();
  const r = await fetch('/api/login', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ username, password }),
  });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || 'login failed');
  const j = await r.json();
  setToken(j.token);
  return j;
}
