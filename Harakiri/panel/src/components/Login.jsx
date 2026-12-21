import React, { useState } from 'react';
import Backdrop from './Backdrop.jsx';
import { login } from '../api.js';

export default function Login({ onOk }) {
  const [u, setU] = useState('');
  const [p, setP] = useState('');
  const [err, setErr] = useState('');
  const [busy, setBusy] = useState(false);

  async function go(e) {
    e?.preventDefault();
    setBusy(true); setErr('');
    try { await login(u.trim(), p); onOk(); }
    catch (ex) { setErr(ex.message || 'login failed'); }
    finally { setBusy(false); }
  }

  return (
    <div className="login-wrap">
      <Backdrop />
      <form className="login-card" onSubmit={go}>
        <div className="logo"><b>HARAKIRI</b> <span>// PANEL</span></div>
        <div className="sub">puzzle 71 · secp256k1 sweep control</div>
        <input autoFocus value={u} onChange={(e) => setU(e.target.value)} placeholder="username" autoComplete="username" />
        <input type="password" value={p} onChange={(e) => setP(e.target.value)} placeholder="password" autoComplete="current-password" />
        <button disabled={busy}>{busy ? '…' : 'Enter'}</button>
        <div className="login-err">{err}</div>
      </form>
    </div>
  );
}
