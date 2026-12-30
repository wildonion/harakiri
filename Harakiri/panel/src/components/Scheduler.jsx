import React, { useState } from 'react';

// Scheduler panel: cron-like jobs that auto-start the sweep.
//  - "in N hours"   → one-shot at now + N h
//  - "at a time"    → one-shot at today/tomorrow HH:MM
//  - "every day"    → daily recurring at HH:MM
export default function Scheduler({ snap, form }) {
  const [data, setData] = useState(null);       // { schedules, serverTime }
  const [kind, setKind] = useState('once');     // once | daily
  const [inHours, setInHours] = useState('2');
  const [atTime, setAtTime] = useState('08:00');
  const [msg, setMsg] = useState('');
  const [busy, setBusy] = useState(false);

  async function load() {
    try {
      const r = await fetch('/api/schedules', { headers: { Authorization: 'Bearer ' + localStorage.getItem('hp_token') } });
      if (r.ok) setData(await r.json());
    } catch {}
  }
  React.useEffect(() => { load(); const iv = setInterval(load, 4000); return () => clearInterval(iv); }, []);

  async function post(url, body) {
    setBusy(true); setMsg('');
    try {
      const r = await fetch('/api' + url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: 'Bearer ' + localStorage.getItem('hp_token') },
        body: body ? JSON.stringify(body) : undefined,
      });
      const j = await r.json().catch(() => ({}));
      if (!r.ok) setMsg('✖ ' + (j.error || 'HTTP ' + r.status));
      else { setMsg('✓ saved'); load(); }
    } catch (e) { setMsg('✖ ' + e.message); }
    finally { setBusy(false); }
  }

  async function del(id) {
    try { await fetch('/api/schedules/' + id, { method: 'DELETE', headers: { Authorization: 'Bearer ' + localStorage.getItem('hp_token') } }); load(); } catch {}
  }

  function addJob() {
    const args = { ...form };                          // snapshot current sweep form as the job's args
    if (kind === 'once') {
      if (atTime) {
        // specific time today/tomorrow
        const [hh, mm] = atTime.split(':').map(Number);
        const d = new Date(); d.setHours(hh, mm, 0, 0);
        if (d.getTime() <= Date.now()) d.setDate(d.getDate() + 1);
        post('/schedules', { kind: 'once', atMs: d.getTime(), args });
      } else {
        const h = Number(inHours) || 2;
        post('/schedules', { kind: 'once', atMs: Date.now() + h * 3600e3, args });
      }
    } else {
      if (!/^\d{2}:\d{2}$/.test(atTime)) { setMsg('✖ time must be HH:MM'); return; }
      post('/schedules', { kind: 'daily', time: atTime, args });
    }
  }

  const fmtNext = (j) => {
    if (!j.nextAt) return j.enabled ? '—' : 'disabled';
    const d = new Date(j.nextAt);
    const diff = j.nextAt - (data?.serverTime || Date.now());
    const rel = diff < 3600e3 ? Math.round(diff / 60000) + ' min'
              : diff < 86400e3 ? (diff / 3600e3).toFixed(1) + ' h'
              : (diff / 86400e3).toFixed(1) + ' days';
    return d.toLocaleString('en-GB', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' }) + `  (${rel})`;
  };

  const jobs = data?.schedules || [];

  return (
    <div className="panel">
      <h3>Scheduler <span className="hint">{jobs.filter(j => j.enabled).length} active</span></h3>

      <div className="sched-form">
        <div className="sched-modes">
          <label className={kind === 'once' && !atTime ? 'on' : ''}>
            <input type="radio" name="smode" checked={kind === 'once' && !atTime} onChange={() => { setKind('once'); setAtTime(''); }} /> in N hours
          </label>
          <label className={kind === 'once' && !!atTime ? 'on' : ''}>
            <input type="radio" name="smode" checked={kind === 'once' && !!atTime} onChange={() => { setKind('once'); }} /> at time (once)
          </label>
          <label className={kind === 'daily' ? 'on' : ''}>
            <input type="radio" name="smode" checked={kind === 'daily'} onChange={() => setKind('daily')} /> every day at
          </label>
        </div>

        <div className="sched-inputs">
          {kind === 'once' && !atTime && (
            <>
              <input type="number" min="0.5" step="0.5" value={inHours} onChange={(e) => setInHours(e.target.value)} />
              <span className="sched-unit">hours from now</span>
            </>
          )}
          {(kind === 'daily' || (kind === 'once' && atTime)) && (
            <>
              <input type="time" value={atTime} onChange={(e) => setAtTime(e.target.value)} />
              <span className="sched-unit">{kind === 'daily' ? 'every morning' : 'next occurrence'}</span>
            </>
          )}
          {kind === 'once' && !atTime && (
            <button className="btn-timepick" onClick={() => setAtTime('08:00')}>…or pick a time</button>
          )}
        </div>

        <button className="big btn-sched" disabled={busy} onClick={addJob}>+ Schedule start</button>
      </div>
      {msg && <div className={'warnbar' + (msg.startsWith('✖') ? ' errbar' : '')} style={{ marginTop: 10 }}>{msg}</div>}

      <div className="sched-list">
        {jobs.length === 0 && <div className="sched-empty">no jobs — schedule one above</div>}
        {jobs.map((j) => (
          <div key={j.id} className={'sched-item' + (j.enabled ? '' : ' off')}>
            <div className="sched-info">
              <span className="sched-id">#{j.id}</span>
              <span className="sched-kind">{j.kind === 'daily' ? `every day @ ${j.time}` : j.atMs ? new Date(j.atMs).toLocaleString('en-GB', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' }) : '?'}</span>
              <span className="sched-next">→ {fmtNext(j)}</span>
              {j.lastResult && (
                <span className={'sched-last ' + (j.lastResult.ok ? 'ok' : 'bad')}>
                  last: {j.lastResult.ok ? 'started pid=' + j.lastResult.pid : j.lastResult.error}
                </span>
              )}
            </div>
            <div className="sched-actions">
              <button title="run now" onClick={() => post('/schedules/' + j.id + '/run')}>▶</button>
              <button title={j.enabled ? 'disable' : 'enable'} onClick={() => post('/schedules/' + j.id + '/toggle')}>{j.enabled ? '⏸' : '✓'}</button>
              <button title="delete" className="del" onClick={() => del(j.id)}>✕</button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}