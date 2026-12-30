import React, { useEffect, useRef, useState } from 'react';
import { api, getToken, clearToken } from './api.js';
import Backdrop from './components/Backdrop.jsx';
import Login from './components/Login.jsx';
import LineChart from './components/LineChart.jsx';
import ProgressRing from './components/ProgressRing.jsx';
import GpuCard, { GPU_COLORS } from './components/GpuCard.jsx';
import Controls, { DEFAULTS } from './components/Controls.jsx';
import Scheduler from './components/Scheduler.jsx';
import LogConsole from './components/LogConsole.jsx';

const fmtKeys = (v) => {
  if (v >= 1e12) return (v / 1e12).toFixed(2) + 'T';
  if (v >= 1e9)  return (v / 1e9).toFixed(2) + 'G';
  if (v >= 1e6)  return (v / 1e6).toFixed(2) + 'M';
  return v.toFixed(0);
};

// ---- stable series builders (pure; called only when the snapshot object changes) ----
function buildSeries(snap) {
  const samples = snap?.gpuSamples || [];
  const ckEvents = snap?.ckptEvents || [];
  const gpusNow = snap?.gpusNow || [];
  const nGpu = Math.max(gpusNow.length, ...samples.map((s) => s.gpus.length), 0);

  const rateSeries = [];
  for (let d = 0; d < nGpu; d++) {
    rateSeries.push(ckEvents.filter((e) => e.dev === d).map((e) => [e.t, e.rateGKs]));
  }
  const byT = new Map();
  for (const e of ckEvents) {
    const key = Math.round(e.t / 2000);
    byT.set(key, (byT.get(key) || 0) + e.rateGKs);
  }
  const totalSeries = [...byT.entries()].sort((a, b) => a[0] - b[0]).map(([k, v]) => [k * 2000, v]);

  const utilSeries = [], tempSeries = [], pwrSeries = [];
  for (let d = 0; d < nGpu; d++) {
    utilSeries.push({ name: 'GPU' + d, color: GPU_COLORS[d % 3], data: samples.map((s) => [s.t, s.gpus[d]?.util ?? null]).filter((p) => p[1] !== null) });
    tempSeries.push({ name: 'GPU' + d, color: GPU_COLORS[d % 3], data: samples.map((s) => [s.t, s.gpus[d]?.temp ?? null]).filter((p) => p[1] !== null) });
    pwrSeries.push({ name: 'GPU' + d, color: GPU_COLORS[d % 3], data: samples.map((s) => [s.t, s.gpus[d]?.power ?? null]).filter((p) => p[1] !== null) });
  }

  const lastCkptPerDev = {};
  for (const e of ckEvents) lastCkptPerDev[e.dev] = e;
  const pcts = Object.values(lastCkptPerDev).map((e) => e.pct);
  const overallPct = pcts.length ? pcts.reduce((a, b) => a + b, 0) / pcts.length : 0;
  const totalRate = totalSeries.length ? totalSeries[totalSeries.length - 1][1] : 0;
  const lastDone = Object.values(lastCkptPerDev).reduce((a, e) => a + (e.done || 0), 0);
  const lastTotal = Object.values(lastCkptPerDev).reduce((a, e) => a + (e.total || 0), 0);

  return { nGpu, gpusNow, rateSeries, totalSeries, utilSeries, tempSeries, pwrSeries,
           lastCkptPerDev, overallPct, totalRate, lastDone, lastTotal };
}

export default function App() {
  const [authed, setAuthed] = useState(!!getToken());
  const [snap, setSnap] = useState(null);
  const [form, setForm] = useState({ ...DEFAULTS });
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState('');
  const formTouched = useRef(false);

  // ---- polling (1.5 s). Charts read data via refs internally → no re-mount, no blink. ----
  useEffect(() => {
    if (!authed) return;
    let stop = false;
    async function tick() {
      try {
        const s = await api('/snapshot');
        if (stop) return;
        setSnap(s);
        if (!formTouched.current && s.state?.args) {
          setForm((f) => ({ ...f, ...Object.fromEntries(
            Object.keys(DEFAULTS).filter((k) => s.state.args[k] !== undefined)
              .map((k) => [k, String(s.state.args[k])])) }));
        }
      } catch (e) {
        if (e.unauthorized) setAuthed(false);
      }
    }
    tick();
    const iv = setInterval(tick, 1500);
    return () => { stop = true; clearInterval(iv); };
  }, [authed]);

  function setFormTouched(f) { formTouched.current = true; setForm(f); }

  async function onStart() {
    setBusy(true); setErr('');
    try { await api('/sweep/start', { method: 'POST', body: JSON.stringify(form) }); }
    catch (e) { setErr(e.message || 'start failed'); }
    finally { setBusy(false); }
  }
  async function onStop() {
    setBusy(true); setErr('');
    try { await api('/sweep/stop', { method: 'POST' }); }
    catch (e) { setErr(e.message || 'stop failed'); }
    finally { setBusy(false); }
  }

  if (!authed) return <Login onOk={() => { formTouched.current = false; setAuthed(true); }} />;

  const D = buildSeries(snap);
  const st = snap?.state || {};
  const status = st.status || 'stopped';
  const uptime = st.startedAt && status === 'running' ? Date.now() - st.startedAt : null;
  const found = status === 'done' || (st.foundTxt && st.foundTxt.trim());

  return (
    <>
      <Backdrop />
      <div className="wrap">
        {/* ---------- top bar ---------- */}
        <div className="topbar">
          <div className="logo"><b>HARAKIRI</b> <span>// PANEL</span></div>
          <span className={'pill ' + (status === 'running' ? 'running' : status === 'done' || found ? 'found' : status)}>
            <span className="dot" />{status}
          </span>
          {st.resumeInfo && status === 'running' && Date.now() - st.resumeInfo.at < 120000 && (
            <span className="pill running" style={{ color: 'var(--cyan)' }}>resumed</span>
          )}
          <div className="topstats">
            <div className="topstat"><div className="v gold">{D.totalRate.toFixed(2)}</div><div className="k">GK/s total</div></div>
            <div className="topstat"><div className="v">{D.overallPct.toFixed(2)}%</div><div className="k">section done</div></div>
            <div className="topstat"><div className="v">{fmtKeys(D.lastDone)}</div><div className="k">keys done</div></div>
            {uptime !== null && (
              <div className="topstat"><div className="v">{Math.floor(uptime / 3600000)}:{String(Math.floor(uptime / 60000) % 60).padStart(2, '0')}:{String(Math.floor(uptime / 1000) % 60).padStart(2, '0')}</div><div className="k">uptime</div></div>
            )}
            <button className="userchip" onClick={() => { clearToken(); setAuthed(false); }}>admin ⏻</button>
          </div>
        </div>

        {/* ---------- found banner ---------- */}
        {found && st.foundTxt && (
          <div className="grid" style={{ marginBottom: 14 }}>
            <div className="found-banner">
              <div className="fb-t">⚔ KEY FOUND ⚔</div>
              <div className="fb-s">{st.foundTxt.trim().split('\n').slice(0, 3).join(' · ')}</div>
            </div>
          </div>
        )}

        {/* ---------- GPU cards ---------- */}
        <div className="grid gpus-row">
          {Array.from({ length: Math.max(D.nGpu, 1) }, (_, d) => (
            <GpuCard key={d} idx={d} smi={D.gpusNow[d]} rateSeries={D.rateSeries[d] || []}
                     ckptFile={(snap?.ckptFiles || []).find((f) => f.dev === d)}
                     lastCkpt={D.lastCkptPerDev[d]} />
          ))}
        </div>

        {/* ---------- main chart + progress overview ---------- */}
        <div className="grid charts-row">
          <div className="panel">
            <h3>Sweep Rate — GK/s per GPU + total <span className="hint">last 30 min</span></h3>
            <LineChart h={210} unit="" windowMs={30 * 60e3}
              series={[
                ...D.rateSeries.map((data, d) => ({ name: 'GPU' + d, color: GPU_COLORS[d % 3], data, fill: false })),
                { name: 'TOTAL', color: '#fbbf24', data: D.totalSeries, width: 2.2 },
              ]} />
          </div>
          <div className="panel">
            <h3>Section Progress</h3>
            <div className="ov-wrap">
              <ProgressRing pct={D.overallPct} size={185} sub={D.lastTotal ? fmtKeys(D.lastDone) + ' / ' + fmtKeys(D.lastTotal) : ''} />
              <div className="ov-side">
                <div className="kv"><span className="k">rate</span><span className="v">{D.totalRate.toFixed(2)} GK/s</span></div>
                <div className="kv"><span className="k">eta (engine)</span><span className="v">{Object.values(D.lastCkptPerDev)[0]?.etaText || '—'}</span></div>
                <div className="kv"><span className="k">range</span><span className="v" title={snap?.rangeInfo ? `${snap.rangeInfo.start} → ${snap.rangeInfo.end}` : ''}>{snap?.rangeInfo ? fmtKeys(Number(snap.rangeInfo.len)) + ' keys' : (st.args?.range || '—')}</span></div>
                <div className="kv"><span className="k">target</span><span className="v" title={st.args?.target}>{st.args?.target || '—'}</span></div>
                <div className="kv"><span className="k">launches (Σ)</span><span className="v">{(snap?.ckptFiles || []).reduce((a, f) => a + f.launchesDone, 0)}</span></div>
                <div className="kv"><span className="k">ckpts on disk</span><span className="v">{(snap?.ckptFiles || []).map((f) => f.file).join(', ') || '—'}</span></div>
              </div>
            </div>
          </div>
        </div>

        {/* ---------- utilization / temp / power ---------- */}
        <div className="grid charts-row2">
          <div className="panel">
            <h3>GPU Utilization %</h3>
            <LineChart h={150} unit="%" windowMs={30 * 60e3} series={D.utilSeries} />
          </div>
          <div className="panel">
            <h3>Temperature °C</h3>
            <LineChart h={150} unit="°" windowMs={30 * 60e3} series={D.tempSeries} yFmt={(v) => v.toFixed(0)} />
          </div>
          <div className="panel">
            <h3>Power Draw W</h3>
            <LineChart h={150} unit="W" windowMs={30 * 60e3} series={D.pwrSeries} yFmt={(v) => v.toFixed(0)} />
          </div>
        </div>

        {/* ---------- controls + scheduler + log ---------- */}
        <div className="grid bottom-row">
          <Controls form={form} setForm={setFormTouched} snap={snap} onStart={onStart} onStop={onStop} busy={busy} err={err} />
          <Scheduler snap={snap} form={form} />
        </div>
        <div className="grid" style={{ marginTop: 14 }}>
          <LogConsole log={snap?.log || []} />
        </div>
      </div>
    </>
  );
}