import React, { memo } from 'react';
import Gauge from './Gauge.jsx';
import Sparkline from './Sparkline.jsx';

export const GPU_COLORS = ['#22d3ee', '#a78bfa', '#4ade80'];

// One card per GPU: gauges (util/temp/power/mem), GK/s sparkline, section progress.
// Memoized with a cheap custom compare so the 1.5 s poll doesn't rebuild canvases —
// only genuinely-changed numbers flow through; Gauge/Sparkline tween internally.
function GpuCard({ idx, smi, rateSeries, ckptFile, lastCkpt }) {
  const color = GPU_COLORS[idx % 3];
  const g = smi || {};
  const memPct = g.memTotal ? (g.memUsed / g.memTotal) * 100 : 0;
  const pct = lastCkpt?.pct ?? null;
  const rate = rateSeries.length ? rateSeries[rateSeries.length - 1][1] : 0;

  return (
    <div className="panel gpu-card">
      <div className="ghead">
        <span className="gid" style={{ color, fontWeight: 700 }}>GPU {idx}</span>
        <span className="gname">{(g.name || '—').replace('NVIDIA GeForce ', '')}</span>
        <span className="grate" style={{ color }}>{rate.toFixed(2)} <small style={{ fontSize: 10, color: 'var(--dim)' }}>GK/s</small></span>
      </div>

      <div className="gauges">
        <Gauge value={g.util ?? 0} max={100} label="UTIL %" color={color} size={92} unit="" />
        <Gauge value={g.temp ?? 0} max={100} label="TEMP °C" color={(g.temp ?? 0) > 85 ? '#fb7185' : color} size={92} unit="" />
        <Gauge value={g.power ?? 0} max={g.pwrLimit || 600} label={`PWR /${g.pwrLimit || '?'}`} color="#fbbf24" size={92} unit="W" fmt={(v) => v.toFixed(0)} />
        <Gauge value={memPct} max={100} label="MEM %" color="#60a5fa" size={92} unit="" />
      </div>

      <div className="spark-row">
        <Sparkline data={rateSeries} color={color} h={44} />
      </div>

      <div className="prog-row">
        <div className="prog-label">
          <span>SECTION {pct !== null ? pct.toFixed(2) + '%' : '—'}</span>
          <span>{lastCkpt ? `ETA ${lastCkpt.etaText}` : (ckptFile ? `${ckptFile.launchesDone} launches` : 'no ckpt')}</span>
        </div>
        <div className="prog-track">
          <div className="prog-fill" style={{ width: (pct ?? 0) + '%', color, background: `linear-gradient(90deg, ${color}88, ${color})` }} />
        </div>
      </div>
    </div>
  );
}

export default memo(GpuCard, (a, b) => {
  const ra = a.rateSeries, rb = b.rateSeries;
  // sparkline only changes when a NEW point arrives (last timestamp differs)
  const sameRate = ra.length === rb.length &&
    (!ra.length || (ra[ra.length - 1][0] === rb[rb.length - 1][0] && ra[ra.length - 1][1] === rb[rb.length - 1][1]));
  const ga = a.smi || {}, gb = b.smi || {};
  const sameSmi = ga.util === gb.util && ga.temp === gb.temp && ga.power === gb.power &&
                  ga.memUsed === gb.memUsed && ga.pwrLimit === gb.pwrLimit && ga.name === gb.name;
  const la = a.lastCkpt, lb = b.lastCkpt;
  const sameCkpt = (!la && !lb) || (la && lb && la.pct === lb.pct && la.etaText === lb.etaText);
  const ca = a.ckptFile, cb = b.ckptFile;
  const sameFile = (!ca && !cb) || (ca && cb && ca.launchesDone === cb.launchesDone);
  return a.idx === b.idx && sameRate && sameSmi && sameCkpt && sameFile;
});