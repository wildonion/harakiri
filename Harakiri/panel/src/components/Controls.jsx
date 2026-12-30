import React, { useState, useEffect } from 'react';
import { api } from '../api.js';

export const DEFAULTS = {
  target:   '1F3JRMWudBaj48EhwcHDdpeuy2jwACNxjP',
  range:    '200000000000:3fffffffffff',
  batch:    '1024',
  jobs:     '87040',
  maxbatch: '200',
  sections: '3',
  gpui:     '0,1,2',
  ckptEvery:'30',
  checkpoint: '.',
  out:      'found.txt',
  fresh:    false,
  warmup:   '',
  iters:    '',
  verbose:  false,
  powerLimit: true,
  powerGpui:  '0,1,2',
  powerWatts: '489',
};

function F({ label, k, form, set, wide, placeholder }) {
  return (
    <div className={'field' + (wide ? ' wide' : '')}>
      <label>{label}</label>
      <input value={form[k]} placeholder={placeholder}
             onChange={(e) => set({ ...form, [k]: e.target.value })} />
    </div>
  );
}

// Sweep control panel: all engine arguments + power limit + start/stop/default buttons.
export default function Controls({ form, setForm, snap, onStart, onStop, busy, err }) {
  const running = snap?.state?.status === 'running';
  const ckptFiles = snap?.ckptFiles || [];
  const lastArgs = snap?.state?.args;

  // live power-limit info from the server (current per-GPU limits + what's configured)
  const [pwr, setPwr] = useState(null);
  const [pwrMsg, setPwrMsg] = useState('');
  useEffect(() => {
    let stop = false;
    async function load() { try { const p = await api('/power'); if (!stop) setPwr(p); } catch {} }
    load();
    const iv = setInterval(load, 5000);
    return () => { stop = true; clearInterval(iv); };
  }, []);

  async function applyPowerNow() {
    setPwrMsg('');
    try {
      const r = await api('/power', { method: 'POST', body: JSON.stringify({ gpui: form.powerGpui, watts: Number(form.powerWatts) }) });
      if (r.ok) setPwrMsg(`✓ applied ${form.powerWatts} W to GPU ${form.powerGpui}`);
      else setPwrMsg('✖ ' + (r.error || 'failed'));
    } catch (e) { setPwrMsg('✖ ' + e.message); }
  }

  // ---- pack generator: fills the Range field with a puzzle-71 top-region pack ----
  const [packNum, setPackNum] = useState('1023');
  const [packStep, setPackStep] = useState('50');   // "50" → 2^50 keys (or "2^40", decimal, 0x…)
  const [packDir, setPackDir] = useState('asc');    // 'asc' = from start · 'desc' = from end
  const [packBusy, setPackBusy] = useState(false);
  const [packMsg, setPackMsg] = useState(null);     // { ok: bool, text }

  // same rules as the server: "50"/"2^50"/"2**50" → 2^N keys · large decimal / 0x hex → literal
  function parseStepBig(s) {
    const t = String(s ?? '').trim();
    if (!t) return null;
    let m;
    if ((m = t.match(/^2\s*\*{1,2}\s*(\d+)$/i))) return 2n ** BigInt(m[1]);
    if (/^0x[0-9a-f]+$/i.test(t)) { try { const v = BigInt(t); return v > 0n ? v : null; } catch { return null; } }
    if (/^\d+$/.test(t)) {
      const n = Number(t);
      if (Number.isSafeInteger(n) && n < 64) return 2n ** BigInt(n);
      try { const v = BigInt(t); return v > 0n ? v : null; } catch { return null; }
    }
    return null;
  }
  const REGION_SIZE = 2n ** 60n;
  const effStep = parseStepBig(packStep);
  const maxPack = effStep ? (REGION_SIZE + effStep - 1n) / effStep - 1n : null;   // ceil(size/step)-1

  async function generatePack() {
    if (!effStep) { setPackMsg({ ok: false, text: 'bad step — try "50" (=2^50), "2^40", or a key count' }); return; }
    const n = parseInt(packNum, 10);
    if (!Number.isInteger(n) || n < 0) { setPackMsg({ ok: false, text: 'pack must be ≥ 0' }); return; }
    setPackBusy(true);
    try {
      const r = await api(`/packs?pack=${n}&step=${encodeURIComponent(packStep)}&dir=${packDir}`);
      if (!r.packs || !r.packs.length) { setPackMsg({ ok: false, text: r.error || 'generate failed' }); return; }
      const p = r.packs[0];
      setForm({ ...form, range: p.range });   // ← updates the Range (from address) field above
      setPackMsg({ ok: true, text: `✓ pack ${p.pack}/${r.maxPack} (${packDir === 'asc' ? 'from start' : 'from end'}) → range updated` });
    } catch (e) { setPackMsg({ ok: false, text: e.message || 'generate failed' }); }
    finally { setPackBusy(false); }
  }

  // warn when checkpoints exist but current form differs from the run that made them
  let mismatchWarn = false;
  if (ckptFiles.length && lastArgs && !running) {
    const keys = ['target','range','batch','jobs','maxbatch','sections','gpui','checkpoint'];
    for (const k of keys) {
      if (String(lastArgs[k] ?? '') !== String(form[k] ?? '')) { mismatchWarn = true; break; }
    }
  }

  return (
    <div className="panel">
      <h3>Sweep Control <span className="hint">{running ? 'RUNNING' : snap?.state?.status?.toUpperCase()}</span></h3>

      <div className="form-grid">
        <F wide label="Wallet address / target" k="target" form={form} set={setForm} placeholder="1... or hex160" />
        <F wide label="Range (START:END hex, START:+COUNT)" k="range" form={form}
           set={(f) => { if (packMsg?.ok) setPackMsg(null); setForm(f); }} placeholder="200000000000:3fffffffffff" />
        <div className="field wide">
          <label>Packs — fills Range above · region [2^71−2^60, 2^71)</label>
          <div className="packrow">
            <input type="number" min="0" step="1" value={packNum} title="Pack #" aria-label="Pack number"
                   onChange={(e) => setPackNum(e.target.value)}
                   onKeyDown={(e) => { if (e.key === 'Enter') generatePack(); }} />
            <span className="pk-lab">step</span>
            <input className="pk-stepin" value={packStep} placeholder='50 = 2^50 keys' title='Keys per pack — "50", "2^40", decimal or 0x hex' aria-label="Step size"
                   onChange={(e) => setPackStep(e.target.value)}
                   onKeyDown={(e) => { if (e.key === 'Enter') generatePack(); }} />
            <div className="pk-dir">
              <button type="button" className={packDir === 'asc' ? 'on' : ''} onClick={() => setPackDir('asc')}>from start</button>
              <button type="button" className={packDir === 'desc' ? 'on' : ''} onClick={() => setPackDir('desc')}>from end</button>
            </div>
            <button className="big btn-sched" disabled={busy || packBusy} onClick={generatePack}>⚙ Generate pack</button>
            {packMsg?.ok && <span className="packmsg">{packMsg.text}</span>}
          </div>
          <div className={'pk-hint' + (effStep ? '' : ' bad')}>
            {effStep
              ? `step = ${effStep.toString()} keys · packs 0..${maxPack} (${packDir === 'asc' ? 'from start ↑' : 'from end ↓'})`
              : 'bad step — try "50" (=2^50), "2^40", or a key count'}
          </div>
        </div>
        {packMsg && !packMsg.ok && <div className="warnbar errbar">✖ {packMsg.text}</div>}
        <F label="Batch" k="batch" form={form} set={setForm} />
        <F label="Jobs (threads)" k="jobs" form={form} set={setForm} />
        <F label="Maxbatch" k="maxbatch" form={form} set={setForm} />
        <F label="Sections" k="sections" form={form} set={setForm} />
        <F label="GPUs (gpui)" k="gpui" form={form} set={setForm} placeholder="0,1,2" />
        <F label="Ckpt every (s)" k="ckptEvery" form={form} set={setForm} />
        <F label="Checkpoint dir" k="checkpoint" form={form} set={setForm} />
        <F label="Out file" k="out" form={form} set={setForm} />
        <F label="Warmup (s, opt)" k="warmup" form={form} set={setForm} placeholder="0" />
        <F label="Iters cap (opt)" k="iters" form={form} set={setForm} placeholder="0 = unlimited" />
      </div>

      {/* ---- GPU power limit ---- */}
      <div className="powerbox">
        <div className="powerhead">
          <label className="chk"><input type="checkbox" checked={!!form.powerLimit}
                onChange={(e) => setForm({ ...form, powerLimit: e.target.checked })} /> GPU power limit</label>
          {pwr?.gpus?.length > 0 && (
            <span className="powernow">now: {pwr.gpus.map(g => `GPU${g.i} ${g.limit}W`).join(' · ')}</span>
          )}
        </div>
        {form.powerLimit && (
          <div className="form-grid" style={{ marginTop: 8 }}>
            <F label="Power GPUs (-i)" k="powerGpui" form={form} set={setForm} placeholder="0,1,2" />
            <F label="Watts (-pl)" k="powerWatts" form={form} set={setForm} placeholder="489" />
            <div className="field">
              <label>&nbsp;</label>
              <button className="btn-pwr" onClick={applyPowerNow} disabled={busy}>Apply now</button>
            </div>
          </div>
        )}
        {form.powerLimit && <div className="powernote">runs <code>nvidia-smi -i {form.powerGpui || '…'} -pl {form.powerWatts || '…'}</code> on Start (and via Apply now)</div>}
        {pwrMsg && <div className={'warnbar' + (pwrMsg.startsWith('✖') ? ' errbar' : '')} style={{ marginTop: 8 }}>{pwrMsg}</div>}
      </div>

      <div className="checks">
        <label><input type="checkbox" checked={!!form.fresh} onChange={(e) => setForm({ ...form, fresh: e.target.checked })} /> --fresh (discard checkpoints)</label>
        <label><input type="checkbox" checked={!!form.verbose} onChange={(e) => setForm({ ...form, verbose: e.target.checked })} /> --verbose</label>
      </div>

      {mismatchWarn && !running && (
        <div className="warnbar">⚠ checkpoint files exist from a DIFFERENT configuration — the engine will refuse to resume. Re-run with matching args, tick <b>--fresh</b>, or use a new checkpoint dir.</div>
      )}
      {err && <div className="warnbar errbar">✖ {err}</div>}

      <div className="btnrow">
        <button className="big btn-start" disabled={running || busy} onClick={onStart}>▶ Start</button>
        <button className="big btn-stop"  disabled={!running || busy} onClick={onStop}>■ Stop</button>
        <button className="big btn-def"   disabled={busy} onClick={() => setForm({ ...DEFAULTS })}>⟲ Defaults</button>
      </div>
    </div>
  );
}
