// ============================================================
//  HARAKIRI PANEL — Node.js server
//  - spawns/controls harakiri_sweep.exe (start / stop; the engine's
//    --checkpoint files make restarts auto-resume)
//  - polls nvidia-smi every 2 s for per-GPU utilization/temp/power/mem
//  - parses sweep stdout ([GPU d][ckpt] status lines, resume/found/FATAL)
//  - reads gpu<N>.bin checkpoint headers for live progress between snapshots
//  - token auth (config.json: username/password), serves the React build
// ============================================================
import express from 'express';
import { spawn, execFile } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
// When the packaged Electron exe runs this file from inside app.asar, __dirname
// points into resources\app.asar — HP_PANEL/HP_PUBLIC (set by main.cjs) redirect
// data files to the exe's folder and static assets to the bundled copy.
const PANEL   = process.env.HP_PANEL || __dirname;
const PUBLIC  = process.env.HP_PUBLIC || path.join(__dirname, 'public');
const EXE     = path.join(PANEL, 'harakiri_sweep.exe');
const CFG_F   = path.join(PANEL, 'config.json');
const STATE_F = path.join(PANEL, 'state.json');

// ---------------- config / state ----------------
let cfg = { port: 8787, username: 'admin', password: 'harakiri!@#' };
try { Object.assign(cfg, JSON.parse(fs.readFileSync(CFG_F, 'utf8'))); } catch {}

const DEF_STATE = { status: 'stopped', pid: null, args: null, cmdLine: null,
                    startedAt: null, stoppedAt: null, exitCode: null,
                    stopping: false, resumeInfo: null, foundTxt: null,
                    powerLimit: null };
let state = structuredClone(DEF_STATE);
try { Object.assign(state, JSON.parse(fs.readFileSync(STATE_F, 'utf8'))); } catch {}
function saveState() { try { fs.writeFileSync(STATE_F, JSON.stringify(state, null, 2)); } catch {} }

// ---------------- auth tokens ----------------
const TOKEN_TTL = 30 * 864e5; // 30 days, sliding
const tokens = new Map();
function issueToken() { const t = crypto.randomBytes(32).toString('hex'); tokens.set(t, Date.now() + TOKEN_TTL); return t; }
function validToken(t) {
  if (!t || !tokens.has(t)) return false;
  if (tokens.get(t) < Date.now()) { tokens.delete(t); return false; }
  tokens.set(t, Date.now() + TOKEN_TTL);
  return true;
}

// ---------------- ring buffers ----------------
const GPU_MAX = 1500;              // ~50 min at 2 s
let gpuSamples = [];               // {t, gpus:[{i,name,util,temp,power,pwrLimit,memUsed,memTotal,clock,fan,pstate}]}
const CKPT_MAX = 4000;
let ckptEvents = [];               // {t, dev, rateGKs, pct, done, total, etaText}
const LOG_MAX = 5000;
let logLines = [];                 // {id, t, lvl, text}
let logSeq = 0;
function pushLog(lvl, text) {
  const e = { id: ++logSeq, t: Date.now(), lvl, text };   // stable id → React keys never shift
  logLines.push(e);
  if (logLines.length > LOG_MAX) logLines.splice(0, logLines.length - LOG_MAX);
}

// ---------------- power limit (nvidia-smi -pl) ----------------
let powerLimit = { gpui: '0,1,2', watts: null, applied: false };   // watts=null → not set

async function applyPowerLimit() {
  if (!powerLimit.gpui || !powerLimit.watts) return { ok: false, error: 'no power limit configured' };
  const args = ['-i', String(powerLimit.gpui), '-pl', String(powerLimit.watts)];
  return new Promise((resolve) => {
    execFile('nvidia-smi', args, (e, so, se) => {
      if (e) { pushLog('err', '[panel] nvidia-smi -pl failed: ' + ((se || so || e.message || '').trim())); resolve({ ok: false, error: (se || so || e.message).trim() }); }
      else   { pushLog('info', '[panel] power limit set: nvidia-smi ' + args.join(' ') + (so ? ' | ' + so.trim() : '')); resolve({ ok: true }); }
    });
  });
}

// ---------------- scheduler (cron-like sweep start) ----------------
// job = { id, kind: 'once'|'daily', atMs?, time?: 'HH:MM', args: {...}, enabled, lastRun?, lastResult? }
const SCHED_F = path.join(PANEL, 'schedules.json');
let schedules = [];
try { schedules = JSON.parse(fs.readFileSync(SCHED_F, 'utf8')); } catch {}
function saveSchedules() { try { fs.writeFileSync(SCHED_F, JSON.stringify(schedules, null, 2)); } catch {} }

let schedTimer = null;
function schedTick() {
  const now = Date.now();
  for (const job of schedules) {
    if (!job.enabled) continue;
    let fireAt = null;
    if (job.kind === 'once') {
      // fire once when now passes atMs; skip if already fired (lastRun >= atMs)
      if (job.atMs && now >= job.atMs && !(job.lastRun && job.lastRun >= job.atMs)) fireAt = job.atMs;
    } else if (job.kind === 'daily' && job.time) {
      // daily at HH:MM local — compute today's occurrence
      const [hh, mm] = job.time.split(':').map(Number);
      const d = new Date(now); d.setHours(hh, mm, 0, 0);
      let occ = d.getTime();
      if (occ <= now) occ += 864e5;                    // next occurrence is tomorrow
      // fire when we've crossed today's occurrence and haven't run it yet
      const todayOcc = occ - 864e5;
      if (now >= todayOcc && !(job.lastRun && job.lastRun >= todayOcc)) fireAt = todayOcc;
    }
    if (fireAt !== null) {
      job.lastRun = now;
      saveSchedules();
      pushLog('info', `[sched] firing job #${job.id} (${job.kind}${job.time ? ' @ ' + job.time : ''})`);
      const r = startSweep(job.args || {});
      job.lastResult = r.error ? { ok: false, error: r.error, at: now } : { ok: true, pid: r.pid, at: now };
      if (job.kind === 'once') job.enabled = false;    // one-shot disables after firing
      saveSchedules();
      pushLog(r.error ? 'err' : 'found', `[sched] job #${job.id} ${r.error ? 'failed: ' + r.error : 'started pid=' + r.pid}`);
    }
  }
}
function schedStart() { if (schedTimer) clearInterval(schedTimer); schedTimer = setInterval(schedTick, 5000); schedTick(); }

// ---------------- sweep process ----------------
let proc = null;
function sweepRunning() { return !!(proc && proc.exitCode === null && !proc.killed); }

const CKPT_RE = /^\[GPU (\d+)\]\[ckpt\] t=\s*([\d.]+) s \| *([\d.]+) GK\/s \| section\s+([\d.]+)% \(([\d.eE+-]+)\/([\d.eE+-]+) keys\) \| ETA (.*)$/;
const RESUME_RE = /^\[GPU (\d+)\] checkpoint: resuming from/;

function parseLine(line, dev0) {
  const m = CKPT_RE.exec(line);
  if (m) {
    ckptEvents.push({ t: Date.now(), dev: +m[1], rateGKs: +m[3], pct: +m[4],
                      done: parseFloat(m[5]), total: parseFloat(m[6]), etaText: m[7].trim() });
    if (ckptEvents.length > CKPT_MAX) ckptEvents.splice(0, ckptEvents.length - CKPT_MAX);
    pushLog('ckpt', line);
    return;
  }
  const r = RESUME_RE.exec(line);
  if (r) { state.resumeInfo = { dev: +r[1], at: Date.now() }; saveState(); }
  if (/FOUND/i.test(line)) pushLog('found', line);
  else if (/\[FATAL\]|error:/i.test(line)) pushLog('err', line);
  else if (/checkpoint|resuming|nothing to do|--fresh/i.test(line)) pushLog('warn', line);
  else pushLog('info', line);
}

function attachStreams(p) {
  let buf = '';
  p.stdout.setEncoding('utf8');
  p.stdout.on('data', (d) => {
    buf += d;
    let i;
    while ((i = buf.indexOf('\n')) >= 0) { parseLine(buf.slice(0, i).replace(/\r$/, '')); buf = buf.slice(i + 1); }
  });
  p.stderr.setEncoding('utf8');
  let ebuf = '';
  p.stderr.on('data', (d) => {
    ebuf += d;
    let i;
    while ((i = ebuf.indexOf('\n')) >= 0) { parseLine(ebuf.slice(0, i).replace(/\r$/, '')); ebuf = ebuf.slice(i + 1); }
  });
}

function buildArgv(b) {
  const num = (v, d) => (v === undefined || v === null || v === '' ? d : Number(v));
  const args = ['--chunks'];
  args.push('--batch', String(num(b.batch, 1024)));
  args.push('--jobs', String(num(b.jobs, 87040)));
  if (b.range) args.push('--range', String(b.range).trim());
  if (b.target) args.push('--target', String(b.target).trim());
  args.push('--maxbatch', String(num(b.maxbatch, 200)));
  args.push('--out', b.out ? String(b.out).trim() : 'found.txt');
  args.push('--sections', String(num(b.sections, 3)));
  if (b.gpui) args.push('--gpui', String(b.gpui).trim());
  const ce = num(b.ckptEvery, 0);
  if (ce > 0) args.push('--ckpt-every', String(ce));
  args.push('--checkpoint', b.checkpoint ? String(b.checkpoint).trim() : '.');
  if (b.fresh) args.push('--fresh');
  const wu = num(b.warmup, 0);
  if (wu > 0) args.push('--warmup', String(wu));
  const it = num(b.iters, 0);
  if (it > 0) args.push('--iters', String(it));
  if (b.verbose) args.push('--verbose');
  return args;
}

function startSweep(body) {
  if (sweepRunning()) return { error: 'sweep already running' };
  const argv = buildArgv(body);
  pushLog('info', '$ harakiri_sweep.exe ' + argv.join(' '));
  proc = spawn(EXE, argv, { cwd: PANEL, windowsHide: false });
  state.status = 'running';
  state.pid = proc.pid;
  state.args = body;
  state.cmdLine = '.\\harakiri_sweep.exe ' + argv.join(' ');
  state.startedAt = Date.now();
  state.stoppedAt = null;
  state.exitCode = null;
  state.stopping = false;
  state.resumeInfo = null;
  // apply power limit if configured (fire-and-forget, log result)
  if (body.powerLimit && body.powerGpui && body.powerWatts) {
    powerLimit = { gpui: String(body.powerGpui), watts: Number(body.powerWatts), applied: false };
    state.powerLimit = { ...powerLimit };
    applyPowerLimit().then(r => { powerLimit.applied = r.ok; state.powerLimit = { ...powerLimit }; saveState(); });
  }
  saveState();
  attachStreams(proc);
  proc.on('exit', (code, sig) => {
    const wasStopping = state.stopping;
    state.pid = null;
    state.exitCode = code;
    state.stoppedAt = Date.now();
    if (wasStopping)            state.status = 'stopped';
    else if (code === 0)        state.status = 'done';       // exhausted or found
    else                        state.status = 'crashed';    // resume with START
    saveState();
    pushLog(wasStopping ? 'warn' : (code === 0 ? 'found' : 'err'),
            `[panel] sweep exited: code=${code} sig=${sig} -> ${state.status}`);
    // capture found.txt content if present
    try {
      const of = path.resolve(PANEL, String(body.out || 'found.txt'));
      if (fs.existsSync(of)) state.foundTxt = fs.readFileSync(of, 'utf8').slice(0, 4096);
    } catch {}
    saveState();
    proc = null;
  });
  return { ok: true, pid: proc.pid };
}

function stopSweep() {
  if (!sweepRunning()) return { error: 'not running' };
  state.stopping = true; saveState();
  pushLog('warn', '[panel] stopping (taskkill /T /F) — resume on next start');
  execFile('taskkill', ['/pid', String(state.pid), '/T', '/F'], () => {});
  return { ok: true };
}

// ---------------- nvidia-smi poller ----------------
const SMI_Q = 'index,name,utilization.gpu,temperature.gpu,power.draw,power.limit,memory.used,memory.total,clocks.gr,fan.speed,pstate';
function pollSmi() {
  execFile('nvidia-smi', [`--query-gpu=${SMI_Q}`, '--format=csv,noheader,nounits'], (e, so) => {
    if (e || !so) return;
    const gpus = [];
    for (const row of so.trim().split('\n')) {
      const c = row.split(',').map(s => s.trim());
      if (c.length < 11) continue;
      gpus.push({ i: +c[0], name: c[1], util: +c[2], temp: +c[3], power: +c[4],
                  pwrLimit: +c[5], memUsed: +c[6], memTotal: +c[7], clock: +c[8],
                  fan: +c[9], pstate: c[10] });
    }
    if (gpus.length) {
      gpuSamples.push({ t: Date.now(), gpus });
      if (gpuSamples.length > GPU_MAX) gpuSamples.splice(0, gpuSamples.length - GPU_MAX);
    }
  });
}
setInterval(pollSmi, 2000);
pollSmi();

// ---------------- checkpoint header reader ----------------
function readCkptFiles() {
  const out = [];
  let dir = '.';
  try { dir = (state.args && state.args.checkpoint) || '.'; } catch {}
  const abs = path.resolve(PANEL, dir);
  let files = [];
  try { files = fs.readdirSync(abs).filter(f => /^gpu\d+\.bin$/.test(f)); } catch { return out; }
  for (const f of files) {
    try {
      const st = fs.statSync(path.join(abs, f));
      if (st.size < 208) continue;
      const fd = fs.openSync(path.join(abs, f), 'r');
      const hb = Buffer.alloc(208);
      fs.readSync(fd, hb, 0, 208, 0);
      fs.closeSync(fd);
      out.push({
        file: f, dev: +hb.readInt32LE(12), B: hb.readUInt32LE(16), T: Number(hb.readBigUInt64LE(20)),
        launchesDone: hb.readUInt32LE(176), complete: hb.readUInt32LE(180) === 1,
        tstamp: Number(hb.readBigUInt64LE(184)), rateMkeys: hb.readDoubleLE(192),
        keysDone: Number(hb.readBigUInt64LE(200)), sizeBytes: st.size, mtimeMs: st.mtimeMs,
      });
    } catch {}
  }
  return out;
}

// ---------------- range display helper (mirrors engine parsing) ----------------
function hexToDec(s) { try { return BigInt('0x' + s.replace(/^0[xX]/, '')); } catch { return null; } }
function rangeInfo(r) {
  if (!r || typeof r !== 'string') return null;
  const colon = r.indexOf(':');
  if (colon < 0) return null;
  const a = hexToDec(r.slice(0, colon)), bRaw = r.slice(colon + 1);
  if (a === null) return null;
  let len = null, end = null;
  if (bRaw.startsWith('+')) {
    len = hexToDec(bRaw.slice(1)) ?? (/^\d+$/.test(bRaw.slice(1)) ? BigInt(bRaw.slice(1)) : null);
    if (len !== null) end = a + len - 1n;
  } else if (/^0[xX]/.test(bRaw) || /[a-fA-F]/.test(bRaw)) {
    const e = hexToDec(bRaw);
    if (e !== null && e >= a) { end = e; len = e - a + 1n; }
  } else if (/^\d+$/.test(bRaw)) {
    len = BigInt(bRaw); end = a + len - 1n;
  }
  return len === null ? null : { start: a.toString(), end: end?.toString() ?? null, len: len.toString() };
}

// ---------------- express app ----------------
const app = express();
app.use(express.json({ limit: '256kb' }));

app.post('/api/login', (req, res) => {
  const { username, password } = req.body || {};
  if (username === cfg.username && password === cfg.password) {
    return res.json({ token: issueToken(), username });
  }
  res.status(401).json({ error: 'bad credentials' });
});

app.use('/api', (req, res, next) => {
  if (req.path === '/login') return next();
  const h = req.headers.authorization || '';
  const t = h.startsWith('Bearer ') ? h.slice(7) : req.query.token;
  if (!validToken(t)) return res.status(401).json({ error: 'unauthorized' });
  next();
});

app.get('/api/me', (_req, res) => res.json({ username: cfg.username }));

app.get('/api/snapshot', (_req, res) => {
  // liveness probe if server restarted while a sweep was running
  let liveStatus = state.status;
  if (state.status === 'running' && !sweepRunning() && state.pid) {
    try { process.kill(state.pid, 0); } catch { liveStatus = 'crashed'; }
  }
  const last = gpuSamples.length ? gpuSamples[gpuSamples.length - 1] : null;
  res.json({
    serverTime: Date.now(),
    state: { ...state, status: liveStatus },
    gpusNow: last ? last.gpus : [],
    gpuSamples: gpuSamples.slice(-700),
    ckptEvents: ckptEvents.slice(-600),
    ckptFiles: readCkptFiles(),
    rangeInfo: rangeInfo(state.args?.range),
    log: logLines.slice(-300),
  });
});

app.post('/api/sweep/start', (req, res) => {
  const r = startSweep(req.body || {});
  if (r.error) return res.status(409).json(r);
  res.json(r);
});

app.post('/api/sweep/stop', (_req, res) => {
  const r = stopSweep();
  if (r.error) return res.status(409).json(r);
  res.json(r);
});

// ---------------- power limit API ----------------
app.get('/api/power', (_req, res) => {
  // read current limits from nvidia-smi so the UI always shows reality
  execFile('nvidia-smi', ['--query-gpu=index,power.limit,power.max_limit', '--format=csv,noheader,nounits'], (e, so) => {
    const gpus = [];
    if (!e && so) {
      for (const row of so.trim().split('\n')) {
        const c = row.split(',').map(s => s.trim());
        if (c.length >= 3) gpus.push({ i: +c[0], limit: +c[1], maxLimit: +c[2] });
      }
    }
    res.json({ configured: powerLimit, gpus });
  });
});

app.post('/api/power', (req, res) => {
  const { gpui, watts } = req.body || {};
  if (!gpui || !watts) return res.status(400).json({ error: 'gpui and watts required' });
  const w = Number(watts);
  if (!Number.isFinite(w) || w < 50 || w > 1000) return res.status(400).json({ error: 'watts must be 50..1000' });
  powerLimit = { gpui: String(gpui), watts: w, applied: false };
  state.powerLimit = { ...powerLimit };
  saveState();
  applyPowerLimit().then((r) => {
    powerLimit.applied = r.ok;
    state.powerLimit = { ...powerLimit };
    saveState();
    res.json(r);
  });
});

// ---------------- scheduler API ----------------
app.get('/api/schedules', (_req, res) => {
  const now = Date.now();
  const enriched = schedules.map((j) => {
    let nextAt = null;
    if (j.enabled && j.kind === 'once' && j.atMs && !(j.lastRun && j.lastRun >= j.atMs)) nextAt = j.atMs;
    else if (j.enabled && j.kind === 'daily' && j.time) {
      const [hh, mm] = j.time.split(':').map(Number);
      const d = new Date(now); d.setHours(hh, mm, 0, 0);
      let occ = d.getTime();
      if (occ <= now) occ += 864e5;
      nextAt = occ;
    }
    return { ...j, nextAt };
  });
  res.json({ schedules: enriched, serverTime: now });
});

app.post('/api/schedules', (req, res) => {
  const b = req.body || {};
  // body: { kind: 'once'|'daily', atMs? | time?, args?: {...}, id? }
  let job;
  if (b.id !== undefined) {
    job = schedules.find(j => j.id === b.id);
    if (!job) return res.status(404).json({ error: 'no such schedule' });
    if (b.kind) job.kind = b.kind;
    if (b.atMs !== undefined) job.atMs = b.atMs;
    if (b.time !== undefined) job.time = b.time;
    if (b.args !== undefined) job.args = b.args;
    if (b.enabled !== undefined) job.enabled = !!b.enabled;
  } else {
    const id = schedules.length ? Math.max(...schedules.map(j => j.id)) + 1 : 1;
    job = { id, kind: b.kind || 'once', atMs: b.atMs ?? null, time: b.time ?? null,
            args: b.args || {}, enabled: true, lastRun: null, lastResult: null };
    // daily jobs: don't "catch up" on an occurrence that already passed today —
    // mark it as run so the first fire is the next real occurrence.
    if (job.kind === 'daily' && job.time) {
      const [hh, mm] = job.time.split(':').map(Number);
      const d = new Date(); d.setHours(hh, mm, 0, 0);
      if (d.getTime() <= Date.now()) job.lastRun = d.getTime();
    }
    schedules.push(job);
  }
  saveSchedules();
  pushLog('info', `[sched] job #${job.id} saved (${job.kind}${job.time ? ' @ ' + job.time : job.atMs ? ' @ ' + new Date(job.atMs).toLocaleString() : ''})`);
  res.json({ ok: true, job });
});

app.post('/api/schedules/:id/toggle', (req, res) => {
  const job = schedules.find(j => j.id === +req.params.id);
  if (!job) return res.status(404).json({ error: 'no such schedule' });
  job.enabled = !job.enabled;
  saveSchedules();
  pushLog('info', `[sched] job #${job.id} ${job.enabled ? 'enabled' : 'disabled'}`);
  res.json({ ok: true, job });
});

app.post('/api/schedules/:id/run', (req, res) => {
  const job = schedules.find(j => j.id === +req.params.id);
  if (!job) return res.status(404).json({ error: 'no such schedule' });
  pushLog('info', `[sched] manual run of job #${job.id}`);
  const r = startSweep(job.args || {});
  job.lastResult = r.error ? { ok: false, error: r.error, at: Date.now() } : { ok: true, pid: r.pid, at: Date.now() };
  saveSchedules();
  if (r.error) return res.status(409).json(r);
  res.json(r);
});

app.delete('/api/schedules/:id', (req, res) => {
  const idx = schedules.findIndex(j => j.id === +req.params.id);
  if (idx < 0) return res.status(404).json({ error: 'no such schedule' });
  const [job] = schedules.splice(idx, 1);
  saveSchedules();
  pushLog('info', `[sched] job #${job.id} deleted`);
  res.json({ ok: true });
});

// ---------------- pack generator (puzzle-71 top region, configurable step) ----------------
// Default mirrors pack.ps1: region [2^71 - 2^60, 2^71), step 2^50 → 1024 packs.
// dir=asc : pack 0 at the region START (bottom), counting up.
// dir=desc: pack 0 at the region END (top, closest to 2^71), counting down.
const PACK_BASE    = 2n ** 71n - 2n ** 60n;
const PACK_END     = 2n ** 71n;
const REGION_SIZE  = 2n ** 60n;
const DEFAULT_STEP = 2n ** 50n;
const PACK_TARGET  = '1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU';

// Step size, keys per pack. Accepted forms (same rules as the panel UI):
//   "50" / "2^50" / "2**50" → 2^50 keys (bare small numbers are powers of two)
//   large decimal or 0x-hex → literal key count
function parseStep(s) {
  if (typeof s !== 'string') return null;
  const t = s.trim();
  if (!t) return null;
  let m;
  if ((m = t.match(/^2\s*\*{1,2}\s*(\d+)$/i))) return 2n ** BigInt(m[1]);
  if (/^0x[0-9a-f]+$/i.test(t)) { try { const v = BigInt(t); return v > 0n ? v : null; } catch { return null; } }
  if (/^\d+$/.test(t)) {
    const n = Number(t);
    if (Number.isSafeInteger(n) && n < 64) return 2n ** BigInt(n);   // exponent of two
    try { const v = BigInt(t); return v > 0n ? v : null; } catch { return null; }
  }
  return null;
}

app.get('/api/packs', (req, res) => {
  const dir = req.query.dir === 'desc' ? 'desc' : 'asc';
  const step = parseStep(req.query.step) ?? DEFAULT_STEP;
  const maxPack = REGION_SIZE / step + (REGION_SIZE % step > 0n ? 1n : 0n) - 1n;   // ceil(size/step)-1
  const mkPack = (idx) => {
    let start, count;
    // NOTE: no Math.min/max here — this Node build throws on BigInt args.
    if (dir === 'asc') {
      start = PACK_BASE + step * BigInt(idx);
      if (start >= PACK_END) return null;
      const remaining = PACK_END - start;
      count = remaining < step ? remaining : step;   // clamp the last partial pack
    } else {
      const end = PACK_END - step * BigInt(idx);
      if (end <= PACK_BASE) return null;
      const s2 = end - step;
      start = s2 > PACK_BASE ? s2 : PACK_BASE;
      count = end - start;
    }
    const range = start.toString(16).toUpperCase() + ':+' + count.toString();
    return { order: idx, pack: idx, range,
             cmd: `.\harakiri_sweep.exe --chunks --batch 1024 --jobs 87040 --range ${range} --target ${PACK_TARGET} --maxbatch 200 --sections 3 --gpui 0,1,2` };
  };
  // ?pack=N → just that one pack (the dashboard's "which pack" box)
  if (req.query.pack !== undefined) {
    const n = parseInt(req.query.pack, 10);
    if (!Number.isInteger(n) || n < 0 || BigInt(n) > maxPack) return res.status(400).json({ error: `pack must be 0..${maxPack.toString()}` });
    return res.json({ target: PACK_TARGET, stepDec: step.toString(), dir, maxPack: maxPack.toString(), count: 1, packs: [mkPack(n)] });
  }
  const packs = [];
  for (let i = 0n; i <= maxPack; i++) { const p = mkPack(Number(i)); if (p) packs.push(p); }
  res.json({ target: PACK_TARGET, stepDec: step.toString(), dir, maxPack: maxPack.toString(), count: packs.length, packs });
});

app.use(express.static(PUBLIC, {
  setHeaders(res, filePath) {
    // HTML must never be cached (so a rebuild is picked up on refresh);
    // hashed assets can be cached forever.
    if (filePath.endsWith('.html') || !path.extname(filePath)) {
      res.setHeader('Cache-Control', 'no-cache');
    } else {
      res.setHeader('Cache-Control', 'public, max-age=31536000, immutable');
    }
  },
}));

app.listen(cfg.port, () => {
  console.log(`[harakiri-panel] listening on http://0.0.0.0:${cfg.port}  (user: ${cfg.username})`);
  console.log(`[harakiri-panel] exe: ${EXE}  exists=${fs.existsSync(EXE)}`);
  schedStart();
});

// ---------------- launcher exe helper ----------------
// When the panel is started by PanelLauncher.exe (or double-clicked), open the browser.
// The bat/exe just needs to set PANEL_OPEN=1 or pass --open; we also auto-open when
// launched from Explorer (no console redirect) as a convenience.
const OPEN_FLAG = process.env.PANEL_OPEN === '1' || process.argv.includes('--open');
if (OPEN_FLAG) {
  const url = `http://localhost:${cfg.port}`;
  setTimeout(() => { execFile('cmd.exe', ['/c', 'start', '', url], () => {}); }, 600);
}
