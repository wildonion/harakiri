// ============================================================
//  HARAKIRI PANEL — Electron desktop app
//  On launch: ask for the port → ensure a firewall rule exists
//  for it (UAC only when needed) → start node server.js if not
//  already running → open the panel in a native window.
// ============================================================
const { app, BrowserWindow, Menu, dialog, ipcMain, shell } = require('electron');
const path = require('path');
const fs = require('fs');
const os = require('os');
const net = require('net');
const { spawn, execSync } = require('child_process');

// When unpackaged (npx electron .) the sources live in <panel>\electron\;
// when packaged the exe sits directly in <panel>\ next to server.js/config.json.
// Portable builds extract resources to a temp dir at runtime, so process.execPath
// points there — PORTABLE_EXECUTABLE_DIR (set by the NSIS stub) is the real folder.
const PANEL = app.isPackaged
  ? (process.env.PORTABLE_EXECUTABLE_DIR || path.dirname(process.execPath))
  : path.join(__dirname, '..');

// Packaged builds have no console — tee log lines to %TEMP%\harakiri_main.log
if (app.isPackaged) {
  const LOGF = path.join(os.tmpdir(), 'harakiri_main.log');
  for (const k of ['log', 'error', 'warn']) {
    const orig = console[k].bind(console);
    console[k] = (...a) => { try { fs.appendFileSync(LOGF, a.map(String).join(' ') + '\n'); } catch {} orig(...a); };
  }
}
const CFG_F = path.join(PANEL, 'config.json');
let cfg = { port: 8787 };
try { Object.assign(cfg, JSON.parse(fs.readFileSync(CFG_F, 'utf8'))); } catch {}

// CLI overrides (testing / power users):  electron . --port 9000 [--test]
function argVal(name) { const i = process.argv.indexOf(name); return i >= 0 ? process.argv[i + 1] : null; }
const CLI_PORT  = parseInt(argVal('--port'), 10) || null;
const TEST_MODE = process.argv.includes('--test');

let portWin = null, mainWin = null, srvChild = null, currentPort = cfg.port;

// ---------------- helpers ----------------
function portOpen(p) {
  return new Promise((res) => {
    const s = net.connect({ host: '127.0.0.1', port: p }, () => { s.destroy(); res(true); });
    s.on('error', () => res(false));
    s.setTimeout(1500, () => { s.destroy(); res(false); });
  });
}

function ruleExists(port) {
  try {
    const out = execSync('netsh advfirewall firewall show rule name="Harakiri Panel"',
                         { encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'] });
    return /Rule Name/i.test(out) && new RegExp('LocalPort\\s*:\\s*' + port).test(out);
  } catch { return false; }
}

// Add/replace the inbound firewall rule. UAC prompt only when a change is needed.
function ensureFirewall(port) {
  if (ruleExists(port)) return { ok: true, changed: false };
  const ps = path.join(os.tmpdir(), 'harakiri_fw_' + port + '.ps1');
  fs.writeFileSync(ps,
    `netsh advfirewall firewall delete rule name="Harakiri Panel" > $null 2>&1\n` +
    `netsh advfirewall firewall add rule name="Harakiri Panel" dir=in action=allow protocol=tcp localport=${port} profile=any\n`);
  try {
    execSync(`powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath 'powershell' ` +
             `-ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','${ps}' -Verb RunAs -Wait"`,
             { timeout: 180000 });
  } catch (e) {
    return { ok: false, error: 'UAC cancelled — panel still works on LAN/browser' };
  } finally { try { fs.unlinkSync(ps); } catch {} }
  return ruleExists(port) ? { ok: true, changed: true } : { ok: false, error: 'rule missing after UAC' };
}

function listenerPids(port) {
  const pids = new Set();
  try {
    const out = execSync('netstat -ano', { encoding: 'utf8' });
    for (const line of out.split('\n')) {
      if (!/LISTENING/i.test(line)) continue;
      const m = line.trim().split(/\s+/);
      const addr = m[1] || '';
      if (addr.endsWith(':' + port) && m.length >= 5) pids.add(m[4]);
    }
  } catch {}
  return [...pids];
}

// Portable builds delete their temp extraction dir when the app exits — a server
// left running ("keep server") would lose its app.asar. So copy it once next to
// the original exe (PANEL) and run the bundled server from that stable location.
// Note: Electron's asar-patched fs treats any path ending in ".asar" as an archive,
// so raw file ops on it fail (EISDIR/ENOENT). Get sizes via powershell (a separate
// process without the patch) and copy the bytes with cmd /c copy.
// (cmd `for %I ... do @echo %~zI` looks tempting but its quote-stripping mangles the
// loop — it prints "ECHO is on." for BOTH existing and missing files, which made the
// size check always compare -1 === -1 and silently skip the copy.)
function asarRawSize(p) {
  try {
    const q = p.replace(/'/g, "''");
    const out = execSync(
      `powershell -NoProfile -Command "if (Test-Path -LiteralPath '${q}') { (Get-Item -LiteralPath '${q}').Length } else { '-1' }"`,
      { encoding: 'utf8', stdio: ['pipe', 'pipe', 'ignore'] }).trim();
    return parseInt(out, 10);
  } catch { return NaN; }
}

function asarRoot() {
  const srcDir = path.join(path.dirname(process.execPath), 'resources');
  const src = path.join(srcDir, 'app.asar');
  const dstDir = path.join(PANEL, 'resources');
  const dst = path.join(dstDir, 'app.asar');
  try {
    const srcSize = asarRawSize(src);
    if (!Number.isFinite(srcSize) || srcSize <= 0) {
      console.log('[main] source app.asar missing/unreadable at ' + src + ' — using extraction dir (server may fail to start)');
      return srcDir;
    }
    const dstSize = asarRawSize(dst);
    if (dstSize !== srcSize) {
      fs.mkdirSync(dstDir, { recursive: true });
      execSync(`cmd /c copy /Y "${src}" "${dst}"`, { stdio: 'ignore' });
      const verify = asarRawSize(dst);
      console.log('[main] app.asar copied to stable location (' + srcSize + ' bytes) verify=' + verify);
      if (verify !== srcSize) throw new Error('size mismatch after copy');
    } else {
      console.log('[main] app.asar up-to-date at ' + dstDir + ' (' + srcSize + ' bytes)');
    }
    return dstDir;
  } catch (e) {
    console.log('[main] asar copy failed (' + String(e.message).split('\n')[0] + ') — using extraction dir');
    return srcDir;
  }
}

async function startServer(port) {
  if (await portOpen(port)) return 'already-running';
  // persist the chosen port so plain `node server.js` / start_panel.bat match too
  try {
    const c = JSON.parse(fs.readFileSync(CFG_F, 'utf8'));
    c.port = port;
    fs.writeFileSync(CFG_F, JSON.stringify(c, null, 2));
  } catch {}
  // Packaged: server.js + express are bundled inside app.asar (stable copy next
  // to the exe — see asarRoot()); unpackaged (npx electron .): <panel>\server.js.
  const srvScript = app.isPackaged ? path.join(asarRoot(), 'app.asar', 'server.js') : path.join(PANEL, 'server.js');
  // packaged: capture the server's stdout/stderr for diagnostics
  const srvStdio = app.isPackaged
    ? ['ignore', fs.openSync(path.join(os.tmpdir(), 'harakiri_server.log'), 'a'),
                fs.openSync(path.join(os.tmpdir(), 'harakiri_server.log'), 'a')]
    : 'ignore';
  srvChild = spawn(process.execPath, [srvScript], {
    cwd: PANEL,
    env: { ...process.env, ELECTRON_RUN_AS_NODE: '1',   // electron binary as plain node
           HP_PANEL: PANEL,                              // data files next to the exe
           ...(app.isPackaged ? { HP_PUBLIC: path.join(asarRoot(), 'app.asar', 'public') } : {}) },
    detached: true, stdio: srvStdio,
  });
  srvChild.unref();
  for (let i = 0; i < 60; i++) {
    await new Promise((r) => setTimeout(r, 500));
    if (await portOpen(port)) return 'started';
  }
  throw new Error('server did not open :' + port + ' within 30 s');
}

function stopServer() {
  const pids = srvChild && !srvChild.killed ? [String(srvChild.pid)] : listenerPids(currentPort);
  for (const pid of pids) { try { execSync(`taskkill /pid ${pid} /T /F`, { stdio: 'ignore' }); } catch {} }
}

// ---------------- port prompt window ----------------
function setStatus(text) { if (portWin && !portWin.isDestroyed()) portWin.webContents.send('status', text); }

function askPort(def) {
  console.log('[main] askPort def=' + def);
  return new Promise((resolve) => {
    portWin = new BrowserWindow({
      width: 480, height: 360, resizable: false, minimizable: false, maximizable: false,
      webPreferences: { preload: path.join(__dirname, 'preload.cjs'), contextIsolation: true },
    });
    portWin.setMenuBarVisibility(false);
    portWin.loadFile(path.join(__dirname, 'port.html'));
    portWin.webContents.once('did-finish-load', () => {
      console.log('[main] port window loaded');
      portWin.webContents.executeJavaScript(`window.__setPort(${def})`).catch(() => {});
      if (TEST_MODE) {
        setTimeout(async () => {
          try {   // capture the prompt window for verification, then auto-pick
            const img = await portWin.webContents.capturePage();
            fs.writeFileSync(path.join(os.tmpdir(), 'harakiri_portwin_test.png'), img.toPNG());
          } catch {}
          setTimeout(() => { try { portWin.webContents.executeJavaScript('window.__pick()'); } catch {} }, 300);
        }, 800);
      }
    });
    ipcMain.once('pick-port', (_e, p) => { console.log('[main] pick-port ' + p); const v = parseInt(p, 10); resolve(v >= 1 && v <= 65535 ? v : null); });
    ipcMain.once('port-cancel', () => { console.log('[main] port-cancel'); resolve(null); });
    portWin.on('closed', () => { console.log('[main] portWin closed'); if (resolve) resolve(null); });
  });
}

// ---------------- main window ----------------
function openMain(port) {
  currentPort = port;
  const url = `http://localhost:${port}`;
  Menu.setApplicationMenu(Menu.buildFromTemplate([
    { label: 'Harakiri', submenu: [
      { label: 'Open in browser', click: () => shell.openExternal(url) },
      { type: 'separator' },
      { label: 'Stop server & quit', click: () => { stopServer(); app.quit(); } },
      { label: 'Quit (server keeps running)', click: () => app.quit() },
    ]},
  ]));

  mainWin = new BrowserWindow({ width: 1440, height: 920, show: false, backgroundColor: '#070b13' });
  mainWin.setMenuBarVisibility(false);
  mainWin.loadURL(url);
  mainWin.once('ready-to-show', () => mainWin.show());

  if (TEST_MODE) {
    let loads = 0;
    mainWin.webContents.on('did-finish-load', async () => {
      loads++;
      if (loads === 1) {
        // first load: grab a token, store it, reload authenticated
        try {
          const r = await fetch(`http://localhost:${port}/api/login`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ username: cfg.username || 'admin', password: cfg.password || 'harakiri!@#' }),
          });
          const j = await r.json();
          if (j.token) {
            await mainWin.webContents.executeJavaScript(`localStorage.setItem('hp_token', ${JSON.stringify(j.token)})`);
            return mainWin.reload();
          }
        } catch {}
      }
      // second load: let charts paint → click Generate (Packs) → scroll to bottom row → capture → quit
      setTimeout(async () => {
        try {
          await mainWin.webContents.executeJavaScript(`
            (() => { const b = [...document.querySelectorAll('button')].find(x => x.textContent.toUpperCase().includes('GENERATE PACK')); if (b) b.click(); return !!b; })()
          `);
        } catch {}
      }, 3500);
      setTimeout(async () => {
        // bring the Sweep Control panel (pack generator lives there now) into view
        try { await mainWin.webContents.executeJavaScript(`
          (() => { const h = [...document.querySelectorAll('h3')].find(x => x.textContent.toUpperCase().includes('SWEEP CONTROL')); if (h) h.scrollIntoView({ block: 'start' }); return !!h; })()
        `); } catch {}
      }, 6000);
      setTimeout(async () => {
        try {
          const img = await mainWin.webContents.capturePage();
          const f = path.join(os.tmpdir(), 'harakiri_panel_test.png');
          fs.writeFileSync(f, img.toPNG());
          console.log('TEST_OK ' + f);
        } catch (e) { console.log('TEST_FAIL ' + e.message); }
        app.quit();
      }, 8500);
    });
  }

  mainWin.on('close', (e) => {
    if (TEST_MODE || mainWin.isDestroyed()) return;
    e.preventDefault();
    dialog.showMessageBox(mainWin, {
      type: 'question', buttons: ['Keep server running', 'Stop server & quit'],
      defaultId: 0, cancelId: 1, title: 'Harakiri Panel',
      message: 'Close the app?',
      detail: `The panel server keeps serving ${url} in the background.`,
    }).then(({ response }) => { if (response === 1) stopServer(); mainWin.destroy(); });
  });
}

// ---------------- lifecycle ----------------
console.log('[main] starting argv=' + JSON.stringify(process.argv.slice(1)) + ' execPath=' + process.execPath + ' panel=' + PANEL);
const gotLock = app.requestSingleInstanceLock();
console.log('[main] single-instance lock=' + gotLock);
if (!gotLock) app.quit();

app.on('second-instance', () => { console.log('[main] second-instance'); if (mainWin) { mainWin.show(); mainWin.focus(); } });
app.on('exit', (code) => console.log('[main] exit code=' + code));

app.whenReady().then(async () => {
  console.log('[main] ready');
  let port = CLI_PORT || cfg.port || 8787;
  if (!CLI_PORT) {
    const picked = await askPort(port);
    console.log('[main] port picked=' + picked);
    if (picked == null) return app.quit();
    port = picked;
  }

  setStatus('checking firewall rule…');
  const fw = ensureFirewall(port);
  console.log('[main] firewall ' + JSON.stringify(fw));
  setStatus(fw.ok ? `firewall: ${fw.changed ? 'rule added' : 'already open'} (TCP ${port})` : 'firewall: ' + fw.error);

  setStatus(`starting server on :${port} …`);
  try { await startServer(port); console.log('[main] server up'); }
  catch (e) {
    console.log('[main] server failed: ' + e.message);
    if (portWin && !portWin.isDestroyed()) portWin.destroy();
    dialog.showErrorBox('Harakiri Panel', e.message);
    return app.quit();
  }

  // main window FIRST — destroying the port window while no other window exists
  // would fire 'window-all-closed' and quit the app.
  openMain(port);
  if (portWin && !portWin.isDestroyed()) portWin.destroy();
});

app.on('window-all-closed', () => app.quit());
