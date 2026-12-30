# HARAKIRI // PANEL

Web dashboard for controlling the harakiri_sweep.exe puzzle-71 sweep.

## Layout
- `server.js`        — Node/Express server: spawns & controls the sweep, polls nvidia-smi (2 s),
                       parses engine stdout (`[GPU d][ckpt]` lines), reads gpu<N>.bin checkpoint headers.
- `harakiri_sweep.exe` — the checkpoint-capable build (copy of harakiri_sweep_ckpt.exe).
- `electron/`        — Electron desktop app (main.cjs, port.html, preload.cjs): asks for the port,
                        opens the firewall rule, starts the server, shows the panel in a native window.
- `config.json`      — `{ port, username, password }`.
- `state.json`       — persisted sweep state (auto-written; safe to delete when stopped).
- `schedules.json`   — scheduler jobs (auto-written by the Scheduler panel).
- `public/`          — built React app (vite build output).
- `src/`             — React source (canvas charts: LineChart, Gauge, Sparkline, ProgressRing, Backdrop).

## Run
```
npm install        (once)
npm run build      (after src changes)
npm run app        ← Electron desktop app (asks port → firewall rule → server → native window)
start_panel.bat    (or: node server.js — visible console window; then open a browser)
```
Open http://localhost:8787 — login `admin` / `harakiri!@#`.

### Desktop app (Electron)
- Double-click the **"Harakiri Panel"** desktop shortcut. On launch it **asks for the port**, then:
  - ensures a Windows Firewall inbound rule **"Harakiri Panel"** exists for that TCP port —
    UAC prompt only when the rule is missing/changed; no prompt if already open,
  - starts `node server.js` (hidden) if nothing is listening on that port yet,
  - opens the panel in a native window. Closing asks whether to keep or stop the server.
- The chosen port is written back to `config.json`, so `start_panel.bat`/browser use it too.
- Skip the prompt with `npx electron . --port <N>` (also `--test` for a headless screenshot run).

### Portable exe (`HarakiriPanel.exe`)
A single-file build of the desktop app — **copy just this one file to any Windows machine** and double-click it. On launch it does exactly what the dev app does: asks for the port → ensures the firewall rule (UAC only if missing) → starts the bundled server → native window.

- Rebuild with `npm run dist` → output at `dist\HarakiriPanel.exe`.
- The exe extracts itself to a temp dir on each launch; it also keeps a stable copy of its app bundle in **`resources\app.asar` next to the exe** (auto-created, re-copied only when the build changes). Safe to delete — it's recreated on next launch.
- All data files (`config.json`, `state.json`, `schedules.json`) are created/used **next to the exe**, wherever you put it.
- To also control a sweep from that machine, drop `harakiri_sweep.exe` into the same folder — Start/Stop then work exactly as here (checkpoints land in that folder too).

## Packs (configurable pack generator)
The **Packs** row sits in **Sweep Control**, right under the Range field. It targets
puzzle-71's top region `[2^71 − 2^60, 2^71)`; default step 2^50 → 1024 packs —
same math as `..\pack.ps1`:
- **Pack #** + **step** box: the step is keys per pack. Type it as a power of two —
  `50` or `2^50` (= 2^50 keys), `40` / `2^40`, … (large decimals and `0x…` hex are taken
  literally). A live hint shows the resolved step + valid pack range.
- **from start / from end**: counts packs up from the region bottom, or down from the top
  (closest to 2^71) — pack 0 is whichever side you pick.
- hit **Generate pack** → that pack's range (`<start>:+<count>`) is written into the
  **Range** field — then just press **Start** as usual (all other fields keep their values).
- API: `GET /api/packs?pack=<N>[&step=50|2^40|…][&dir=asc|desc]` (one pack) ·
  `GET /api/packs[&step=…][&dir=asc|desc]` (all packs).

## Scheduler (auto-start sweeps)
The **Scheduler** panel (next to Controls) creates jobs that start the sweep
automatically using the current form values as the job's args:
- **in N hours** — one-shot delay ("2 hours later").
- **at time (once)** — next occurrence of HH:MM (today or tomorrow).
- **every day at** — recurring daily at HH:MM.

Jobs are stored in `schedules.json` and survive server restarts. A job that fires
while a sweep is already running logs an error (`sweep already running`) and the
one-shot disables itself; use ▶ (run now) / ⏸ (enable-disable) / ✕ (delete) per job.
API: `GET/POST /api/schedules`, `POST /api/schedules/:id/toggle|run`, `DELETE /api/schedules/:id`.

## GPU power limit
- Controls panel has a **GPU power limit** box (default ON, GPUs `0,1,2`, `489 W`).
  - **Apply now** runs `nvidia-smi -i <gpui> -pl <watts>` immediately.
  - On every sweep **Start**, the same command is applied automatically (before the engine launches).
- Current per-GPU limits are shown live in the box (`now: GPU0 489W · …`) and via `GET /api/power`.
- `POST /api/power` `{gpui, watts}` applies it from anywhere. Limits persist on the GPUs until changed/reboot.

## Public access (port 8787)
- Host firewall rule **"Harakiri Panel"** already allows TCP 8787 on all profiles.
- Node listens on 0.0.0.0/:: → LAN + WAN ready.
- To expose publicly: forward **WAN TCP 8787 → 192.168.110.2:8787** on the router
  (Zyxel-style UI at http://192.168.110.1). Then open `http://<public-ip>:8787`.
- Re-check anytime: `netsh advfirewall firewall show rule name="Harakiri Panel"`.

## Smooth real-time charts
All canvases run their own requestAnimationFrame loop and read data through refs,
so the 1.5 s API poll never re-mounts a chart — values tween smoothly (gauges ~180 ms,
progress ring ~350 ms, chart window glides). GpuCard is memoized; LineChart/Sparkline
use quadratic-curve smoothing + eased y-axis ranges so nothing blinks or jumps.

## Start / Stop / Resume
- **Start** spawns `.\harakiri_sweep.exe <args>` with cwd = this folder, so the default
  `--checkpoint .` writes gpu0/1/2.bin here.
- **Stop** = taskkill (hard). The engine's checkpoint files make the next **Start** auto-resume —
  at most one ckpt interval of work is lost.
- If you change args while checkpoints exist, the engine FATALs on mismatch → tick `--fresh`
  or use a new checkpoint dir (the UI warns about this).

## API (token auth: `Authorization: Bearer <token>`)
- `POST /api/login` {username,password} → {token}
- `GET  /api/snapshot` — everything the UI needs (state, gpu samples, ckpt events, log tail)
- `POST /api/sweep/start` — body = form fields (target, range, batch, jobs, ...)
- `POST /api/sweep/stop`

## Dev mode
`npm run dev` → vite on :5173 proxying /api to :8787.
