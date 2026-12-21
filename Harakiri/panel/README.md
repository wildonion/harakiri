# HARAKIRI // PANEL

Web dashboard for controlling the harakiri_sweep.exe puzzle-71 sweep.

## Layout
- `server.js`        — Node/Express server: spawns & controls the sweep, polls nvidia-smi (2 s),
                       parses engine stdout (`[GPU d][ckpt]` lines), reads gpu<N>.bin checkpoint headers.
- `harakiri_sweep.exe` — the checkpoint-capable build (copy of harakiri_sweep_ckpt.exe).
- `config.json`      — `{ port, username, password }`.
- `state.json`       — persisted sweep state (auto-written; safe to delete when stopped).
- `public/`          — built React app (vite build output).
- `src/`             — React source (canvas charts: LineChart, Gauge, Sparkline, ProgressRing, Backdrop).

## Run
```
npm install        (once)
npm run build      (after src changes)
start_panel.bat    (or: node server.js)
```
Open http://localhost:8787 — login `admin` / `harakiri!@#`.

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
