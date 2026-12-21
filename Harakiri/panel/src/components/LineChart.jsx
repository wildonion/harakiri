import React, { useEffect, useRef } from 'react';

// Canvas multi-series time chart — smooth real-time, zero blink.
// - rAF loop; data via ref (poll updates never re-run the effect / never remount)
// - resize() guarded: canvas is only cleared when its pixel size ACTUALLY changes
//   (unguarded cv.width assignment = 1-frame blank = the old "blink" bug)
// - glow via layered strokes instead of shadowBlur (shadowBlur on long paths
//   drops frames and looks like flicker)
// - x-window glides toward now; y-range eased so spikes don't snap the axis
export default function LineChart({ series, h = 170, unit = '', windowMs = 30 * 60e3, yFmt }) {
  const ref = useRef(null);
  const dataRef = useRef(series);
  dataRef.current = series;

  useEffect(() => {
    const cv = ref.current;
    const ctx = cv.getContext('2d');
    const DPR = Math.min(window.devicePixelRatio || 1, 2);
    let W = 0; const H = h;
    let winT0 = Date.now() - windowMs, winT1 = Date.now();
    let sYMin = null, sYMax = null;

    function resize() {
      const nw = Math.max(120, cv.parentElement.clientWidth - 32);
      // GUARD: only touch the canvas buffer when dimensions really changed —
      // assigning cv.width clears it even with an identical value.
      if (nw === W && cv.width === Math.round(nw * DPR)) return;
      W = nw;
      cv.width = Math.round(W * DPR); cv.height = Math.round(H * DPR);
      cv.style.width = W + 'px'; cv.style.height = H + 'px';
      ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    }
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(cv.parentElement);

    function niceMax(v) {
      if (v <= 0) return 1;
      const e = Math.pow(10, Math.floor(Math.log10(v)));
      const m = v / e;
      const nm = m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10;
      return nm * e;
    }

    let lastT = performance.now();
    function frame(now) {
      const dt = Math.min(64, now - lastT); lastT = now;
      const kw = 1 - Math.exp(-dt / 250);          // window glide (~250 ms)
      winT1 += (Date.now() - winT1) * kw;
      winT0 += (Date.now() - windowMs - winT0) * kw;
      const t0 = winT0, t1 = winT1;

      const S = dataRef.current;
      ctx.clearRect(0, 0, W, H);

      // ---- y range from visible data (eased) ----
      let vmax = -Infinity, vmin = Infinity, any = false;
      for (const s of S) {
        for (let i = s.data.length - 1; i >= 0; i--) {
          const [t, v] = s.data[i];
          if (t < t0 - windowMs * 0.15) break;
          any = true;
          if (v > vmax) vmax = v;
          if (v < vmin) vmin = v;
        }
      }
      if (!any || vmax === -Infinity) { vmin = 0; vmax = 1; }
      if (vmin > 0 && vmin < vmax * 0.35) vmin = 0;
      const pad = (vmax - vmin) * 0.12 || 1;
      const yMaxT = niceMax(vmax + pad);
      const yMinT = vmin === 0 ? 0 : Math.max(0, vmin - pad);
      if (sYMin === null) { sYMin = yMinT; sYMax = yMaxT; }
      else { const ky = 1 - Math.exp(-dt / 400); sYMin += (yMinT - sYMin) * ky; sYMax += (yMaxT - sYMax) * ky; }
      const yMin = sYMin, yMax = sYMax;

      const PL = 46, PR = 10, PT = 8, PB = 20;
      const iw = W - PL - PR, ih = H - PT - PB;
      const X = (t) => PL + ((t - t0) / (t1 - t0 || 1)) * iw;
      const Y = (v) => PT + ih - ((v - yMin) / (yMax - yMin || 1)) * ih;

      // ---- grid + labels ----
      ctx.font = '10px Consolas, monospace';
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      const ticks = 4;
      for (let i = 0; i <= ticks; i++) {
        const v = yMin + ((yMax - yMin) * i) / ticks;
        const y = Y(v);
        ctx.strokeStyle = 'rgba(148,180,220,0.07)';
        ctx.beginPath(); ctx.moveTo(PL, y); ctx.lineTo(W - PR, y); ctx.stroke();
        ctx.fillStyle = 'rgba(107,124,149,0.85)';
        ctx.fillText((yFmt ? yFmt(v) : (v >= 100 ? v.toFixed(0) : v.toFixed(1))) + unit, PL - 6, y);
      }
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (let m = 0; m <= 5; m++) {
        const t = t0 + ((t1 - t0) * m) / 5;
        const x = X(t);
        ctx.strokeStyle = 'rgba(148,180,220,0.05)';
        ctx.beginPath(); ctx.moveTo(x, PT); ctx.lineTo(x, PT + ih); ctx.stroke();
        const ago = Math.round((Date.now() - t) / 60000);
        ctx.fillStyle = 'rgba(107,124,149,0.8)';
        ctx.fillText(ago === 0 ? 'now' : `-${ago}m`, x, H - PB + 6);
      }

      // ---- series (layered-stroke glow: cheap + stable) ----
      for (const s of S) {
        const pts = [];
        for (let i = s.data.length - 1; i >= 0; i--) {
          const p = s.data[i];
          if (p[0] < t0 - windowMs * 0.15) break;
          pts.push(p);
        }
        pts.reverse();
        if (pts.length < 2) continue;

        ctx.save();
        ctx.beginPath();
        ctx.rect(PL, PT - 2, iw, ih + 4);
        ctx.clip();

        const path = new Path2D();
        path.moveTo(X(pts[0][0]), Y(pts[0][1]));
        for (let i = 1; i < pts.length - 1; i++) {
          const xc = (X(pts[i][0]) + X(pts[i + 1][0])) / 2;
          const yc = (Y(pts[i][1]) + Y(pts[i + 1][1])) / 2;
          path.quadraticCurveTo(X(pts[i][0]), Y(pts[i][1]), xc, yc);
        }
        const lp = pts[pts.length - 1];
        path.lineTo(X(lp[0]), Y(lp[1]));

        if (s.fill !== false) {
          const g = ctx.createLinearGradient(0, PT, 0, PT + ih);
          g.addColorStop(0, s.color + '38');
          g.addColorStop(1, s.color + '02');
          const area = new Path2D(path);
          area.lineTo(X(lp[0]), Y(yMin));
          area.lineTo(X(pts[0][0]), Y(yMin));
          area.closePath();
          ctx.fillStyle = g;
          ctx.fill(area);
        }

        ctx.lineJoin = 'round'; ctx.lineCap = 'round';
        // glow layer: wide translucent stroke (no shadowBlur → no frame drops)
        ctx.strokeStyle = s.color + '2e';
        ctx.lineWidth = (s.width || 1.6) + 4;
        ctx.stroke(path);
        // core line
        ctx.strokeStyle = s.color;
        ctx.lineWidth = s.width || 1.6;
        ctx.stroke(path);

        // live head dot with pulse
        if (Date.now() - lp[0] < 8000) {
          const pr = 3 + Math.sin(Date.now() / 220) * 1.1;
          ctx.beginPath(); ctx.arc(X(lp[0]), Y(lp[1]), pr + 2.5, 0, 7);
          ctx.fillStyle = s.color + '33'; ctx.fill();
          ctx.beginPath(); ctx.arc(X(lp[0]), Y(lp[1]), pr, 0, 7);
          ctx.fillStyle = s.color; ctx.fill();
        }
        ctx.restore();
      }

      // ---- legend ----
      let lx = PL + 4;
      ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
      ctx.font = '10px Consolas, monospace';
      for (const s of S) {
        const last = s.data.length ? s.data[s.data.length - 1][1] : null;
        const label = s.name + (last !== null ? '  ' + (yFmt ? yFmt(last) : last.toFixed(1)) + unit : '');
        ctx.fillStyle = s.color;
        ctx.fillRect(lx, PT + 2, 9, 3);
        ctx.fillStyle = 'rgba(215,227,244,0.85)';
        ctx.fillText(label, lx + 13, PT + 4);
        lx += ctx.measureText(label).width + 34;
      }

      raf = requestAnimationFrame(frame);
    }
    let raf;
    frame(lastT);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, [h, unit, windowMs]);   // series via ref — effect runs once per mount

  return <canvas ref={ref} />;
}