import React, { useEffect, useRef } from 'react';

// Tiny canvas sparkline — smooth real-time, zero blink.
// - resize guarded (canvas buffer only touched when size actually changes)
// - layered-stroke glow instead of shadowBlur (cheap, no frame drops)
// - eased y-range so the line doesn't jitter vertically
export default function Sparkline({ data = [], color = '#22d3ee', h = 42, fill = true }) {
  const ref = useRef(null);
  const dRef = useRef(data);
  dRef.current = data;

  useEffect(() => {
    const cv = ref.current;
    const ctx = cv.getContext('2d');
    const DPR = Math.min(window.devicePixelRatio || 1, 2);
    let W = 0; const H = h;

    function resize() {
      const nw = Math.max(60, cv.parentElement.clientWidth);
      if (nw === W && cv.width === Math.round(nw * DPR)) return;   // GUARD: no clear on same size
      W = nw;
      cv.width = Math.round(W * DPR); cv.height = Math.round(H * DPR);
      cv.style.width = W + 'px'; cv.style.height = H + 'px';
      ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    }
    resize();
    const ro = new ResizeObserver(resize);
    ro.observe(cv.parentElement);

    let sMin = null, sMax = null;
    let lastT = performance.now();

    function frame(now) {
      const dt = Math.min(64, now - lastT); lastT = now;
      const pts = dRef.current;
      ctx.clearRect(0, 0, W, H);
      if (pts.length >= 2) {
        let vmin = Infinity, vmax = -Infinity;
        for (const [, v] of pts) { if (v < vmin) vmin = v; if (v > vmax) vmax = v; }
        if (vmax - vmin < 1e-9) { vmax = vmin + 1; }
        const pad = (vmax - vmin) * .15;
        const tMin = vmin - pad, tMax = vmax + pad;
        if (sMin === null) { sMin = tMin; sMax = tMax; }
        else { const k = 1 - Math.exp(-dt / 300); sMin += (tMin - sMin) * k; sMax += (tMax - sMax) * k; }
        vmin = sMin; vmax = sMax;

        const t0 = pts[0][0], t1 = pts[pts.length - 1][0];
        const X = (t) => ((t - t0) / (t1 - t0 || 1)) * (W - 4) + 2;
        const Y = (v) => H - 3 - ((v - vmin) / (vmax - vmin)) * (H - 8);

        const path = new Path2D();
        path.moveTo(X(pts[0][0]), Y(pts[0][1]));
        for (let i = 1; i < pts.length - 1; i++) {
          const xc = (X(pts[i][0]) + X(pts[i + 1][0])) / 2;
          const yc = (Y(pts[i][1]) + Y(pts[i + 1][1])) / 2;
          path.quadraticCurveTo(X(pts[i][0]), Y(pts[i][1]), xc, yc);
        }
        const lp = pts[pts.length - 1];
        path.lineTo(X(lp[0]), Y(lp[1]));

        if (fill) {
          const g = ctx.createLinearGradient(0, 0, 0, H);
          g.addColorStop(0, color + '30'); g.addColorStop(1, color + '02');
          const area = new Path2D(path);
          area.lineTo(X(lp[0]), H); area.lineTo(X(pts[0][0]), H); area.closePath();
          ctx.fillStyle = g; ctx.fill(area);
        }
        ctx.lineJoin = 'round'; ctx.lineCap = 'round';
        ctx.strokeStyle = color + '2e'; ctx.lineWidth = 1.4 + 3; ctx.stroke(path);   // glow layer
        ctx.strokeStyle = color; ctx.lineWidth = 1.4; ctx.stroke(path);               // core

        if (Date.now() - lp[0] < 8000) {
          ctx.beginPath(); ctx.arc(X(lp[0]), Y(lp[1]), 4.4, 0, 7);
          ctx.fillStyle = color + '33'; ctx.fill();
          ctx.beginPath(); ctx.arc(X(lp[0]), Y(lp[1]), 2.4 + Math.sin(Date.now() / 250), 0, 7);
          ctx.fillStyle = color; ctx.fill();
        }
      }
      raf = requestAnimationFrame(frame);
    }
    let raf;
    frame(lastT);
    return () => { cancelAnimationFrame(raf); ro.disconnect(); };
  }, [color, h]);

  return <canvas ref={ref} />;
}