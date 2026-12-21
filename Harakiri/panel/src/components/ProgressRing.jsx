import React, { useEffect, useRef } from 'react';

// Big canvas progress ring — smooth real-time (ref-driven target, eased sweep,
// layered-stroke glow, buffer guard so it never clears spuriously).
export default function ProgressRing({ pct = 0, size = 190, color = '#22d3ee', sub = '' }) {
  const ref = useRef(null);
  const target = useRef(pct);
  target.current = pct;
  const subRef = useRef(sub);
  subRef.current = sub;

  useEffect(() => {
    const cv = ref.current;
    const ctx = cv.getContext('2d');
    const DPR = Math.min(window.devicePixelRatio || 1, 2);
    if (cv.width !== Math.round(size * DPR)) {           // GUARD
      cv.width = Math.round(size * DPR); cv.height = Math.round(size * DPR);
      cv.style.width = size + 'px'; cv.style.height = size + 'px';
    }
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);

    let disp = target.current, raf, lastT = performance.now();
    function frame(now) {
      const dt = Math.min(64, now - lastT); lastT = now;
      const k = 1 - Math.exp(-dt / 350);                 // slower glide for the big ring
      disp += (target.current - disp) * k;
      if (Math.abs(target.current - disp) < 0.005) disp = target.current;

      const cx = size / 2, cy = size / 2, r = size / 2 - 14;
      ctx.clearRect(0, 0, size, size);

      // track
      ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(148,180,220,0.09)'; ctx.lineWidth = 9; ctx.stroke();

      // value arc (from top, clockwise) — glow layer + gradient core
      const frac = Math.min(1, Math.max(0, disp / 100));
      if (frac > 0.001) {
        const g = ctx.createLinearGradient(0, 0, size, size);
        g.addColorStop(0, color); g.addColorStop(1, '#a78bfa');
        ctx.beginPath(); ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + Math.PI * 2 * frac);
        ctx.strokeStyle = color + '26'; ctx.lineWidth = 15; ctx.lineCap = 'round'; ctx.stroke();
        ctx.strokeStyle = g; ctx.lineWidth = 9; ctx.stroke();
      }

      // inner decorative ring
      ctx.beginPath(); ctx.arc(cx, cy, r - 12, 0, Math.PI * 2);
      ctx.strokeStyle = 'rgba(148,180,220,0.06)'; ctx.lineWidth = 1; ctx.stroke();

      // center text
      ctx.textAlign = 'center';
      ctx.fillStyle = '#eaf2fd';
      ctx.font = `800 ${Math.round(size / 5.4)}px Consolas, monospace`;
      ctx.fillText(disp.toFixed(2) + '%', cx, cy + size / 16);
      const s = subRef.current;
      if (s) {
        ctx.fillStyle = 'rgba(107,124,149,0.95)';
        ctx.font = `${Math.round(size / 13)}px Consolas, monospace`;
        ctx.fillText(s, cx, cy + size / 4.6);
      }
      raf = requestAnimationFrame(frame);
    }
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [size, color]);

  return <canvas ref={ref} />;
}