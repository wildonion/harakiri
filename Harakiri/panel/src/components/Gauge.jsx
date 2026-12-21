import React, { useEffect, useRef } from 'react';

// Canvas circular gauge (270° arc) — smooth real-time: rAF loop reads target via ref,
// frame-rate-independent easing (~180 ms). Glow via layered strokes (no shadowBlur →
// 12 gauges stay cheap). Effect deps are primitives only → never re-mounts on poll.
export default function Gauge({ value = 0, max = 100, label, color = '#22d3ee', size = 96, unit = '', fmt }) {
  const ref = useRef(null);
  const target = useRef(value);
  target.current = value;
  const fmtRef = useRef(fmt);
  fmtRef.current = fmt;

  useEffect(() => {
    const cv = ref.current;
    const ctx = cv.getContext('2d');
    const DPR = Math.min(window.devicePixelRatio || 1, 2);
    if (cv.width !== Math.round(size * DPR)) {           // GUARD: don't clear on re-render
      cv.width = Math.round(size * DPR); cv.height = Math.round(size * DPR);
      cv.style.width = size + 'px'; cv.style.height = size + 'px';
    }
    ctx.setTransform(DPR, 0, 0, DPR, 0, 0);

    let disp = target.current, raf, lastT = performance.now();
    const A0 = Math.PI * 0.75, A1 = Math.PI * 2.25;      // 270° sweep

    function frame(now) {
      const dt = Math.min(64, now - lastT); lastT = now;
      const k = 1 - Math.exp(-dt / 180);
      disp += (target.current - disp) * k;
      if (Math.abs(target.current - disp) < 0.01) disp = target.current;

      const cx = size / 2, cy = size / 2, r = size / 2 - 9;
      ctx.clearRect(0, 0, size, size);

      // track
      ctx.beginPath(); ctx.arc(cx, cy, r, A0, A1);
      ctx.strokeStyle = 'rgba(148,180,220,0.10)'; ctx.lineWidth = 6; ctx.lineCap = 'round'; ctx.stroke();

      // value arc — glow layer + core (cheap, stable)
      const frac = Math.min(1, Math.max(0, disp / max));
      if (frac > 0.003) {
        ctx.beginPath(); ctx.arc(cx, cy, r, A0, A0 + (A1 - A0) * frac);
        ctx.strokeStyle = color + '30'; ctx.lineWidth = 10; ctx.stroke();
        ctx.strokeStyle = color; ctx.lineWidth = 6; ctx.stroke();
      }

      // ticks
      ctx.strokeStyle = 'rgba(148,180,220,0.18)'; ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const a = A0 + ((A1 - A0) * i) / 4;
        ctx.beginPath();
        ctx.moveTo(cx + Math.cos(a) * (r - 9), cy + Math.sin(a) * (r - 5));
        ctx.lineTo(cx + Math.cos(a) * (r - 5), cy + Math.sin(a) * (r - 5));
        ctx.stroke();
      }

      // center text
      ctx.textAlign = 'center';
      ctx.fillStyle = '#d7e3f4';
      ctx.font = `700 ${Math.round(size / 6.2)}px Consolas, monospace`;
      ctx.textBaseline = 'alphabetic';
      const f = fmtRef.current;
      const txt = f ? f(disp) : (disp >= 100 ? disp.toFixed(0) : disp.toFixed(disp < 10 ? 1 : 0));
      ctx.fillText(txt + unit, cx, cy + size / 14);
      ctx.fillStyle = 'rgba(107,124,149,0.9)';
      ctx.font = `${Math.round(size / 11)}px Consolas, monospace`;
      ctx.fillText(label, cx, cy + size / 3.4);

      raf = requestAnimationFrame(frame);
    }
    raf = requestAnimationFrame(frame);
    return () => cancelAnimationFrame(raf);
  }, [max, label, color, size, unit]);   // fmt via ref — no re-mount when parent passes new arrow fn

  return <canvas ref={ref} />;
}