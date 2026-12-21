import React, { useEffect, useRef } from 'react';

// Animated full-screen backdrop: drifting particle field + faint grid + scan sweep.
// Lighter than before (DPR cap 1.5, fewer particles, pauses when tab hidden) so it
// never steals frames from the charts.
export default function Backdrop() {
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current;
    const ctx = cv.getContext('2d');
    let W, H, raf, parts = [];
    const DPR = Math.min(window.devicePixelRatio || 1, 1.5);

    function resize() {
      W = window.innerWidth; H = window.innerHeight;
      if (cv.width !== Math.round(W * DPR)) {          // GUARD
        cv.width = Math.round(W * DPR); cv.height = Math.round(H * DPR);
        cv.style.width = W + 'px'; cv.style.height = H + 'px';
      }
      ctx.setTransform(DPR, 0, 0, DPR, 0, 0);
    }
    resize();
    window.addEventListener('resize', resize);

    const N = 46;
    for (let i = 0; i < N; i++) {
      parts.push({ x: Math.random(), y: Math.random(), vx: (Math.random() - .5) * .00012,
                   vy: (Math.random() - .5) * .00012, r: Math.random() * 1.6 + .4, a: Math.random() * .5 + .1 });
    }

    let t = 0, lastT = performance.now();
    function frame(now) {
      const dt = Math.min(64, now - lastT); lastT = now;
      raf = requestAnimationFrame(frame);
      if (document.hidden) return;                     // pause when tab not visible
      t += dt / 1000;
      ctx.clearRect(0, 0, W, H);

      // grid
      ctx.strokeStyle = 'rgba(94,234,212,0.028)';
      ctx.lineWidth = 1;
      const g = 56;
      ctx.beginPath();
      for (let x = (t * 4) % g; x < W; x += g) { ctx.moveTo(x, 0); ctx.lineTo(x, H); }
      for (let y = (t * 2.4) % g; y < H; y += g) { ctx.moveTo(0, y); ctx.lineTo(W, y); }
      ctx.stroke();

      // particles + links
      for (const p of parts) {
        p.x += p.vx * dt; p.y += p.vy * dt;
        if (p.x < 0) p.x += 1; if (p.x > 1) p.x -= 1;
        if (p.y < 0) p.y += 1; if (p.y > 1) p.y -= 1;
      }
      ctx.lineWidth = .6;
      for (let i = 0; i < N; i++) {
        const a = parts[i];
        for (let j = i + 1; j < N; j++) {
          const b = parts[j];
          const dx = (a.x - b.x) * W, dy = (a.y - b.y) * H;
          const d2 = dx * dx + dy * dy;
          if (d2 < 150 * 150) {
            const al = (1 - Math.sqrt(d2) / 150) * .05;
            ctx.strokeStyle = `rgba(34,211,238,${al})`;
            ctx.beginPath(); ctx.moveTo(a.x * W, a.y * H); ctx.lineTo(b.x * W, b.y * H); ctx.stroke();
          }
        }
      }
      for (const p of parts) {
        const tw = .6 + .4 * Math.sin(t * 1.3 + p.r * 9);
        ctx.fillStyle = `rgba(148,210,235,${p.a * tw * .5})`;
        ctx.beginPath(); ctx.arc(p.x * W, p.y * H, p.r, 0, 7); ctx.fill();
      }

      // slow diagonal scan sweep
      const sx = ((t * 40) % (W + 600)) - 300;
      const grad = ctx.createLinearGradient(sx - 150, 0, sx + 150, H);
      grad.addColorStop(0, 'rgba(34,211,238,0)');
      grad.addColorStop(.5, 'rgba(34,211,238,0.022)');
      grad.addColorStop(1, 'rgba(34,211,238,0)');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, W, H);
    }
    raf = requestAnimationFrame(frame);
    return () => { cancelAnimationFrame(raf); window.removeEventListener('resize', resize); };
  }, []);
  return <canvas ref={ref} className="backdrop" />;
}