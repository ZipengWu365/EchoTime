(() => {
  'use strict';

  // Wire "Inspect in 3D" links on homepage case cards directly into the 3D explorer
  document.querySelectorAll('[data-load-case]').forEach(link => {
    link.addEventListener('click', (e) => {
      const id = link.dataset.loadCase;
      if (id && window.echoTime3D) {
        e.preventDefault();
        window.echoTime3D.selectCase(id);
        const target = document.getElementById('explore-3d');
        if (target) target.scrollIntoView({ behavior: 'smooth' });
      }
    });
  });

  // Preserved EchoTime 3D rotating cube + warm particles adapted for light background
  const canvas = document.getElementById('hero-canvas');
  const pauseBtn = document.getElementById('pause');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const pref = window.matchMedia('(prefers-reduced-motion: reduce)');
  let paused = pref.matches;
  try { if (localStorage.getItem('echo-pause') === '1') paused = true; } catch {}

  function syncPause(broadcast) {
    if (pauseBtn) {
      const label = paused ? 'Play cube animation' : 'Pause cube animation';
      pauseBtn.title = label;
      pauseBtn.setAttribute('aria-label', label);
      const path = pauseBtn.querySelector('path');
      if (path) path.setAttribute('d', paused ? 'M5 3L13 8L5 13Z' : 'M5 3v10m6-10v10');
    }
    if (broadcast) {
      try { localStorage.setItem('echo-pause', paused ? '1' : '0'); } catch {}
      window.dispatchEvent(new CustomEvent('echotime-motion', { detail: { active: !paused, source: 'hero' } }));
    }
  }

  if (pauseBtn) {
    pauseBtn.addEventListener('click', () => { paused = !paused; syncPause(true); });
  }
  window.addEventListener('echotime-motion', (e) => {
    if (e.detail && e.detail.source === 'hero') return;
    paused = !(e.detail && e.detail.active);
    syncPause(false);
  });
  if (pref.addEventListener) {
    pref.addEventListener('change', () => { paused = pref.matches; syncPause(false); });
  }
  syncPause(false);

  let w = 280, h = 280, dpr = 1;
  function resize() {
    const rect = canvas.getBoundingClientRect();
    w = Math.max(120, rect.width || 280);
    h = Math.max(120, rect.height || 280);
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener('resize', resize);
  resize();

  let particles = [];
  const vertices = [
    [-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
    [-1,-1, 1],[1,-1, 1],[1,1, 1],[-1,1, 1],
  ];
  const edges = [
    [0,1],[1,2],[2,3],[3,0],
    [4,5],[5,6],[6,7],[7,4],
    [0,4],[1,5],[2,6],[3,7],
  ];
  let angleX = 0.45, angleY = 0.62, simTime = 0;

  function project(x, y, z) {
    const scale = Math.min(w, h) * 0.62;
    const k = 1 / (3.4 - z);
    return [x * k * scale + w / 2, y * k * scale + h / 2, z];
  }
  function rot(v, ax, ay, az) {
    let [x, y, z] = v;
    let c = Math.cos(ax), s = Math.sin(ax); [y, z] = [y * c - z * s, y * s + z * c];
    c = Math.cos(ay); s = Math.sin(ay); [x, z] = [x * c + z * s, -x * s + z * c];
    c = Math.cos(az); s = Math.sin(az); [x, y] = [x * c - y * s, x * s + y * c];
    return [x, y, z];
  }

  function animate() {
    requestAnimationFrame(animate);
    if (!paused) {
      angleX += 0.003;
      angleY += 0.0044;
      simTime += 16;
    }
    const angleZ = Math.sin(simTime * 0.00055) * 0.2;
    ctx.clearRect(0, 0, w, h);

    const projected = vertices.map(v => project(...rot(v, angleX, angleY, angleZ)));
    const slice = [[-0.98, 0, -0.98], [0.98, 0, -0.98], [0.98, 0, 0.98], [-0.98, 0, 0.98]]
      .map(v => project(...rot(v, angleX, angleY, angleZ)));
    ctx.beginPath();
    slice.forEach((p, i) => (i === 0 ? ctx.moveTo(p[0], p[1]) : ctx.lineTo(p[0], p[1])));
    ctx.closePath();
    ctx.fillStyle = 'rgba(255, 200, 61, 0.15)';
    ctx.fill();
    ctx.strokeStyle = 'rgba(201, 134, 0, 0.36)';
    ctx.lineWidth = 1;
    ctx.stroke();

    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    edges.forEach(([i, j]) => {
      const p1 = projected[i], p2 = projected[j];
      const depth = 0.45 + 0.55 * (((p1[2] + p2[2]) * 0.5 + 1.5) / 3);
      ctx.beginPath();
      ctx.moveTo(p1[0], p1[1]);
      ctx.lineTo(p2[0], p2[1]);
      ctx.strokeStyle = `rgba(201, 134, 0, ${depth.toFixed(3)})`;
      ctx.lineWidth = 1.35 + depth * 1.1;
      ctx.stroke();
    });

    projected.forEach(p => {
      ctx.beginPath();
      ctx.arc(p[0], p[1], 4.4, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255, 200, 61, 0.28)';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(p[0], p[1], 2.3, 0, Math.PI * 2);
      ctx.fillStyle = '#181e3b';
      ctx.fill();
    });

    if (!paused && Math.random() < 0.26 && particles.length < 34) {
      particles.push({
        x: w / 2 + (Math.random() - 0.5) * Math.min(w, h) * 0.72,
        y: h / 2 + (Math.random() - 0.5) * Math.min(w, h) * 0.72,
        vx: (Math.random() - 0.5) * 1.0,
        vy: (Math.random() - 0.5) * 1.0 - 0.3,
        life: Math.random() * 55 + 35,
        maxLife: 90,
        size: Math.random() * 1.9 + 1.0,
        blue: Math.random() < 0.28,
      });
    }
    if (!paused) {
      particles = particles.filter(p => p.life > 0);
      particles.forEach(p => { p.x += p.vx; p.y += p.vy; p.life--; p.vy += 0.014; p.vx *= 0.985; });
    }
    particles.forEach(p => {
      const a = Math.max(0, (p.life / p.maxLife) * 0.65);
      ctx.fillStyle = p.blue ? `rgba(37, 84, 204, ${(a * 0.72).toFixed(3)})` : `rgba(212, 146, 0, ${a.toFixed(3)})`;
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
      ctx.fill();
    });
  }
  requestAnimationFrame(animate);
})();
