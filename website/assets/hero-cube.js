(() => {
  'use strict';

  const pref = window.matchMedia('(prefers-reduced-motion: reduce)');
  // Wire "Inspect in 3D" links on homepage case cards directly into the 3D explorer
  document.querySelectorAll('[data-load-case]').forEach((link) => {
    link.addEventListener('click', (e) => {
      const id = link.dataset.loadCase;
      if (id && window.echoTime3D) {
        e.preventDefault();
        window.echoTime3D.selectCase(id);
        const target = document.getElementById('explore-3d');
        if (target) target.scrollIntoView({ behavior: pref.matches ? 'auto' : 'smooth' });
      }
    });
  });

  // The hero and decomposition explorer share a motion preference.
  const canvas = document.getElementById('hero-canvas');
  const pauseBtn = document.getElementById('pause');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  function prefersPause() {
    try {
      return pref.matches || localStorage.getItem('echo-pause') === '1';
    } catch {
      return pref.matches;
    }
  }
  let paused = prefersPause();

  function syncPause(broadcast) {
    requestDraw();
    if (pauseBtn) {
      const label = paused ? 'Play cube animation' : 'Pause cube animation';
      pauseBtn.title = label;
      pauseBtn.setAttribute('aria-label', label);
      const path = pauseBtn.querySelector('path');
      if (path) path.setAttribute('d', paused ? 'M5 3L13 8L5 13Z' : 'M5 3v10m6-10v10');
    }
    if (broadcast) {
      try {
        localStorage.setItem('echo-pause', paused ? '1' : '0');
      } catch {}
      window.dispatchEvent(
        new CustomEvent('echotime-motion', { detail: { active: !paused, source: 'hero' } })
      );
    }
  }

  if (pauseBtn) {
    pauseBtn.addEventListener('click', () => {
      paused = !paused;
      syncPause(true);
    });
  }
  window.addEventListener('echotime-motion', (e) => {
    if (e.detail && e.detail.source === 'hero') return;
    paused = !(e.detail && e.detail.active);
    syncPause(false);
  });
  if (pref.addEventListener) {
    pref.addEventListener('change', () => {
      paused = prefersPause();
      syncPause(false);
    });
  }

  // Six real traces from the first comparison. The same point in time
  // lights up across both signals, their trends and their first differences.
  const traceKeys = ['shapeA', 'trendA', 'derivA', 'shapeB', 'trendB', 'derivB'];
  let daylight, ice, amber, highlight;
  const { sin, cos, PI } = Math;
  const turn = 2 * PI;
  const face = document.createElement('canvas');
  let yaw = 0.56,
    pitch = 0.38,
    clock = 0,
    spread = 0;
  let visible = true,
    hovered = false,
    drag = null,
    frame = 0,
    last = 0;

  function glow(g, x, y, radius, color, strength) {
    const light = g.createRadialGradient(x, y, 0, x, y, radius);
    light.addColorStop(0, color);
    light.addColorStop(0.3, color + '60');
    light.addColorStop(1, color + '00');
    g.globalAlpha = strength;
    g.fillStyle = light;
    g.fillRect(x - radius, y - radius, radius * 2, radius * 2);
  }

  function resize() {
    daylight = document.documentElement.dataset.labTheme === 'light';
    ice = daylight ? '#006f8c' : '#61e5ff';
    amber = daylight ? '#b35e08' : '#ffbd62';
    highlight = daylight ? '#14294a' : '#ffffff';
    const pixels = Math.round(canvas.clientWidth * Math.min(2, window.devicePixelRatio || 1));
    if (!pixels) return;
    canvas.width = canvas.height = face.width = face.height = pixels;
    const g = face.getContext('2d');
    g.setTransform(pixels / 360, 0, 0, pixels / 360, pixels / 2, pixels / 2);
    g.fillStyle = daylight ? '#f8fbff' : '#030405';
    g.fillRect(-180, -180, 360, 360);
    glow(g, -32, -53, 166, '#0891b9', daylight ? 0.12 : 0.25);
    glow(g, 25, 74, 133, '#f38e28', daylight ? 0.1 : 0.16);
    // A fixed star field and vernier ring keep the orbit legible.
    g.fillStyle = daylight ? '#507497' : '#c1dfff';
    for (let i = 0; i < 200; i++) {
      const radius = 153 * Math.sqrt(i / 200);
      g.globalAlpha = 0.12 + (0.26 * (i % 5)) / 4;
      g.fillRect(radius * cos(i * 2.4), radius * sin(i * 2.4), 1, 1);
    }
    g.globalAlpha = 1;
    for (const r of [157, 172]) {
      g.strokeStyle = daylight ? '#62799866' : '#9dced842';
      g.beginPath();
      g.arc(0, 0, r, 0, turn);
      g.stroke();
    }
    for (let i = 0; i < 144; i++) {
      g.fillStyle = i % 36 === 0 ? highlight : i % 6 === 0 ? (daylight ? '#4b6379' : '#a5c9d5') : '#7598ab80';
      g.fillRect(-0.5, -169, 1, i % 36 === 0 ? 11 : i % 6 === 0 ? 7 : 3);
      g.rotate(turn / 144);
    }
    requestDraw();
  }

  function line(points, ink, opacity, width) {
    ctx.strokeStyle = ink;
    ctx.globalAlpha = opacity;
    ctx.lineWidth = width;
    ctx.beginPath();
    for (const point of points) ctx.lineTo(point[0], point[1]);
    ctx.stroke();
  }

  function spark([x, y], ink, r) {
    glow(ctx, x, y, r, ink, daylight ? 0.5 : 0.84);
    ctx.globalAlpha = 1;
    ctx.fillStyle = highlight;
    ctx.beginPath();
    ctx.arc(x, y, r * 0.13, 0, turn);
    ctx.fill();
  }

  function paint() {
    ctx.resetTransform();
    ctx.globalAlpha = 1;
    ctx.drawImage(face, 0, 0);
    const size = canvas.width;
    ctx.setTransform(size / 360, 0, 0, size / 360, size / 2, size / 2);
    ctx.lineJoin = ctx.lineCap = 'round';
    const a = yaw + 0.31 * sin(clock * 0.36),
      b = pitch + 0.08 * sin(clock * 0.51);
    const ca = cos(a),
      sa = sin(a),
      cb = cos(b),
      sb = sin(b);
    function project(x, y, z) {
      const d = z * ca - x * sa;
      const depth = d * cb - y * sb;
      const scale = (80 - spread * 4) / (1 - depth * 0.073);
      return [scale * (x * ca + z * sa), scale * (y * cb + d * sb), depth];
    }

    const height = 1 + 0.31 * spread;
    const corners = [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ];
    const rails = corners.map(([x, z]) => [project(x, -height, z), project(x, height, z)]);
    const glass = ctx.createLinearGradient(0, -93, 0, 93);
    glass.addColorStop(0, ice);
    glass.addColorStop(1, amber);
    for (const edge of rails) line(edge, glass, 0.5 - 0.4 * spread, 1);

    // Back-to-front glass plates with thin wire grids and luminous traces.
    for (let i = 5; i >= 0; i--) {
      const y = height * (i / 2.5 - 1);
      const ink = i < 3 ? ice : amber;
      const rim = corners.map(([x, z]) => project(x, y, z));
      const outer = i === 0 || i === 5;
      line([...rim, rim[0]], ink, outer ? 0.93 : 0.33, outer ? 1.4 : 0.77);
      ctx.globalAlpha = outer ? 0.055 : 0.03;
      ctx.fillStyle = ink;
      ctx.fill();
      if (outer) {
        for (let j = -0.75; j < 1; j += 0.25) {
          line([project(j, y, -1), project(j, y, 1)], ink, 0.19, 0.6);
          line([project(-1, y, j), project(1, y, j)], ink, 0.19, 0.6);
        }
        for (const point of rim) spark(point, ink, 10);
      }

      const values = window.echoExplorerData?.cases[0][traceKeys[i]];
      if (!values || values.length < 2) continue;
      const path = (z) =>
        values.map((v, j) => project((1.88 * j) / (values.length - 1) - 0.94, y - v * 0.22, z));
      for (const z of [-0.29, -0.14, 0.14, 0.29]) line(path(z), ink, 0.32, 0.74);
      const wave = path(0);
      line(wave, ink, 0.13, 5);
      line(wave, ink, 1, 1.9);
      line(wave, highlight, daylight ? 0.2 : 0.72, 0.64);
      const cursor = ((clock * 0.135 + 0.38) % 1) * (wave.length - 1);
      const j = Math.floor(cursor),
        f = cursor - j;
      const head = wave[j].map((v, k) => v + f * (wave[j + 1][k] - v));
      line([...wave.slice(Math.max(0, j - 4), j + 1), head], highlight, 0.9, 1.36);
      spark(head, ink, 13);
    }
  }

  function requestDraw() {
    if (!frame && visible && !document.hidden) frame = requestAnimationFrame(draw);
  }
  function draw(now) {
    frame = 0;
    if (!visible || document.hidden) return;
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 0;
    last = now;
    if (!paused && !drag) clock += dt;
    const target = hovered || drag ? 1 : 0;
    spread += (target - spread) * (paused || pref.matches ? 1 : 1 - Math.exp(-dt * 8));
    paint();
    if (!paused && (!drag || Math.abs(target - spread) > 0.001)) requestDraw();
  }
  canvas.addEventListener('pointerenter', (e) => {
    hovered = e.pointerType !== 'touch';
    requestDraw();
  });
  canvas.addEventListener('pointerleave', () => {
    hovered = false;
    requestDraw();
  });
  canvas.addEventListener('pointerdown', (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    drag = { id: e.pointerId, x: e.clientX, y: e.clientY, yaw, pitch };
    requestDraw();
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag || drag.id !== e.pointerId) return;
    yaw = drag.yaw + (e.clientX - drag.x) * 0.011;
    pitch = Math.min(1.28, Math.max(0.1, drag.pitch + (e.clientY - drag.y) * 0.008));
    requestDraw();
  });
  canvas.addEventListener('lostpointercapture', (e) => {
    if (drag?.id === e.pointerId) {
      drag = null;
      requestDraw();
    }
  });
  window.addEventListener('echotime-theme', resize);
  document.addEventListener('visibilitychange', requestDraw);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    last = 0;
    requestDraw();
  }).observe(canvas);
  new ResizeObserver(resize).observe(canvas);
  resize();
  syncPause(false);
})();
