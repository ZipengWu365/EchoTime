(() => {
  'use strict';
  const $ = (id) => document.getElementById('x3d-' + id);
  const root = $('root'),
    canvas = $('canvas'),
    theatre = $('theatre');
  if (!canvas || !window.echoExplorerData || !canvas.getContext('2d', { alpha: false })) return;
  const { cases, layers } = window.echoExplorerData;
  const scene = window.echoSignalScene(canvas);
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const all = (selector) => Array.from(root.querySelectorAll(selector));
  const rows = all('[data-layer]'),
    presets = all('[data-view]'),
    tabs = all('[data-case]');
  const pressed = (el, value) => el.setAttribute('aria-pressed', String(value));
  const describe = (el, text) => {
    el.title = text;
    el.setAttribute('aria-label', text);
  };
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const fmt = (v) => v.toFixed(2);
  const views = { iso: [-0.43, 0.31], front: [0, 0.055], side: [-1.18, 0.32], top: [-0.04, 1.16] };
  const s = {
    hover: null,
    active: null,
    drift: 0,
    orbit: true,
    enter: 0,
    focus: 0,
    weights: layers.map(() => 0),
    tIdx: 0,
    bin: 0,
    clock: 0.28,
    speed: 1,
    yaw: views.iso[0],
    pitch: views.iso[1],
    zoom: 1,
    explode: 0.82,
    panX: 0,
    panY: 0,
  };
  const target = { yaw: s.yaw, pitch: s.pitch, zoom: 1, explode: s.explode, panX: 0, panY: 0 };
  let c,
    cursor,
    binCursor,
    playing = false,
    touring = false,
    step = 0,
    elapsed = 0;
  let visible = false,
    pending = 0,
    last = 0,
    dirty = true;
  let paused = document.documentElement.dataset.motion === 'paused' || reduced.matches;
  let flow = !paused;
  const intro = {
    aob_hydraulic: [
      'IBM AssetOpsBench · Cooler drift vs. intact pulses',
      'Plain Pearson r is only 0.46 across Cycles 1–120. EchoTime uncovers 0.98 local step coupling and 0.97 spectral rhythm while Slow Trend (0.55) isolates oil heating drift.',
    ],
    aob_metro: [
      'IBM AssetOpsBench · Hidden mid-week air leak',
      'Whole-week correlation (0.92) looks healthy on metro_pump_1. Scrub Rolling Stability to catch coupling plunging from 0.98 to 0.20 during the April 18 fault transition.',
    ],
    aob_motor: [
      'IBM AssetOpsBench · 4 kHz phase offset vs. fault',
      'Trigger phase offset collapses pointwise Raw Shape to 0.02 on motor_01. Rhythm & Spectrum (0.96) proves the motor harmonic signature is intact, preventing a false teardown.',
    ],
    aob_chiller6: [
      'IBM AssetOpsBench · Chiller 6 BMS staging & jitter',
      '15-minute BMS polling jitter drops lock-step Shape to 0.00. Slow Trend (0.82), Spectrum (0.70) and Elastic DTW (0.59) confirm shared ramp-down into standby.',
    ],
    heatwave: [
      'Two cities, one heatwave?',
      'Phoenix and Las Vegas share a summer trend. Compare the daily changes to see how often the two cities heated up together.',
    ],
    ai_attention: [
      'What do the totals hide?',
      'Both pageview totals rise. Switch to local changes to see whether attention surged on the same days.',
    ],
    py_js: [
      'A common working week',
      'Both pages lose readers each weekend. Compare their frequency peaks with their longer trends.',
    ],
    openclaw: [
      'Does the match last?',
      'The overall shapes look alike. Inspect shorter windows to see how much the agreement varies during the rise.',
    ],
    btc_vix: [
      'When did the series align?',
      'Bitcoin prices and VIX show little overall agreement. Use the rolling view to locate short intervals of closer alignment.',
    ],
  };

  function request() {
    if (!pending && visible && !document.hidden) pending = requestAnimationFrame(frame);
  }
  function resize() {
    dirty = true;
    request();
  }
  function setTheme(key, remember = false) {
    document.documentElement.dataset.labTheme = key;
    all('[data-theme]').forEach((btn) => pressed(btn, btn.dataset.theme === key));
    const alt = key === 'dark' ? 'light' : 'dark',
      hero = document.getElementById('hero-theme');
    hero.replaceChildren(root.querySelector('[data-theme=' + alt + '] svg').cloneNode(true));
    describe(hero, 'Switch 3D to ' + alt + ' mode');
    if (remember) {
      try {
        localStorage.setItem('echo-3d-theme', key);
      } catch {}
      const url = new URL(location.href);
      if (url.searchParams.has('theme')) {
        url.searchParams.set('theme', key);
        try {
          history.replaceState(null, '', url);
        } catch {}
      }
    }
    window.dispatchEvent(new CustomEvent('echotime-theme'));
    resize();
  }
  let initial = new URLSearchParams(location.search).get('theme');
  if (!['light', 'dark'].includes(initial)) {
    try {
      initial = localStorage.getItem('echo-3d-theme');
    } catch {}
  }
  setTheme(initial === 'light' ? 'light' : 'dark');
  all('[data-theme]').forEach((btn) => (btn.onclick = () => setTheme(btn.dataset.theme, true)));
  document.getElementById('hero-theme').onclick = () =>
    setTheme(document.documentElement.dataset.labTheme === 'dark' ? 'light' : 'dark', true);

  function updateReadout() {
    if (s.active === 'spectral') {
      s.bin = clamp(Math.floor(binCursor), 0, c.specA.length - 1);
      const label = 'Bin ' + (s.bin + 1) + ' / ' + c.specA.length;
      $('time').value = s.bin;
      $('time').setAttribute('aria-valuetext', label);
      $('time-out').textContent = label;
      $('ro-va').textContent = c.specA[s.bin].toFixed(3);
      $('ro-vb').textContent = c.specB[s.bin].toFixed(3);
      request();
      return;
    }
    s.tIdx = clamp(Math.round(cursor), 0, c.labels.length - 1);
    const n = s.tIdx;
    $('time').value = n;
    $('time').setAttribute('aria-valuetext', c.labels[n]);
    $('time-out').textContent = c.labels[n];
    const value = (v) => v.toLocaleString('en-US', { maximumFractionDigits: 2 });
    $('ro-va').textContent = value(c.rawA[n]) + ' ' + c.unitA;
    $('ro-vb').textContent = value(c.rawB[n]) + ' ' + c.unitB;
    $('ro-vr').textContent = fmt(c.rolling[n]);
    request();
  }
  function inspector() {
    const ly = layers.find((l) => l.id === s.active),
      freq = ly?.domain === 'freq';
    const [title, note] = intro[c.id] || [c.shortTitle, c.hook];
    $('time').max = (freq ? c.specA : c.labels).length - 1;
    $('domain').textContent = freq ? 'Frequency' : 'Time scan';
    $('ro-vr').parentElement.hidden = freq;
    $('hint').textContent = ly ? 'Click to sample · Drag to orbit' : 'Drag to orbit · Select a layer';
    $('back').hidden = !ly;
    updateReadout();
    $('detail-title').textContent = ly ? ly.name + ' · ' + fmt(c.scores[ly.id]) : title;
    $('detail-case').textContent = ly ? c.layerNotes[ly.id] : note;
    $('axis-note').textContent = freq
      ? 'Frequency · slow to fast · power relative to peak'
      : c.labels[0] + ' → ' + c.labels.at(-1) + (ly ? '' : ' · 03 uses frequency');
    $('detail-asks').textContent = ly
      ? ly.asks
      : 'The first five layers contribute equally to the mean. The last layer plots the same comparison in shorter windows.';
    const notes = {
      shape: 'Both curves are standardised. Compare peaks at the same time before allowing any shift.',
      trend:
        'The smoothed curves emphasise slow changes. A shared trend can mask disagreement from one step to the next.',
      spectral:
        'The bars summarise the whole interval in 32 frequency bins. Select a bin to read its relative power for each series.',
      derivative:
        'The stems show first differences after standardisation. Opposite signs indicate movement in opposite directions.',
      dtw: 'The plot samples a constrained alignment on resampled curves. Amber links join different time positions. Cyan links join the same position.',
      rolling:
        'Each window spans ' +
        c.window +
        ' observations. Green marks scores of at least 0.70, amber starts at 0.45 and coral marks lower values.',
    };
    $('detail-action').textContent = ly
      ? notes[ly.id]
      : 'Select a layer to see it in detail. Use the arrow keys to rotate, Shift and drag to pan, or pinch to zoom. Press Escape to return.';
  }
  function hover(id) {
    if (id === s.hover) return;
    s.hover = id;
    rows.forEach((btn) => btn.classList.toggle('pointed', btn.dataset.layer === id));
    canvas.classList.toggle('hovering-layer', Boolean(id));
    request();
  }
  function angle(name) {
    s.orbit = name === 'iso';
    presets.forEach((btn) => pressed(btn, btn.dataset.view === name));
  }
  function zoom(k) {
    target.zoom = clamp(k, 0.65, 2.6);
    $('zoom').textContent = Math.round(target.zoom * 100) + '%';
    request();
  }
  function frameView(name, angles = views[name]) {
    [target.yaw, target.pitch] = angles;
    target.panX = target.panY = 0;
    angle(name);
    zoom(1);
  }
  function selectLayer(id) {
    const ly = layers.find((l) => l.id === id);
    hover(null);
    s.active = ly?.id || null;
    rows.forEach((btn) => pressed(btn, btn.dataset.layer === s.active));
    if (ly) frameView('', [ly.camera.yaw, ly.camera.pitch]);
    else frameView('iso');
    inspector();
    request();
  }
  function selectCase(id) {
    const next = cases.find((item) => item.id === id);
    if (!next) return;
    c = next;
    s.enter = 0;
    tabs.forEach((btn) => pressed(btn, btn.dataset.case === c.id));
    for (const [key, value] of Object.entries({
      title: c.title,
      source: c.sourceLabel,
      pearson: fmt(c.refs.pearson),
      mean: fmt(c.componentMean),
      'leg-a': c.leftName,
      'leg-b': c.rightName,
      code: c.python,
    }))
      $(key).textContent = value;
    $('report-link').href = c.reportHref;
    $('play-link').href = c.playgroundHref;
    rows.forEach((btn) => {
      const score = c.scores[btn.dataset.layer];
      btn.querySelector('[data-score-for]').textContent = fmt(score);
      btn.querySelector('[data-bar-for]').style.width = (score * 100).toFixed(1) + '%';
    });
    binCursor = c.specPeak;
    cursor = Math.floor(c.labels.length * 0.45);
    inspector();
  }
  function play(on) {
    playing = on;
    pressed($('play'), on);
    describe($('play'), on ? 'Pause scan' : 'Play scan');
    request();
  }
  function tour(on) {
    touring = on;
    elapsed = 0;
    pressed($('tour'), on);
    $('tour').querySelector('span').textContent = on ? 'Stop ' + (step + 1) + '/6' : 'Guided tour';
    if (on) selectLayer(layers[step].id);
  }
  function setFlow(on) {
    flow = on;
    pressed($('motion'), on);
    describe($('motion'), on ? 'Pause signal flow' : 'Animate signal flow');
    request();
  }
  function syncMotion(stopped) {
    paused = stopped;
    setFlow(!paused);
    if (paused) {
      play(false);
      tour(false);
    }
  }
  window.addEventListener('echotime-motion', (e) => syncMotion(!e.detail.active));
  reduced.addEventListener('change', () =>
    syncMotion(reduced.matches || document.documentElement.dataset.motion === 'paused')
  );
  $('motion').onclick = () => setFlow(!flow);
  $('play').onclick = () => play(!playing);
  $('tour').onclick = () => {
    step = 0;
    tour(!touring);
  };
  $('speed').onclick = () => {
    s.speed = s.speed === 1 ? 2 : s.speed === 2 ? 0.5 : 1;
    $('speed').textContent = s.speed + '×';
    $('speed').setAttribute('aria-label', 'Playback speed ' + s.speed + '×');
    request();
  };
  function scrub(n) {
    play(false);
    if (s.active === 'spectral') binCursor = n;
    else cursor = n;
    updateReadout();
  }
  $('time').oninput = (e) => scrub(Number(e.target.value));
  $('explode').oninput = (e) => {
    tour(false);
    if (s.active) selectLayer(null);
    target.explode = Number(e.target.value) / 100;
    $('explode-out').textContent = e.target.value + '%';
    request();
  };
  $('copy').onclick = async () => {
    try {
      await navigator.clipboard.writeText(c.python);
      $('copy').textContent = 'Copied';
    } catch {
      const range = document.createRange();
      range.selectNodeContents($('code'));
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      $('copy').textContent = 'Text selected';
    }
    setTimeout(() => {
      $('copy').textContent = 'Copy';
    }, 1500);
  };

  window.echoTime3D = {
    selectCase(id) {
      tour(false);
      selectCase(id);
    },
    selectLayer(id) {
      tour(false);
      selectLayer(id);
    },
  };
  function toggleLayer(id) {
    tour(false);
    selectLayer(s.active === id ? null : id);
  }
  tabs.forEach((btn) => (btn.onclick = () => window.echoTime3D.selectCase(btn.dataset.case)));
  rows.forEach((btn) => {
    btn.onclick = () => toggleLayer(btn.dataset.layer);
    btn.onpointerenter = (e) => {
      if (e.pointerType === 'mouse' && !s.active) hover(btn.dataset.layer);
    };
    btn.onpointerleave = () => hover(null);
  });
  $('back').onclick = $('show-all').onclick = () => window.echoTime3D.selectLayer(null);
  presets.forEach(
    (btn) =>
      (btn.onclick = () => {
        tour(false);
        if (btn.dataset.view === 'reset') {
          target.explode = 0.82;
          $('explode').value = 82;
          $('explode-out').textContent = '82%';
          selectLayer(null);
        } else frameView(btn.dataset.view);
      })
  );
  $('zoom-in').onclick = () => zoom(target.zoom + 0.15);
  $('zoom-out').onclick = () => zoom(target.zoom - 0.15);

  // An in-page modal works on phones and offline without a fullscreen permission.
  function expand(on) {
    if (on === theatre.open) return;
    if (on) {
      theatre.append(root);
      theatre.showModal();
    } else {
      theatre.close();
      theatre.before(root);
    }
    pressed($('expand'), on);
    describe($('expand'), on ? 'Exit expanded view' : 'Expand lab');
    $('expand').focus({ preventScroll: true });
    resize();
  }
  $('expand').onclick = () => expand(!theatre.open);
  theatre.oncancel = (e) => {
    e.preventDefault();
    expand(false);
  };
  root.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      if (theatre.open) expand(false);
      else window.echoTime3D.selectLayer(null);
    }
  });

  function rotate(dx, dy) {
    angle('');
    target.yaw = clamp(target.yaw - dx, -1.45, 1.45);
    target.pitch = clamp(target.pitch + dy, 0.025, 1.4);
    request();
  }
  canvas.onkeydown = (e) => {
    if (e.key.startsWith('Arrow')) {
      e.preventDefault();
      tour(false);
      rotate(
        0.13 * ((e.key === 'ArrowRight') - (e.key === 'ArrowLeft')),
        0.09 * ((e.key === 'ArrowDown') - (e.key === 'ArrowUp'))
      );
    }
    if (e.key === 'Home') {
      e.preventDefault();
      window.echoTime3D.selectLayer(null);
    }
  };
  const pointers = new Map();
  let moved = false,
    distance = 0;
  function span() {
    const [p, q] = pointers.values();
    return Math.hypot(p.x - q.x, p.y - q.y);
  }
  function pick(e) {
    const r = canvas.getBoundingClientRect();
    return scene.pick(e.clientX - r.left, e.clientY - r.top);
  }
  canvas.onpointerdown = (e) => {
    if (e.button !== 0 || pointers.size >= 2) return;
    canvas.setPointerCapture(e.pointerId);
    if (!pointers.size) {
      moved = false;
      distance = 0;
    }
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size === 2) moved = true;
    hover(null);
  };
  canvas.onpointermove = (e) => {
    const pt = pointers.get(e.pointerId);
    if (!pt) {
      if (e.pointerType === 'mouse' && !pointers.size) hover(pick(e));
      return;
    }
    const dx = e.clientX - pt.x,
      dy = e.clientY - pt.y;
    const oldSpan = pointers.size === 2 ? span() : 0;
    pt.x = e.clientX;
    pt.y = e.clientY;
    distance += Math.hypot(dx, dy);
    if (distance < 4 && !moved) return;
    moved = true;
    tour(false);
    canvas.classList.add('dragging');
    if (oldSpan > 1) zoom((target.zoom * span()) / oldSpan);
    if (e.shiftKey || pointers.size === 2) {
      const w = canvas.clientWidth,
        h = canvas.clientHeight,
        k = pointers.size;
      target.panX = clamp(target.panX + dx / k, -w * 0.48, w * 0.48);
      target.panY = clamp(target.panY + dy / k, -h * 0.48, h * 0.48);
      request();
    } else rotate(dx * 0.006, dy * 0.005);
  };
  canvas.onpointerup =
    canvas.onpointercancel =
    canvas.onlostpointercapture =
      (e) => {
        if (!pointers.delete(e.pointerId)) return;
        if (!pointers.size) canvas.classList.remove('dragging');
        if (!moved && e.type === 'pointerup') {
          const hit = pick(e);
          if (s.active && s.focus > 0.95) {
            const r = canvas.getBoundingClientRect();
            const u = scene.position(e.clientX - r.left, e.clientY - r.top);
            if (u !== null) {
              tour(false);
              scrub(
                s.active === 'spectral'
                  ? Math.min(c.specA.length - 1, Math.floor(u * c.specA.length))
                  : Math.round(u * (c.labels.length - 1))
              );
            }
          } else if (hit) toggleLayer(hit);
          else if (s.active) toggleLayer(s.active);
        }
      };
  canvas.onpointerleave = () => hover(null);
  canvas.addEventListener(
    'wheel',
    (e) => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      zoom(target.zoom * Math.exp(-e.deltaY * 0.002));
    },
    { passive: false }
  );

  function frame(now) {
    pending = 0;
    if (!visible || document.hidden) return;
    if (dirty) {
      scene.resize();
      dirty = false;
    }
    const dt = last ? Math.min(0.05, (now - last) / 1000) : 0.016;
    last = now;
    if (flow) {
      s.clock += dt * s.speed;
      if (s.orbit && !s.hover && !pointers.size && !s.active) s.drift += dt * 0.43;
    }
    if (playing && s.active === 'spectral') {
      binCursor = (binCursor + dt * c.specA.length * 0.086 * s.speed) % c.specA.length;
      if (Math.floor(binCursor) !== s.bin) updateReadout();
    } else if (playing) {
      cursor = (cursor + dt * c.labels.length * 0.086 * s.speed) % c.labels.length;
      if (Math.min(Math.round(cursor), c.labels.length - 1) !== s.tIdx) updateReadout();
    }
    if (touring) {
      elapsed += dt * s.speed;
      if (elapsed > 5) {
        step++;
        if (step === layers.length) {
          tour(false);
          selectLayer(null);
        } else tour(true);
      }
    }
    const instant = paused || reduced.matches;
    s.enter = instant ? 1 : Math.min(1, s.enter + dt * 1.14);
    let moving = false;
    const ease = instant ? 1 : 1 - Math.exp(-dt * (pointers.size ? 23 : 8));
    function damp(x, y) {
      const value = x + (y - x) * ease;
      if (Math.abs(y - value) < 0.0004) return y;
      moving = true;
      return value;
    }
    for (const key in target) s[key] = damp(s[key], target[key]);
    s.sway = damp(s.sway || 0, s.orbit && !s.active ? Math.sin(s.drift) * 0.057 : 0);
    s.focus = damp(s.focus, s.active ? 1 : 0);
    layers.forEach((ly, i) => {
      s.weights[i] = damp(s.weights[i], s.active === ly.id ? 1 : 0);
    });
    scene.draw(s, c);
    if (flow || playing || touring || moving || s.enter < 1) request();
    else last = 0;
  }
  const initQuery = new URLSearchParams(location.search);
  const queryCase = initQuery.get('case');
  const queryLayer = initQuery.get('layer');
  selectCase(cases.some((item) => item.id === queryCase) ? queryCase : cases[0].id);
  if (queryLayer && layers.some((item) => item.id === queryLayer)) selectLayer(queryLayer);
  setFlow(flow);
  new ResizeObserver(resize).observe(canvas);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    last = 0;
    request();
  }).observe(canvas);
  document.addEventListener('visibilitychange', () => {
    last = 0;
    request();
  });
  window.addEventListener('resize', resize);
})();
