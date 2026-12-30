// The scene projects every sample, wire end and pick target through the same camera.
// Bloom, moving highlights and the fan-out are annotations, never extra samples.
window.echoSignalScene = function createScene(canvas) {
  'use strict';
  const g = canvas.getContext('2d', { alpha: false });
  const back = document.createElement('canvas');
  const bg = back.getContext('2d', { alpha: false });
  const { cos, sin, PI, min, max, abs, round } = Math;
  const mix = (a, b, t) => a + (b - a) * t;
  const clamp = (x, a = 0, b = 1) => max(a, min(x, b));
  const soft = (u) => clamp(u) ** 2 * (3 - 2 * clamp(u));
  const lerp = (a, b, t) => [mix(a[0], b[0], t), mix(a[1], b[1], t)];
  const tint = (c, a) =>
    c +
    round(clamp(a) * 255)
      .toString(16)
      .padStart(2, '0');
  const at = (v, t) => {
    const x = clamp(t) * (v.length - 1),
      i = Math.floor(x);
    return mix(v[i], v[min(i + 1, v.length - 1)], x - i);
  };
  const names = ['Shape', 'Trend', 'Spectrum', 'Changes', 'DTW', 'Rolling'];
  const ids = window.echoExplorerData.layers.map((l) => l.id);
  let w, h, dpr, day, a, b, ink, tone, colors, ground, markers, clock, probe, samples;
  function path(points, color, opacity = 1, width = 1, fill = null) {
    g.beginPath();
    for (const p of points) g.lineTo(p[0], p[1]);
    if (fill) {
      g.closePath();
      g.fillStyle = fill;
      g.fill();
    }
    if (opacity) {
      g.strokeStyle = tint(color, opacity);
      g.lineWidth = width;
      g.stroke();
    }
  }
  function dot(p, color, r, alpha = 1) {
    g.fillStyle = tint(color, alpha);
    g.beginPath();
    g.arc(p[0], p[1], r, 0, 2 * PI);
    g.fill();
  }
  function glow(ctx, p, color, r, alpha, ratio = 1) {
    ctx.save();
    ctx.translate(...p.slice(0, 2));
    ctx.scale(1, ratio);
    const l = ctx.createRadialGradient(0, 0, 0, 0, 0, r);
    l.addColorStop(0, tint(color, alpha));
    l.addColorStop(0.35, tint(color, alpha * 0.43));
    l.addColorStop(1, tint(color, 0));
    ctx.fillStyle = l;
    ctx.fillRect(-r, -r, 2 * r, 2 * r);
    ctx.restore();
  }
  function bead(p, color, r = 2) {
    glow(g, p, color, r * 6, day ? 0.22 : 0.55);
    dot(p, color, r + 1);
    dot(p, '#ffffff', r * 0.74);
  }
  function resize() {
    const rect = canvas.getBoundingClientRect();
    w = max(1, rect.width);
    h = max(1, rect.height);
    dpr = min(2, window.devicePixelRatio || 1, Math.sqrt(4900000 / (w * h)));
    canvas.width = back.width = round(w * dpr);
    canvas.height = back.height = round(h * dpr);
    for (const ctx of [g, bg]) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const css = getComputedStyle(canvas);
    const swatch = (name) => css.getPropertyValue('--' + name).trim();
    day = document.documentElement.dataset.labTheme === 'light';
    [ground, a, b, ink, tone] = ['ground', 'a', 'b', 'text', 'soft'].map(swatch);
    colors = ['a', 'green', 'violet', 'rose', 'b', 'sky'].map(swatch);
    bg.fillStyle = ground;
    bg.fillRect(0, 0, w, h);
    glow(bg, [w * 0.42, h * 0.37], a, w * 0.58, day ? 0.055 : 0.066, (0.7 * h) / w);
    glow(bg, [w * 0.73, h * 0.65], colors[2], w * 0.4, 0.043, h / w);
    // Fixed reference grid below the rotating volume.
    bg.strokeStyle = tint(colors[5], day ? 0.13 : 0.105);
    bg.lineWidth = 0.7;
    bg.beginPath();
    for (let i = -33; i <= 33; i++) {
      bg.moveTo(w * (0.52 + i * 0.018), h * 0.61);
      bg.lineTo(w * (0.33 + i * 0.053), h);
    }
    for (let i = 0; i < 15; i++) {
      const y = h * (0.61 + 0.44 * (i / 15) ** 1.75);
      bg.moveTo(0, y + 0.016 * h);
      bg.lineTo(w, y - 0.016 * h);
    }
    bg.stroke();
    const fade = bg.createLinearGradient(0, h * 0.61, 0, h * 0.91);
    fade.addColorStop(0, ground);
    fade.addColorStop(1, tint(ground, 0));
    bg.fillStyle = fade;
    bg.fillRect(0, h * 0.61 - 1, w, h * 0.39 + 1);
    let seed = 38;
    const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let j = 0; j < (w * h) / 1070; j++) {
      bg.fillStyle = tint(tone, (day ? 0.065 : 0.11) + rand() * (day ? 0.17 : 0.35));
      const d = 0.45 + rand() * 0.95;
      bg.fillRect(rand() * w, rand() * h, d, d);
    }
    g.lineCap = 'round';
    g.lineJoin = 'round';
  }

  function illuminate(points, color, weight = 1.5) {
    if (!day) {
      path(points, color, 0.065, weight * 5);
      path(points, color, 0.19, weight * 2.2);
    }
    path(points, color, 1, weight);
    if (!day) path(points, ink, 0.57, 0.54);
  }

  // A moving highlight follows a path exactly, independent of the time scrubber.
  function pulse(line, color, u, rad) {
    const k = clamp(u) * (line.length - 1),
      i = Math.floor(k);
    const head = lerp(line[i], line[min(line.length - 1, i + 1)], k - i);
    path([...line.slice(max(0, i - 3), i + 1), head], day ? color : ink, 0.76, 1.05);
    bead(head, color, rad);
  }

  function inputs(c, trays, alpha) {
    if (alpha < 0.02) return;
    g.save();
    g.globalAlpha = alpha;
    const x0 = w * 0.022,
      x1 = w * 0.122;
    [c.shapeA, c.shapeB].forEach((series, k) => {
      const y = h * (k ? 0.622 : 0.378),
        color = k ? b : a;
      const trace = Array.from({ length: 54 }, (_, i) => [
        mix(x0, x1, i / 53),
        y - at(series, i / 53) * min(29, h * 0.061),
      ]);
      glow(g, [(x0 + x1) / 2, y], color, x1 * 0.64, 0.1, 0.69);
      illuminate(trace, color, 1.28);
      g.fillStyle = color;
      g.textAlign = 'left';
      g.font = 'bold 11px ui-monospace,monospace';
      g.fillText(k ? 'B' : 'A', x0, y - min(29, h * 0.061) - 6);
      const p = trace[trace.length - 1];
      trays.forEach(({ i, P, opacity }) => {
        g.globalAlpha = alpha * opacity;
        const q = P(0, 0, k ? 0.6 : -0.6);
        for (let thread = -1; thread <= 1; thread++) {
          const line = [];
          for (let j = 0; j <= 36; j++) {
            const t = j / 36;
            line.push([
              mix(p[0], q[0], t) + thread * sin(PI * t) * 6,
              mix(p[1], q[1], soft(t)) + thread * sin(t * PI) * 7,
            ]);
          }
          path(line, color, thread ? 0.13 : 0.41, thread ? 0.62 : 0.97);
          if (!thread) pulse(line, color, (clock * 0.34 + i * 0.267 + k * 0.57) % 1, 1.18);
        }
        dot(q, color, 1.5);
      });
      g.globalAlpha = alpha;
    });
    g.restore();
  }

  function layer({ P, i, opacity, focus, hot }, c, t, bin) {
    if (opacity < 0.008) return;
    const color = colors[i],
      active = focus > 0.95,
      factor = day ? 0.76 : 1;
    g.save();
    g.globalAlpha = opacity;
    const quad = [P(0, 0, -1), P(1, 0, -1), P(1, 0, 1), P(0, 0, 1)];
    markers.push({ id: ids[i], p: P(0, 0, 0), q: P(1, 0, 0), quad });
    glow(g, P(0.5, 0, 0), color, w * 0.42, (hot ? 0.21 : 0.09) * factor, 0.17);
    if (active) probe = P;
    const lip = 0.055 + 0.052 * focus;
    for (const side of [
      [P(0, 0, 1), P(1, 0, 1), P(1, -lip, 1), P(0, -lip, 1)],
      [P(0, 0, 1), P(0, 0, -1), P(0, -lip, -1), P(0, -lip, 1)],
      [P(1, 0, 1), P(1, 0, -1), P(1, -lip, -1), P(1, -lip, 1)],
    ])
      path(side, color, 0.48, 0.62, tint(color, 0.08));
    path(quad, color, hot ? 1 : 0.62, hot ? 1.36 : 0.87, tint(color, day ? 0.047 : 0.071));
    for (let j = 1; j < 32; j++) path([P(j / 32, 0, -1), P(j / 32, 0, 1)], color, j % 4 ? 0.138 : 0.28, 0.65);
    for (let j = 1; j < 8; j++)
      path([P(0, 0, j / 4 - 1), P(1, 0, j / 4 - 1)], color, j === 4 ? 0.45 : 0.16, 0.64);
    for (const p of quad) {
      dot(p, color, 1.6);
      dot(p, ink, 0.7);
    }
    // Light travels on the frame. Only the white cross-section tracks the reading.
    const lead = (clock * 0.19 + 0.11 * i) % 1;
    for (const sign of [-1, 1]) {
      const x = sign < 0 ? lead : 1 - lead;
      const start = P(clamp(x + sign * 0.112), 0, sign),
        end = P(x, 0, sign);
      const beam = g.createLinearGradient(start[0], start[1], end[0], end[1]);
      beam.addColorStop(0, tint(color, 0));
      beam.addColorStop(1, tint(color, 0.9));
      g.beginPath();
      g.moveTo(start[0], start[1]);
      g.lineTo(end[0], end[1]);
      g.lineWidth = 1.27;
      g.strokeStyle = beam;
      g.stroke();
      glow(g, end, color, 11, day ? 0.26 : 0.82);
      dot(end, day ? color : ink, 1.4);
    }
    const amp = 1 + focus * 2.25;
    const zGap = i === 4 ? 0.83 : 0.47;
    const marks = [];
    if (i === 2) {
      // Frequency has its own bin axis. It never shares the date cursor.
      if (active) {
        const l = bin / c.specA.length,
          r = (bin + 1) / c.specA.length;
        path([P(l, 0, -1), P(r, 0, -1), P(r, 0, 1), P(l, 0, 1)], color, 0.8, 1, tint(color, 0.3));
      }
      [c.specA, c.specB].forEach((spec, k) => {
        const col = k ? b : a,
          z = k ? 0.49 : -0.49;
        spec.forEach((v, j) => {
          const x = (j + 0.5) / spec.length,
            r = 0.32 / spec.length,
            top = v * 0.65 * amp;
          if (active) samples.push({ u: x, p: P(x, 0, z), q: P(x, top, z) });
          const face = [P(x - r, 0, z), P(x + r, 0, z), P(x + r, top, z), P(x - r, top, z)];
          path(face, col, 0.92, 0.75, tint(col, day ? 0.47 : 0.39));
          path(
            [face[2], face[3], P(x - r, top, z - 0.23), P(x + r, top, z - 0.23)],
            col,
            0.89,
            0.8,
            tint(col, 0.73)
          );
          path(
            [face[1], face[2], P(x + r, top, z - 0.23), P(x + r, 0, z - 0.23)],
            col,
            0.49,
            0.64,
            tint(col, 0.25)
          );
          if (v > 0.15) glow(g, P(x, top, z), col, 13, 0.29 * factor);
          if (j === (active ? bin : c.specPeak)) bead(P(x, top, z), col, active ? 3.3 : 1.85);
        });
      });
    } else if (i === 5) {
      const roll = c.rolling;
      const ramp = (v) => (v >= 0.7 ? colors[1] : v >= 0.45 ? b : colors[3]);
      const point = (j, z = 0) => P(j / (roll.length - 1), (roll[j] - 0.5) * 0.79 * amp, z);
      for (let j = 1; j < roll.length; j++) {
        const col = ramp(roll[j]);
        if (active) samples.push({ u: j / (roll.length - 1), p: point(j, -0.8), q: point(j, 0.8) });
        path(
          [point(j - 1, -0.8), point(j, -0.8), point(j, 0.8), point(j - 1, 0.8)],
          col,
          0.38,
          0.55,
          tint(col, 0.26)
        );
        path([point(j - 1, 0), point(j, 0)], col, 1, 1.9);
      }
      marks.push([P(t, (at(roll, t) - 0.5) * 0.79 * amp, 0), ramp(at(roll, t))]);
    } else {
      const series = i === 1 ? [c.trendA, c.trendB] : i === 3 ? [c.derivA, c.derivB] : [c.shapeA, c.shapeB];
      const height = (i === 4 ? 0.245 : 0.395) * amp;
      const pos = (k, u) => P(u, at(series[k], u) * height, k ? zGap : -zGap);
      if (i === 4) {
        c.dtwLinks.forEach(([x, y], j) => {
          const left = pos(0, x),
            right = pos(1, y);
          const col = abs(x - y) > 0.001 ? b : a;
          path([left, right], col, 0.62, active ? 1.17 : 0.82);
          if (!(j % 4)) bead(lerp(left, right, (clock * 0.47 + j * 0.47) % 1), col, 1.13);
        });
      }
      series.forEach((values, k) => {
        const col = k ? b : a,
          z = k ? zGap : -zGap;
        const line = values.map((v, j) => P(j / (values.length - 1), v * height, z));
        if (active)
          line.forEach((p, j) =>
            samples.push({ u: j / (line.length - 1), p, q: i === 3 ? P(j / (line.length - 1), 0, z) : p })
          );
        if (i === 3) {
          for (let j = 0; j < line.length; j++) {
            path([P(j / (line.length - 1), 0, z), line[j]], col, 0.7, active ? 1.4 : 1);
            dot(line[j], col, active ? 2.4 : 1.45);
          }
          path(line, col, 0.26, 0.8);
        } else {
          if (i !== 4) {
            // Thin transverse lines turn the paired traces into wire ribbons.
            const backZ = z + (k ? 0.28 : -0.28);
            const edge = values.map((v, j) => P(j / (values.length - 1), v * height, backZ));
            path([...line, ...edge.slice().reverse()], col, 0.44, 0.59, tint(col, 0.15));
            for (let j = 0; j < line.length; j++) path([line[j], edge[j]], col, 0.39, 0.62);
            for (let j = 0; j < line.length; j += 2)
              path([P(j / (line.length - 1), 0, z), line[j]], col, 0.27, 0.62);
          }
          illuminate(line, col, active ? 2.05 : 1.47);
        }
        marks.push([pos(k, t), col]);
      });
    }
    if (i !== 2) {
      const plane = [
        P(t, -0.34 * amp, -0.93),
        P(t, -0.34 * amp, 0.93),
        P(t, 0.39 * amp, 0.93),
        P(t, 0.39 * amp, -0.93),
      ];
      path(plane, tone, 0.47, 0.8, tint(ink, day ? 0.06 : 0.11));
      path([plane[1], plane[2]], ink, 0.81, 1);
      for (const [point, col] of marks) bead(point, col, active ? 3.85 : 2.44);
    }
    g.restore();
  }

  function draw(s, c) {
    if (!w) resize();
    clock = s.clock;
    markers = [];
    probe = null;
    samples = [];
    g.drawImage(back, 0, 0, w, h);
    const compact = w < 590,
      focus = s.focus,
      yaw = s.yaw + s.sway,
      pitch = s.pitch;
    const cy = cos(yaw),
      sy = sin(yaw),
      cp = cos(pitch),
      sp = sin(pitch);
    const lead = compact ? 22 : w * 0.19,
      tail = compact ? 40 : 100;
    const left = mix(lead, w * 0.062, focus),
      right = mix(w - tail, w * 0.938, focus);
    const cx = (left + right) / 2 + s.panX,
      middle = h * 0.5 + s.panY;
    const span = (right - left) * 0.485,
      gap = h * 0.142 * (0.21 + s.explode * 0.93);
    // Fan out towards the viewer as the camera rises. This prevents the six
    // independent plots from occluding one another in the Top preset.
    const fan = soft((pitch - 0.36) / 0.75) * (1 - focus);
    const depth = min(w * 0.072, h * 0.117) * (1 + focus * 1.17 - 0.55 * fan);
    const length = max(32, (span - depth * abs(sy)) / max(0.87, cy));
    const focal = max(w * 2, h * 3.4);
    // Fit projected corners of a fixed reference box (not the data extrema).
    // Damping between boxes keeps framing independent of which case is displayed.
    const extent = length * abs(sy) + depth;
    const upper = h * mix(0.052, s.active === 'spectral' ? 0.29 : 0.175, focus);
    const lower = h * mix(0.052, s.active === 'spectral' ? 0.048 : 0.175, focus);
    const spread = (1 - focus) * 2.5 * gap;
    const shift = (upper - lower) * cp * 0.5;
    let fit = 1;
    for (const sign of [-1, 1]) {
      const v = sign > 0 ? upper : -lower;
      for (const d of [-extent, extent]) {
        const z = d - sign * spread * fan * 0.62,
          y = sign * spread + v;
        const projected = (Math.abs(y * cp - z * sp - shift) * focal) / (focal - y * sp - z * cp);
        fit = min(fit, (h * 0.474 - 12 * focus) / max(1, projected));
      }
    }
    const trays = ids
      .map((id, i) => {
        const selected = s.weights[i],
          hot = s.hover === id;
        const progress = soft((s.enter - i * 0.047) * 1.32);
        const y = (2.5 - i) * gap * (0.18 + 0.82 * progress) * (1 - selected);
        const opacity =
          (1 - focus + selected) * (s.hover && !hot && !s.active ? 0.63 : 1) * (0.16 + 0.84 * progress);
        function P(u, v, z) {
          const x = (2 * u - 1) * length,
            zz = z * depth;
          const rx = x * cy - zz * sy,
            rz = x * sy + zz * cy;
          const ry = y + v * h * 0.134,
            dist = ry * sp + (rz - y * fan * 0.62) * cp;
          const k = (s.zoom * fit * focal) / (focal - dist);
          return [cx + rx * k, middle - (ry * cp - (rz - y * fan * 0.62) * sp - shift) * k, dist];
        }
        return { i, P, focus: selected, opacity, hot, dist: P(0.5, 0, 0)[2] };
      })
      .sort((l, r) => l.dist - r.dist);
    if (!compact) inputs(c, trays, (1 - focus) * clamp((1.24 - s.zoom) * 5));
    const t = s.tIdx / (c.labels.length - 1);
    for (const tray of trays) layer(tray, c, t, s.bin);
    // Screen-space callouts remain legible when the camera is tilted.
    if (focus < 0.9) {
      const pad = compact ? 27 : 81;
      const x = w - pad;
      const space = min(23, h * 0.09);
      const labels = trays.map((tray) => ({ ...tray, p: tray.P(1, 0, 0) })).sort((l, r) => l.p[1] - r.p[1]);
      let prev = -space;
      labels.forEach(({ i, p, hot, opacity }, j) => {
        const y = clamp(p[1], max(13, prev + space), h - 13 - (5 - j) * space);
        prev = y;
        const col = colors[i];
        g.save();
        g.globalAlpha = opacity * (1 - focus);
        if (p[0] < x - 6) path([p, [x - 11, y], [x - 4, y]], col, 0.62, 0.82);
        g.fillStyle = col;
        g.font = '600 11px ui-monospace,monospace';
        g.fillText('0' + (i + 1), x, y + 4);
        if (!compact) {
          g.font = (hot ? '620' : '480') + ' 11.5px Inter,sans-serif';
          g.fillStyle = hot ? ink : tone;
          g.fillText(names[i], x + 18, y + 4);
        }
        markers.push({ id: ids[i], label: [x - 3, y] });
        g.restore();
      });
    } else {
      const id = s.active || ids[s.weights.indexOf(max(...s.weights))],
        i = ids.indexOf(id);
      g.font = '600 12px ui-monospace,monospace';
      g.fillStyle = colors[i];
      g.fillText('0' + (i + 1) + ' / ' + names[i], 111, 24);
      g.fillStyle = tone;
      g.font = '11px ui-monospace,monospace';
      const text =
        i === 2
          ? '32 bins'
          : i === 4
            ? c.dtwLinks.length + ' links'
            : i === 5
              ? c.rollingStats.count + ' windows'
              : c.nPoints + ' observations';
      if (w > 390) g.fillText(text, w - g.measureText(text).width - 16, 24);
    }
  }

  function pick(x, y) {
    let best = null,
      nearest = max(15, h * 0.065);
    for (const m of markers || []) {
      if (m.label) {
        if (x >= m.label[0] && abs(y - m.label[1]) <= 12) return m.id;
        continue;
      }
      const [x0, y0] = m.p,
        dx = m.q[0] - x0,
        dy = m.q[1] - y0;
      const u = clamp(((x - x0) * dx + (y - y0) * dy) / max(1, dx * dx + dy * dy));
      const dist = Math.hypot(x - x0 - u * dx, y - y0 - u * dy);
      if (dist < nearest) {
        nearest = dist;
        best = m.id;
      }
      let inside = true;
      for (let j = 0; j < 4; j++) {
        const p = m.quad[j],
          q = m.quad[(j + 1) % 4];
        if ((q[0] - p[0]) * (y - p[1]) < (q[1] - p[1]) * (x - p[0])) inside = false;
      }
      if (inside) {
        nearest = 0;
        best = m.id;
      }
    }
    return best;
  }
  // A point on the projected time axis is a rational function of its data
  // coordinate. Invert that projection instead of assuming linear screen spacing.
  function position(x, y) {
    if (!probe) return null;
    let nearest = 16,
      point = null;
    for (const { u, p, q } of samples) {
      const dx = q[0] - p[0],
        dy = q[1] - p[1];
      const t = clamp(((x - p[0]) * dx + (y - p[1]) * dy) / max(1, dx * dx + dy * dy));
      const distance = Math.hypot(x - p[0] - t * dx, y - p[1] - t * dy);
      if (distance < nearest) {
        nearest = distance;
        point = u;
      }
    }
    if (point !== null) return point;
    const start = probe(0, 0, 0),
      end = probe(1, 0, 0);
    const dx = end[0] - start[0],
      dy = end[1] - start[1];
    const u = clamp(((x - start[0]) * dx + (y - start[1]) * dy) / max(1, dx * dx + dy * dy));
    const f = max(w * 2, h * 3.4);
    return (u * (f - start[2])) / (f - end[2] + u * (end[2] - start[2]));
  }
  return { draw, resize, pick, position };
};
