/**
 * Theme-aware High-DPI Canvas Iteration Convergence Chart.
 * Reads live CSS design tokens (`--surface-0`, `--border`, `--text-muted`, `--c0`, `--c3`, `--good`, `--bad`)
 * so Light (warm paper) and Dark (warm charcoal) modes match `LineChart.tsx` in `machine-learning-examples`.
 */

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

export class IterationChart {
  constructor(canvas, { onSelectIteration } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.onSelectIteration = onSelectIteration || null;

    this.history = [];
    this.selectedIteration = null;
    this.hoverIteration = null;
    this.pointCoords = [];

    this._bindEvents();
  }

  _bindEvents() {
    this.canvas.addEventListener('pointermove', (e) => {
      const hit = this._hitTest(e);
      const nextHover = hit ? hit.iteration : null;
      if (nextHover !== this.hoverIteration) {
        this.hoverIteration = nextHover;
        this.canvas.style.cursor = hit ? 'pointer' : 'default';
        this.render();
      }
    });

    this.canvas.addEventListener('pointerleave', () => {
      if (this.hoverIteration !== null) {
        this.hoverIteration = null;
        this.canvas.style.cursor = 'default';
        this.render();
      }
    });

    this.canvas.addEventListener('click', (e) => {
      const hit = this._hitTest(e);
      if (hit && this.onSelectIteration) {
        this.onSelectIteration(hit.iteration);
      }
    });
  }

  _hitTest(event) {
    if (!this.pointCoords.length) return null;
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = ((event.clientX - rect.left) / rect.width) * this._logicalWidth;
    const y = ((event.clientY - rect.top) / rect.height) * this._logicalHeight;

    let best = null;
    let bestDist = 22;
    for (const pt of this.pointCoords) {
      const dx = Math.abs(pt.x - x);
      const dy = Math.abs(pt.y - y);
      const dist = dx + dy * 0.35;
      if (dx <= 16 && dist < bestDist) {
        bestDist = dist;
        best = pt;
      }
    }
    return best;
  }

  setHistory(history, selectedIteration = null) {
    this.history = Array.isArray(history) ? history : [];
    this.selectedIteration = selectedIteration;
    this.render();
  }

  setSelectedIteration(iteration) {
    this.selectedIteration = iteration;
    this.render();
  }

  _palette() {
    return {
      bg: cssVar('--surface-0', '#f6f5f2'),
      surface: cssVar('--surface-1', '#fcfcfb'),
      border: cssVar('--border', '#dddcd6'),
      textPrimary: cssVar('--text-primary', '#0b0b0b'),
      textSecondary: cssVar('--text-secondary', '#52514e'),
      textMuted: cssVar('--text-muted', '#7c7b76'),
      accent: cssVar('--c0', '#2a78d6'),
      gold: cssVar('--c3', '#eda100'),
      good: cssVar('--good', '#0a7d0a'),
      bad: cssVar('--bad', '#c03030'),
    };
  }

  render() {
    const rect = this.canvas.getBoundingClientRect();
    const W = Math.max(320, Math.round(rect.width || 560));
    const H = Math.max(180, Math.round(rect.height || 225));
    this._logicalWidth = W;
    this._logicalHeight = H;

    const targetW = Math.round(W * this.dpr);
    const targetH = Math.round(H * this.dpr);
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }

    const pal = this._palette();
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);

    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);

    const padLeft = 54;
    const padRight = 16;
    const padTop = 28;
    const padBottom = 30;
    const plotW = W - padLeft - padRight;
    const plotH = H - padTop - padBottom;

    this.pointCoords = [];

    if (this.history.length === 0) {
      this._drawGrid(ctx, pal, padLeft, padTop, plotW, plotH, 4);
      ctx.fillStyle = pal.textSecondary;
      ctx.font = '600 13px system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(
        'Press "Train AI" or "+1 Iteration" to record per-iteration progress',
        padLeft + plotW / 2,
        padTop + plotH / 2 - 4
      );
      ctx.fillStyle = pal.textMuted;
      ctx.font = '12px system-ui, -apple-system, sans-serif';
      ctx.fillText(
        'Click any iteration dot or history row to replay its policy on the circuit',
        padLeft + plotW / 2,
        padTop + plotH / 2 + 16
      );
      return;
    }

    const solvedItems = this.history.filter((h) => h.solved && h.bestTimeMs !== null);
    if (solvedItems.length === 0) {
      this._renderProgressMode(ctx, pal, padLeft, padTop, plotW, plotH);
    } else {
      this._renderLapTimeMode(ctx, pal, padLeft, padTop, plotW, plotH, solvedItems);
    }

    this._renderHeaderOverlay(ctx, pal, W);
  }

  _drawGrid(ctx, pal, x, y, w, h, rows) {
    ctx.save();
    ctx.strokeStyle = pal.border;
    ctx.lineWidth = 1;
    ctx.setLineDash([2, 4]);
    for (let r = 0; r <= rows; r++) {
      const gy = y + (r / rows) * h;
      ctx.beginPath();
      ctx.moveTo(x, gy);
      ctx.lineTo(x + w, gy);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.beginPath();
    ctx.moveTo(x, y + h);
    ctx.lineTo(x + w, y + h);
    ctx.stroke();
    ctx.restore();
  }

  _xForIndex(idx, total, padLeft, plotW) {
    if (total <= 1) return padLeft + plotW * 0.5;
    return padLeft + (idx / (total - 1)) * plotW;
  }

  _renderProgressMode(ctx, pal, padLeft, padTop, plotW, plotH) {
    this._drawGrid(ctx, pal, padLeft, padTop, plotW, plotH, 4);

    ctx.fillStyle = pal.textMuted;
    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    for (let r = 0; r <= 4; r++) {
      const pct = 100 - r * 25;
      const gy = padTop + (r / 4) * plotH;
      ctx.fillText(`${pct}%`, padLeft - 7, gy + 3.5);
    }

    const n = this.history.length;

    if (n > 1) {
      ctx.save();
      ctx.strokeStyle = pal.textMuted;
      ctx.globalAlpha = 0.5;
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (let i = 0; i < n; i++) {
        const px = this._xForIndex(i, n, padLeft, plotW);
        const py = padTop + (1 - this.history[i].medianProgressPct / 100) * plotH;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();
    }

    ctx.save();
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const item = this.history[i];
      const px = this._xForIndex(i, n, padLeft, plotW);
      const py = padTop + (1 - item.bestProgressPct / 100) * plotH;
      this.pointCoords.push({ iteration: item.iteration, x: px, y: py, summary: item });
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    this._drawPointsAndXAxis(ctx, pal, padLeft, padTop, plotW, plotH);
  }

  _renderLapTimeMode(ctx, pal, padLeft, padTop, plotW, plotH, solvedItems) {
    const hasUnsolved = this.history.some((h) => !h.solved);
    const crashBandH = hasUnsolved ? 22 : 0;
    const timeTop = padTop + crashBandH;
    const timeH = plotH - crashBandH;

    let minMs = Infinity;
    let maxMs = -Infinity;
    for (const s of solvedItems) {
      if (s.bestTimeMs < minMs) minMs = s.bestTimeMs;
      if (s.bestTimeMs > maxMs) maxMs = s.bestTimeMs;
      if (s.medianTimeMs !== null && s.medianTimeMs > maxMs) {
        maxMs = Math.min(s.bestTimeMs * 1.35, s.medianTimeMs);
      }
    }

    const span = Math.max(400, maxMs - minMs);
    const yMaxMs = maxMs + span * 0.14;
    const yMinMs = Math.max(500, minMs - span * 0.14);

    if (hasUnsolved) {
      ctx.save();
      ctx.fillStyle = pal.bad;
      ctx.globalAlpha = 0.08;
      ctx.fillRect(padLeft, padTop, plotW, crashBandH - 3);
      ctx.restore();

      ctx.fillStyle = pal.bad;
      ctx.font = '600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.textAlign = 'right';
      ctx.fillText('crash', padLeft - 7, padTop + 12);
    }

    this._drawGrid(ctx, pal, padLeft, timeTop, plotW, timeH, 4);

    ctx.fillStyle = pal.textMuted;
    ctx.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.textAlign = 'right';
    for (let r = 0; r <= 4; r++) {
      const msVal = yMaxMs - (r / 4) * (yMaxMs - yMinMs);
      const gy = timeTop + (r / 4) * timeH;
      ctx.fillText(`${(msVal / 1000).toFixed(2)}s`, padLeft - 7, gy + 3.5);
    }

    const n = this.history.length;
    const yForTime = (ms) => {
      const t = (yMaxMs - ms) / Math.max(1, yMaxMs - yMinMs);
      return timeTop + Math.max(0, Math.min(1, t)) * timeH;
    };

    ctx.save();
    ctx.strokeStyle = pal.textMuted;
    ctx.globalAlpha = 0.5;
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 4]);
    let startedMedian = false;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const item = this.history[i];
      if (item.medianTimeMs !== null) {
        const px = this._xForIndex(i, n, padLeft, plotW);
        const py = yForTime(Math.min(yMaxMs, item.medianTimeMs));
        if (!startedMedian) {
          ctx.moveTo(px, py);
          startedMedian = true;
        } else {
          ctx.lineTo(px, py);
        }
      }
    }
    if (startedMedian) ctx.stroke();
    ctx.restore();

    ctx.save();
    ctx.strokeStyle = pal.accent;
    ctx.lineWidth = 2.1;
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const item = this.history[i];
      const px = this._xForIndex(i, n, padLeft, plotW);
      const py =
        item.solved && item.bestTimeMs !== null
          ? yForTime(item.bestTimeMs)
          : padTop + (1 - item.bestProgressPct / 100) * (crashBandH - 6) + 3;
      this.pointCoords.push({ iteration: item.iteration, x: px, y: py, summary: item });
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.restore();

    this._drawPointsAndXAxis(ctx, pal, padLeft, padTop, plotW, plotH);
  }

  _drawPointsAndXAxis(ctx, pal, padLeft, padTop, plotW, plotH) {
    const n = this.pointCoords.length;

    ctx.fillStyle = pal.textMuted;
    ctx.font = '11px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    const maxLabels = Math.min(n, 8);
    const step = Math.max(1, Math.ceil((n - 1) / Math.max(1, maxLabels - 1)));
    for (let i = 0; i < n; i += step) {
      const pt = this.pointCoords[i];
      ctx.fillText(`#${pt.iteration}`, pt.x, padTop + plotH + 18);
    }
    if (n > 1 && (n - 1) % step !== 0) {
      const lastPt = this.pointCoords[n - 1];
      ctx.fillText(`#${lastPt.iteration}`, lastPt.x, padTop + plotH + 18);
    }

    for (const pt of this.pointCoords) {
      const s = pt.summary;
      const isSelected = pt.iteration === this.selectedIteration;
      const isHover = pt.iteration === this.hoverIteration;

      if (isSelected || isHover) {
        ctx.save();
        ctx.strokeStyle = isSelected ? pal.textPrimary : pal.border;
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(pt.x, padTop);
        ctx.lineTo(pt.x, padTop + plotH);
        ctx.stroke();
        ctx.restore();
      }

      let fill = pal.accent;
      let radius = n > 36 ? 2.8 : 3.6;
      if (!s.solved) {
        fill = pal.bad;
      } else if (s.isNewRecord) {
        fill = pal.gold;
        radius += 0.9;
      }

      if (isSelected || isHover) {
        radius += 2.0;
      }

      ctx.beginPath();
      ctx.fillStyle = fill;
      ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
      ctx.fill();

      if (isSelected) {
        ctx.strokeStyle = pal.textPrimary;
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
    }
  }

  _renderHeaderOverlay(ctx, pal, W) {
    const activeIter =
      this.hoverIteration ??
      this.selectedIteration ??
      this.history[this.history.length - 1]?.iteration;
    const pt = this.pointCoords.find((p) => p.iteration === activeIter);

    ctx.fillStyle = pal.textMuted;
    ctx.font = '11.5px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'left';
    ctx.fillText('iteration', 12, 17);

    if (pt) {
      const s = pt.summary;
      const metricText =
        s.solved && s.bestTimeMs !== null
          ? `${(s.bestTimeMs / 1000).toFixed(3)}s`
          : `crash ${s.bestProgressPct.toFixed(1)}%`;
      const solvedText = `${s.solvedCount}/${s.populationSize} solved`;
      ctx.textAlign = 'right';
      ctx.fillStyle = s.solved ? pal.good : pal.bad;
      ctx.font = '600 11.5px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillText(`iter #${s.iteration}: ${metricText} · ${solvedText}`, W - 12, 17);
    }
  }
}
