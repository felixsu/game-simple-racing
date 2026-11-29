/**
 * Theme-aware Interactive Live Brain Inspector (`23 -> 16 -> 8 -> 2` MLP diagram + exact neuron math)
 * and Separable CMA-ES pipeline renderer, styled with the `machine-learning-examples` token palette
 * (`--surface-0/1`, `--border`, `--pos`, `--neg`, `--c0..--c4`).
 */

import { FEATURE_METADATA } from '/engine/ai/features.js';
import { LAYER_SIZES, inspectPolicyForward } from '/engine/ai/mlp.js';

const GROUP_TOKEN = Object.freeze({
  Kinematics: '--c0',
  'Curb Alignment': '--c2',
  'Wall Rays': '--c3',
  Lookahead: '--c4',
});

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function fmtSigned(val, digits = 3) {
  const num = Number(val) || 0;
  const sign = num >= 0 ? '+' : '';
  return `${sign}${num.toFixed(digits)}`;
}

export class AiTheoryInspector {
  constructor({
    netCanvas,
    cmaCanvas,
    featureListEl,
    formulaTitleEl,
    formulaBodyEl,
    longNeedleEl,
    longValueEl,
    longDecisionEl,
    steerNeedleEl,
    steerValueEl,
    steerDecisionEl,
    freezeBtn,
    brainLabelEl,
  }) {
    this.netCanvas = netCanvas;
    this.netCtx = netCanvas.getContext('2d');
    this.cmaCanvas = cmaCanvas;
    this.cmaCtx = cmaCanvas ? cmaCanvas.getContext('2d') : null;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);

    this.featureListEl = featureListEl;
    this.formulaTitleEl = formulaTitleEl;
    this.formulaBodyEl = formulaBodyEl;
    this.longNeedleEl = longNeedleEl;
    this.longValueEl = longValueEl;
    this.longDecisionEl = longDecisionEl;
    this.steerNeedleEl = steerNeedleEl;
    this.steerValueEl = steerValueEl;
    this.steerDecisionEl = steerDecisionEl;
    this.freezeBtn = freezeBtn;
    this.brainLabelEl = brainLabelEl;

    this.frozen = false;
    this.selectedNode = { layer: 3, index: 0 };
    this.nodeHitBoxes = [];
    this.lastTrace = null;
    this.featureRowRefs = [];

    this._buildFeatureReadoutRows();
    this._bindEvents();
  }

  _buildFeatureReadoutRows() {
    this.featureListEl.replaceChildren();
    this.featureRowRefs = [];

    for (const meta of FEATURE_METADATA) {
      const row = document.createElement('div');
      row.className = 'live-feat-row';
      row.setAttribute('title', `${meta.description} · ${meta.formula}`);

      const idxSpan = document.createElement('span');
      idxSpan.className = 'feat-idx mono';
      idxSpan.textContent = `x[${String(meta.index).padStart(2, '0')}]`;

      const nameSpan = document.createElement('span');
      nameSpan.className = 'feat-code mono';
      const tokenName = GROUP_TOKEN[meta.group] || '--text-primary';
      nameSpan.style.setProperty('--group-color', `var(${tokenName})`);
      nameSpan.textContent = meta.code;

      const track = document.createElement('div');
      track.className = 'feat-bar-track';
      const fill = document.createElement('div');
      fill.className = 'feat-bar-fill';
      track.appendChild(fill);

      const valSpan = document.createElement('span');
      valSpan.className = 'feat-val mono';
      valSpan.textContent = '+0.00';

      row.appendChild(idxSpan);
      row.appendChild(nameSpan);
      row.appendChild(track);
      row.appendChild(valSpan);
      this.featureListEl.appendChild(row);

      this.featureRowRefs.push({ meta, fill, valSpan });
    }
  }

  _bindEvents() {
    if (this.freezeBtn) {
      this.freezeBtn.addEventListener('click', () => {
        this.frozen = !this.frozen;
        this.freezeBtn.setAttribute('aria-pressed', String(this.frozen));
        this.freezeBtn.textContent = this.frozen ? 'Resume Live' : 'Freeze Frame';
      });
    }

    this.netCanvas.addEventListener('click', (e) => {
      const hit = this._hitTestNode(e);
      if (hit && hit.layer >= 1) {
        this.selectedNode = { layer: hit.layer, index: hit.index };
        this.redrawTheme();
      }
    });

    this.netCanvas.addEventListener('pointermove', (e) => {
      const hit = this._hitTestNode(e);
      this.netCanvas.style.cursor = hit && hit.layer >= 1 ? 'pointer' : 'default';
    });
  }

  _hitTestNode(event) {
    if (!this.nodeHitBoxes.length) return null;
    const rect = this.netCanvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    const x = ((event.clientX - rect.left) / rect.width) * this._netW;
    const y = ((event.clientY - rect.top) / rect.height) * this._netH;

    for (const node of this.nodeHitBoxes) {
      if (Math.hypot(x - node.x, y - node.y) <= node.r + 5) {
        return node;
      }
    }
    return null;
  }

  _palette() {
    return {
      bg: cssVar('--surface-0', '#f6f5f2'),
      surface: cssVar('--surface-1', '#fcfcfb'),
      border: cssVar('--border', '#dddcd6'),
      textPrimary: cssVar('--text-primary', '#0b0b0b'),
      textSecondary: cssVar('--text-secondary', '#52514e'),
      textMuted: cssVar('--text-muted', '#7c7b76'),
      pos: cssVar('--pos', '#2a78d6'),
      neg: cssVar('--neg', '#e34948'),
      good: cssVar('--good', '#0a7d0a'),
      c0: cssVar('--c0', '#2a78d6'),
      c1: cssVar('--c1', '#eb6834'),
      c2: cssVar('--c2', '#1baf7a'),
      c3: cssVar('--c3', '#eda100'),
      c4: cssVar('--c4', '#e87ba4'),
    };
  }

  redrawTheme() {
    this.renderCmaDiagram();
    if (this.lastTrace) {
      this._renderNetworkDiagram(this.lastTrace);
      this._renderSelectedNeuronMath(this.lastTrace);
    }
  }

  updateLive(weights, features, brainDescription = '') {
    if (this.brainLabelEl && brainDescription) {
      this.brainLabelEl.textContent = brainDescription;
    }
    if (this.frozen && this.lastTrace) {
      return;
    }

    const trace = inspectPolicyForward(weights, features);
    this.lastTrace = trace;

    this._updateFeatureBars(trace.features);
    this._updateOutputGauges(trace.controls);
    this._renderNetworkDiagram(trace);
    this._renderSelectedNeuronMath(trace);
  }

  _updateFeatureBars(features) {
    for (let i = 0; i < this.featureRowRefs.length; i++) {
      const { fill, valSpan } = this.featureRowRefs[i];
      const v = Math.max(-1, Math.min(1, features[i]));
      valSpan.textContent = fmtSigned(v, 2);

      const magPct = Math.round(Math.abs(v) * 50);
      const leftPct = v >= 0 ? 50 : 50 - magPct;
      fill.style.setProperty('--bar-left', `${leftPct}%`);
      fill.style.setProperty('--bar-width', `${magPct}%`);
      fill.classList.toggle('is-neg', v < -0.005);
    }
  }

  _updateOutputGauges(controls) {
    const longPct = Math.max(0, Math.min(100, ((controls.rawLong + 1) / 2) * 100));
    const steerPct = Math.max(0, Math.min(100, ((controls.rawSteer + 1) / 2) * 100));

    this.longNeedleEl.style.setProperty('--needle-pos', `${longPct.toFixed(1)}%`);
    this.longValueEl.textContent = `rawLong = ${fmtSigned(controls.rawLong, 3)}`;
    if (controls.brake) {
      this.longDecisionEl.textContent = 'BRAKE (< −0.20)';
      this.longDecisionEl.className = 'tag bad';
    } else if (controls.accelerate) {
      this.longDecisionEl.textContent = 'ACCELERATE (> +0.10)';
      this.longDecisionEl.className = 'tag ok';
    } else {
      this.longDecisionEl.textContent = 'COAST ([−0.20, +0.10])';
      this.longDecisionEl.className = 'badge planned';
    }

    this.steerNeedleEl.style.setProperty('--needle-pos', `${steerPct.toFixed(1)}%`);
    this.steerValueEl.textContent = `rawSteer = ${fmtSigned(controls.rawSteer, 3)}`;
    if (controls.turnLeft) {
      this.steerDecisionEl.textContent = 'TURN LEFT (< −0.12)';
      this.steerDecisionEl.className = 'tag info';
    } else if (controls.turnRight) {
      this.steerDecisionEl.textContent = 'TURN RIGHT (> +0.12)';
      this.steerDecisionEl.className = 'tag info';
    } else {
      this.steerDecisionEl.textContent = 'STRAIGHT ([−0.12, +0.12])';
      this.steerDecisionEl.className = 'badge planned';
    }
  }

  _renderNetworkDiagram(trace) {
    const rect = this.netCanvas.getBoundingClientRect();
    const W = Math.max(360, Math.round(rect.width || 620));
    const H = Math.max(290, Math.round(rect.height || 330));
    this._netW = W;
    this._netH = H;

    const targetW = Math.round(W * this.dpr);
    const targetH = Math.round(H * this.dpr);
    if (this.netCanvas.width !== targetW || this.netCanvas.height !== targetH) {
      this.netCanvas.width = targetW;
      this.netCanvas.height = targetH;
    }

    const pal = this._palette();
    const ctx = this.netCtx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);

    const colX = [64, Math.round(W * 0.37), Math.round(W * 0.67), W - 76];
    const topPad = 32;
    const botPad = 16;
    const usableH = H - topPad - botPad;

    const buildColCoords = (count, layerIdx, r) => {
      const arr = new Array(count);
      for (let i = 0; i < count; i++) {
        const y = count === 1 ? topPad + usableH / 2 : topPad + (i / (count - 1)) * usableH;
        arr[i] = { x: colX[layerIdx], y, r, layer: layerIdx, index: i };
      }
      return arr;
    };

    const c0 = buildColCoords(LAYER_SIZES[0], 0, 4.5);
    const c1 = buildColCoords(LAYER_SIZES[1], 1, 6.5);
    const c2 = buildColCoords(LAYER_SIZES[2], 2, 8.5);
    const c3 = buildColCoords(LAYER_SIZES[3], 3, 13);

    this.nodeHitBoxes = [...c0, ...c1, ...c2, ...c3];

    ctx.fillStyle = pal.textMuted;
    ctx.font = '600 11px system-ui, -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('23 inputs', colX[0], 17);
    ctx.fillText('16 hidden (tanh)', colX[1], 17);
    ctx.fillText('8 hidden (tanh)', colX[2], 17);
    ctx.fillText('2 outputs', colX[3], 17);

    const sel = this.selectedNode;

    const drawLayerEdges = (fromNodes, toNodes, weightRows, destLayerIdx) => {
      ctx.save();
      ctx.lineCap = 'round';
      for (let j = 0; j < toNodes.length; j++) {
        const dst = toNodes[j];
        const rowW = weightRows[j];
        const isSelectedDest = sel.layer === destLayerIdx && sel.index === j;

        for (let i = 0; i < fromNodes.length; i++) {
          const w = rowW[i];
          const absW = Math.abs(w);
          if (!isSelectedDest && absW < 0.08) continue;

          const src = fromNodes[i];
          const norm = Math.min(1, absW / 1.1);
          ctx.globalAlpha = isSelectedDest ? 0.28 + norm * 0.68 : 0.05 + norm * 0.22;
          ctx.strokeStyle = w >= 0 ? pal.pos : pal.neg;
          ctx.lineWidth = isSelectedDest ? 0.9 + norm * 2.5 : 0.5 + norm * 1.1;

          ctx.beginPath();
          ctx.moveTo(src.x, src.y);
          ctx.lineTo(dst.x, dst.y);
          ctx.stroke();
        }
      }
      ctx.restore();
    };

    drawLayerEdges(c0, c1, trace.hidden1.weights, 1);
    drawLayerEdges(c1, c2, trace.hidden2.weights, 2);
    drawLayerEdges(c2, c3, trace.output.weights, 3);

    const drawNodeCircle = (node, activation, strokeColor, labelText = null, alignLeft = false) => {
      const isSelected = sel.layer === node.layer && sel.index === node.index;
      const act = Math.max(-1, Math.min(1, activation));

      ctx.save();
      ctx.beginPath();
      ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
      ctx.fillStyle = pal.surface;
      ctx.fill();

      if (Math.abs(act) > 0.02) {
        ctx.globalAlpha = 0.14 + Math.abs(act) * 0.68;
        ctx.fillStyle = act >= 0 ? pal.pos : pal.neg;
        ctx.fill();
      }
      ctx.restore();

      ctx.beginPath();
      ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
      ctx.lineWidth = isSelected ? 2.6 : 1.3;
      ctx.strokeStyle = isSelected ? pal.c3 : strokeColor;
      ctx.stroke();

      if (labelText) {
        ctx.fillStyle = isSelected ? pal.textPrimary : pal.textSecondary;
        ctx.font = isSelected
          ? '700 10px ui-monospace, SFMono-Regular, Menlo, monospace'
          : '10px ui-monospace, SFMono-Regular, Menlo, monospace';
        ctx.textAlign = alignLeft ? 'right' : 'left';
        ctx.fillText(labelText, alignLeft ? node.x - node.r - 5 : node.x + node.r + 5, node.y + 3);
      }
    };

    const groupColorMap = {
      Kinematics: pal.c0,
      'Curb Alignment': pal.c2,
      'Wall Rays': pal.c3,
      Lookahead: pal.c4,
    };

    for (let i = 0; i < c0.length; i++) {
      const meta = FEATURE_METADATA[i];
      drawNodeCircle(c0[i], trace.features[i], groupColorMap[meta.group] || pal.border, i % 2 === 0 ? meta.code : null, true);
    }

    for (let j = 0; j < c1.length; j++) {
      drawNodeCircle(c1[j], trace.hidden1.a[j], pal.textMuted);
    }

    for (let j = 0; j < c2.length; j++) {
      drawNodeCircle(c2[j], trace.hidden2.a[j], pal.textSecondary, `h2[${j}]`, false);
    }

    drawNodeCircle(c3[0], trace.output.a[0], pal.good, `long (${fmtSigned(trace.output.a[0], 2)})`, false);
    drawNodeCircle(c3[1], trace.output.a[1], pal.pos, `steer (${fmtSigned(trace.output.a[1], 2)})`, false);
  }

  _renderSelectedNeuronMath(trace) {
    const { layer, index } = this.selectedNode;
    let title = '';
    let rowW;
    let incomingSignals;
    let incomingNames;
    let bias = 0;
    let z = 0;
    let act = 0;

    if (layer === 1) {
      title = `1 · Hidden neuron h1[${index}] (23 incoming weights + bias)`;
      rowW = trace.hidden1.weights[index];
      incomingSignals = trace.features;
      incomingNames = FEATURE_METADATA.map((m) => `x[${m.index}] (${m.code})`);
      bias = trace.hidden1.biases[index];
      z = trace.hidden1.z[index];
      act = trace.hidden1.a[index];
    } else if (layer === 2) {
      title = `2 · Hidden neuron h2[${index}] (16 incoming weights + bias)`;
      rowW = trace.hidden2.weights[index];
      incomingSignals = trace.hidden1.a;
      incomingNames = Array.from({ length: LAYER_SIZES[1] }, (_, i) => `h1[${i}]`);
      bias = trace.hidden2.biases[index];
      z = trace.hidden2.z[index];
      act = trace.hidden2.a[index];
    } else {
      const outName = index === 0 ? 'Longitudinal Drive (Throttle / Brake)' : 'Steering Axis (Left / Right)';
      title = `3 · Output neuron out[${index}] · ${outName}`;
      rowW = trace.output.weights[index];
      incomingSignals = trace.hidden2.a;
      incomingNames = Array.from({ length: LAYER_SIZES[2] }, (_, i) => `h2[${i}]`);
      bias = trace.output.biases[index];
      z = trace.output.z[index];
      act = trace.output.a[index];
    }

    this.formulaTitleEl.textContent = title;
    this.formulaBodyEl.replaceChildren();

    const terms = [];
    for (let i = 0; i < rowW.length; i++) {
      const prod = rowW[i] * incomingSignals[i];
      terms.push({
        name: incomingNames[i],
        w: rowW[i],
        sig: incomingSignals[i],
        prod,
      });
    }
    terms.sort((a, b) => Math.abs(b.prod) - Math.abs(a.prod) || Math.abs(b.w) - Math.abs(a.w));

    const summaryLine = document.createElement('div');
    summaryLine.className = 'math-summary-line mono';
    summaryLine.textContent = `z = Σ(wᵢ × inᵢ) + b = ${fmtSigned(z - bias, 3)} + (${fmtSigned(bias, 3)}) = ${fmtSigned(z, 3)}  →  tanh(z) = ${fmtSigned(act, 3)}`;
    this.formulaBodyEl.appendChild(summaryLine);

    const topCount = Math.min(6, terms.length);
    const list = document.createElement('div');
    list.className = 'math-term-grid mono';
    for (let k = 0; k < topCount; k++) {
      const t = terms[k];
      const item = document.createElement('div');
      item.className = 'math-term-row';

      const lhs = document.createElement('span');
      lhs.className = 'term-name';
      lhs.textContent = t.name;

      const rhs = document.createElement('span');
      rhs.className = t.prod >= 0 ? 'term-pos' : 'term-neg';
      rhs.textContent = `${fmtSigned(t.w, 2)} × ${fmtSigned(t.sig, 2)} = ${fmtSigned(t.prod, 3)}`;

      item.appendChild(lhs);
      item.appendChild(rhs);
      list.appendChild(item);
    }
    this.formulaBodyEl.appendChild(list);
  }

  renderCmaDiagram() {
    if (!this.cmaCanvas || !this.cmaCtx) return;
    const rect = this.cmaCanvas.getBoundingClientRect();
    const W = Math.max(520, Math.round(rect.width || 860));
    const H = 158;
    const targetW = Math.round(W * this.dpr);
    const targetH = Math.round(H * this.dpr);
    if (this.cmaCanvas.width !== targetW || this.cmaCanvas.height !== targetH) {
      this.cmaCanvas.width = targetW;
      this.cmaCanvas.height = targetH;
    }

    const pal = this._palette();
    const ctx = this.cmaCtx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.fillStyle = pal.bg;
    ctx.fillRect(0, 0, W, H);

    const stages = [
      {
        step: '1 · Sample 48 Brains',
        sub1: 'θₖ = μ + σ · (d ⊙ εₖ)',
        sub2: 'Champion + mirrored ±ε pairs',
        accent: pal.c0,
      },
      {
        step: '2 · Deterministic Race',
        sub1: '60 Hz physics · 8-pt hitbox',
        sub2: 'Measure progress % & ms',
        accent: pal.c1,
      },
      {
        step: '3 · Lexicographic Rank',
        sub1: 'Solved (< ms) ≻ Crashed (> %)',
        sub2: 'Keep top μ solved elites only',
        accent: pal.c3,
      },
      {
        step: '4 · Shift μ & Adapt σ',
        sub1: 'μ ← Σ wᵢ θ₍ᵢ₎  (log-rank)',
        sub2: 'Cool σ to polish apexes',
        accent: pal.good,
      },
    ];

    const gap = 16;
    const padX = 14;
    const boxW = (W - padX * 2 - gap * 3) / 4;
    const boxH = 110;
    const boxY = 20;

    for (let i = 0; i < stages.length; i++) {
      const s = stages[i];
      const bx = padX + i * (boxW + gap);

      ctx.fillStyle = pal.surface;
      ctx.strokeStyle = s.accent;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(bx, boxY, boxW, boxH, 8);
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = s.accent;
      ctx.font = '700 12px system-ui, -apple-system, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillText(s.step, bx + 11, boxY + 25);

      ctx.fillStyle = pal.textPrimary;
      ctx.font = '600 11px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillText(s.sub1, bx + 11, boxY + 54);

      ctx.fillStyle = pal.textSecondary;
      ctx.font = '11.5px system-ui, -apple-system, sans-serif';
      ctx.fillText(s.sub2, bx + 11, boxY + 80);

      if (i < stages.length - 1) {
        const ax1 = bx + boxW + 2;
        const ax2 = bx + boxW + gap - 2;
        const ay = boxY + boxH / 2;
        ctx.strokeStyle = pal.textMuted;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(ax1, ay);
        ctx.lineTo(ax2, ay);
        ctx.lineTo(ax2 - 4, ay - 3.5);
        ctx.moveTo(ax2, ay);
        ctx.lineTo(ax2 - 4, ay + 3.5);
        ctx.stroke();
      }
    }

    ctx.save();
    ctx.strokeStyle = pal.good;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1.3;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padX + 3 * (boxW + gap) + boxW * 0.5, boxY + boxH);
    ctx.lineTo(padX + 3 * (boxW + gap) + boxW * 0.5, H - 8);
    ctx.lineTo(padX + boxW * 0.5, H - 8);
    ctx.lineTo(padX + boxW * 0.5, boxY + boxH + 1);
    ctx.stroke();
    ctx.restore();
  }
}
