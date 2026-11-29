/**
 * Browser game loop, top-of-page accessible Tablist, Auto/Light/Dark theme controller,
 * Manual Drive + AI Training Lab + How It Works orchestration, and synchronized mini-track view.
 * Uses strictly safe DOM updates (`textContent` / `createElement` / `replaceChildren` — zero `innerHTML`).
 */

import { OBSERVATION_DIM, extractPolicyFeatures } from '/engine/ai/features.js';
import { createInitialMeanWeights, deserializeWeights, selectControls } from '/engine/ai/mlp.js';
import { SeparableCmaTrainer } from '/engine/ai/trainer.js';
import { FIXED_DT, RACE_MODES, RaceSimulation } from '/engine/simulation.js';
import { TRACK_PRESETS } from '/engine/tracks.js';
import { IterationChart } from './ai-chart.js';
import { AiTheoryInspector } from './ai-theory.js';
import { InputController } from './input.js';
import { RaceRenderer } from './renderer.js';

const THEME_STORAGE_KEY = 'ml-history-theme';
const NEXT_THEME = Object.freeze({ system: 'light', light: 'dark', dark: 'system' });
const THEME_LABELS = Object.freeze({ system: '◐ Auto', light: '☀ Light', dark: '☾ Dark' });

function formatSeconds(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) {
    return '--';
  }
  const sec = Math.max(0, ms) / 1000;
  return `${sec.toFixed(3).padStart(6, '0')}s`;
}

async function yieldToMainThread() {
  if ('scheduler' in window && typeof window.scheduler?.yield === 'function') {
    await window.scheduler.yield();
  } else {
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

// Topbar tabs & theme elements
const tabManualBtn = document.getElementById('tab-manual');
const tabAiBtn = document.getElementById('tab-ai');
const tabTheoryBtn = document.getElementById('tab-theory');
const allTabs = [tabManualBtn, tabAiBtn, tabTheoryBtn];
const themeToggleBtn = document.getElementById('theme-toggle-btn');

// Tab panels & contextual workspace panels
const panelWorkspace = document.getElementById('panel-workspace');
const panelTheory = document.getElementById('panel-theory');
const manualControlsPanel = document.getElementById('manual-controls-panel');
const aiControlsPanel = document.getElementById('ai-controls-panel');
const aiAnalyticsDeck = document.getElementById('ai-analytics-deck');
const aiInlineKpis = document.getElementById('ai-inline-kpis');

// Canvases & stage elements
const canvas = document.getElementById('race-canvas');
const theoryMiniCanvas = document.getElementById('theory-mini-canvas');
const trackSelect = document.getElementById('track-select');
const modeSelect = document.getElementById('mode-select');
const sensorsCheck = document.getElementById('sensors-check');
const resetBtn = document.getElementById('reset-btn');
const statusBadge = document.getElementById('status-badge');
const stageSummaryText = document.getElementById('stage-summary-text');
const launchBanner = document.getElementById('launch-banner');
const aiStageBadge = document.getElementById('ai-stage-badge');
const trackHint = document.getElementById('track-hint');
const srStatus = document.getElementById('sr-status');

// Telemetry strip
const hudLapTime = document.getElementById('hud-lap-time');
const hudTotalTime = document.getElementById('hud-total-time');
const hudBestLabel = document.getElementById('hud-best-label');
const hudBestTime = document.getElementById('hud-best-time');
const hudSpeed = document.getElementById('hud-speed');
const hudProgress = document.getElementById('hud-progress');
const hudTraction = document.getElementById('hud-traction');

// AI Lab controls & analytics
const aiTrainBtn = document.getElementById('ai-train-btn');
const aiStepBtn = document.getElementById('ai-step-btn');
const aiSpeedSelect = document.getElementById('ai-speed-select');
const aiLineCheck = document.getElementById('ai-line-check');
const aiReplayBestBtn = document.getElementById('ai-replay-best-btn');
const aiResetBtn = document.getElementById('ai-reset-btn');
const aiOpenTheoryBtn = document.getElementById('ai-open-theory-btn');
const theoryQuickTrainBtn = document.getElementById('theory-quick-train-btn');

const aiKpiIter = document.getElementById('ai-kpi-iter');
const aiKpiChampion = document.getElementById('ai-kpi-champion');
const aiKpiDelta = document.getElementById('ai-kpi-delta');
const aiKpiSolved = document.getElementById('ai-kpi-solved');
const aiIterTbody = document.getElementById('ai-iter-tbody');
const aiChartCanvas = document.getElementById('ai-progress-chart');

// Modal dialog
const resultDialog = document.getElementById('result-dialog');
const resultBadge = document.getElementById('result-badge');
const resultTitle = document.getElementById('result-title');
const resultSubtitle = document.getElementById('result-subtitle');
const statPrimaryLabel = document.getElementById('stat-primary-label');
const statPrimaryValue = document.getElementById('stat-primary-value');
const statBestValue = document.getElementById('stat-best-value');
const statProgressValue = document.getElementById('stat-progress-value');

const padElements = new Map();
for (const pad of document.querySelectorAll('[data-control]')) {
  const name = pad.getAttribute('data-control');
  if (name) padElements.set(name, pad);
}

let driverMode = 'manual'; // 'manual' | 'ai' | 'theory'
let showSensors = false;
let showRacingLine = true;
let waitingForLaunch = true;
let resultShownForRun = false;

// Strictly allowlist-validated initial URL options
const initialParams = new URLSearchParams(window.location.search);
const paramTrack = initialParams.get('track');
if (paramTrack && Object.hasOwn(TRACK_PRESETS, paramTrack)) {
  trackSelect.value = paramTrack;
}
const paramMode = initialParams.get('mode');
if (paramMode && Object.hasOwn(RACE_MODES, paramMode)) {
  modeSelect.value = paramMode;
}
if (initialParams.get('sensors') === '1') {
  showSensors = true;
  sensorsCheck.checked = true;
}

const personalBestsMs = new Map();

const sim = new RaceSimulation({
  trackId: trackSelect.value,
  mode: modeSelect.value,
  computeSensors: true,
});

const renderer = new RaceRenderer(canvas);
const miniRenderer = new RaceRenderer(theoryMiniCanvas);

// AI Lab state per `${trackId}:${mode}`
const aiSessionsByKey = new Map();
let trainer = null;
let liveSwarmSession = null;
let aiTrainingActive = false;
let stopAfterCurrentIter = false;
let aiReplayWeights = null;
let aiReplaySummary = null;
let aiReplayPauseTicks = 0;
let theoryQuickTrainRemaining = 0;
const untrainedDemoWeights = createInitialMeanWeights();
const aiFeatureScratch = new Float64Array(OBSERVATION_DIM);

const chart = new IterationChart(aiChartCanvas, {
  onSelectIteration: (iterNum) => {
    replaySpecificIteration(iterNum);
  },
});

const theoryInspector = new AiTheoryInspector({
  netCanvas: document.getElementById('ai-network-canvas'),
  cmaCanvas: document.getElementById('ai-cma-diagram'),
  featureListEl: document.getElementById('theory-feature-list'),
  formulaTitleEl: document.getElementById('theory-formula-title'),
  formulaBodyEl: document.getElementById('theory-formula-body'),
  longNeedleEl: document.getElementById('theory-long-needle'),
  longValueEl: document.getElementById('theory-long-val'),
  longDecisionEl: document.getElementById('theory-long-decision'),
  steerNeedleEl: document.getElementById('theory-steer-needle'),
  steerValueEl: document.getElementById('theory-steer-val'),
  steerDecisionEl: document.getElementById('theory-steer-decision'),
  freezeBtn: document.getElementById('theory-freeze-btn'),
  brainLabelEl: document.getElementById('theory-brain-label'),
});

// ---- Theme Controller (matching `machine-learning-examples` + `<meta name="color-scheme">`) ----
function readThemeSetting() {
  try {
    const v = localStorage.getItem(THEME_STORAGE_KEY);
    if (v === 'light' || v === 'dark' || v === 'system') return v;
  } catch {}
  return 'system';
}

let themeSetting = readThemeSetting();

function applyThemeSetting(nextSetting, persist = true) {
  themeSetting = nextSetting;
  const root = document.documentElement;
  const meta = document.querySelector('meta[name="color-scheme"]');

  if (themeSetting === 'system') {
    delete root.dataset.theme;
    if (meta) meta.content = 'light dark';
    if (persist) {
      try {
        localStorage.removeItem(THEME_STORAGE_KEY);
      } catch {}
    }
  } else {
    root.dataset.theme = themeSetting;
    if (meta) meta.content = themeSetting;
    if (persist) {
      try {
        localStorage.setItem(THEME_STORAGE_KEY, themeSetting);
      } catch {}
    }
  }

  themeToggleBtn.textContent = THEME_LABELS[themeSetting];
  requestAnimationFrame(() => {
    if (driverMode === 'ai') chart.render();
    if (driverMode === 'theory') theoryInspector.redrawTheme();
  });
}

applyThemeSetting(themeSetting, false);

themeToggleBtn.addEventListener('click', () => {
  applyThemeSetting(NEXT_THEME[themeSetting], true);
});

window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
  if (themeSetting === 'system') {
    if (driverMode === 'ai') chart.render();
    if (driverMode === 'theory') theoryInspector.redrawTheme();
  }
});

window.addEventListener('storage', (e) => {
  if (e.key === THEME_STORAGE_KEY) {
    const next = e.newValue === 'light' || e.newValue === 'dark' ? e.newValue : 'system';
    applyThemeSetting(next, false);
  }
});

window.addEventListener('resize', () => {
  if (driverMode === 'ai') {
    chart.render();
  } else if (driverMode === 'theory') {
    theoryInspector.redrawTheme();
  }
});

// ---- Turbo Web Worker ----
let aiWorker = null;
let fallbackTurboLoopId = 0;

function initAiWorker() {
  if (typeof Worker === 'undefined') return;
  try {
    aiWorker = new Worker('/js/ai-worker.js', { type: 'module' });
    aiWorker.addEventListener('message', (event) => {
      const msg = event.data;
      if (!msg || typeof msg.type !== 'string') return;
      if (msg.type === 'iteration' && msg.summary) {
        if (msg.checkpoint && trainer) {
          trainer.importCheckpoint(msg.checkpoint);
        }
        handleCompletedIteration(msg.summary, { fromTurbo: true });
      }
    });
    aiWorker.addEventListener('error', () => {
      aiWorker = null;
    });
  } catch {
    aiWorker = null;
  }
}
initAiWorker();

function recordKey() {
  return `${trackSelect.value}:${modeSelect.value}`;
}

function getOrCreateTrainerForCurrentSelection() {
  const key = recordKey();
  if (!aiSessionsByKey.has(key)) {
    aiSessionsByKey.set(
      key,
      new SeparableCmaTrainer({
        trackId: trackSelect.value,
        mode: modeSelect.value,
        populationSize: 48,
      })
    );
  }
  return aiSessionsByKey.get(key);
}

function syncPadHighlights(controls) {
  for (const [name, el] of padElements.entries()) {
    el.classList.toggle('is-active', Boolean(controls && controls[name]));
  }
}

function pauseAiTraining() {
  aiTrainingActive = false;
  stopAfterCurrentIter = false;
  theoryQuickTrainRemaining = 0;
  if (theoryQuickTrainBtn) {
    theoryQuickTrainBtn.disabled = false;
    theoryQuickTrainBtn.textContent =
      trainer && trainer.history.length > 0 ? 'Train +15 More Iters' : 'Quick-Train 15 Iters';
  }
  fallbackTurboLoopId += 1;
  if (aiWorker) {
    aiWorker.postMessage({ type: 'pause' });
  }
  updateAiControlsUi();
}

function startReplayFromSummary(summary) {
  if (!summary || !summary.bestWeights) return;
  liveSwarmSession = null;
  aiReplaySummary = summary;
  aiReplayWeights = deserializeWeights(summary.bestWeights);
  aiReplayPauseTicks = 0;

  sim.reset({
    trackId: trackSelect.value,
    mode: modeSelect.value,
    computeSensors: true,
  });
  renderer.resetDynamicEffects(sim.track);
  miniRenderer.resetDynamicEffects(sim.track);
  chart.setSelectedIteration(summary.iteration);
  highlightSelectedTableRow(summary.iteration);
  updateAiStageBadge();
}

function replaySpecificIteration(iterationNumber) {
  if (!trainer) return;
  const found = trainer.history.find((item) => item.iteration === iterationNumber);
  if (!found) return;
  pauseAiTraining();
  startReplayFromSummary(found);
  srStatus.textContent = `Replaying Iteration #${found.iteration} on ${sim.track.name}.`;
}

function replayChampion() {
  if (!trainer || trainer.history.length === 0) return;
  let champSummary = trainer.history[trainer.history.length - 1];
  for (let i = trainer.history.length - 1; i >= 0; i--) {
    if (trainer.history[i].isNewRecord) {
      champSummary = trainer.history[i];
      break;
    }
  }
  pauseAiTraining();
  startReplayFromSummary(champSummary);
  srStatus.textContent = `Watching Champion AI from Iteration #${champSummary.iteration}.`;
}

function handleCompletedIteration(summary, { fromTurbo = false } = {}) {
  liveSwarmSession = null;

  if (summary.solved) {
    const key = recordKey();
    const candidateMs =
      modeSelect.value === 'endless' ? summary.bestLapMs : summary.solveTimeMs;
    const prevBest = personalBestsMs.get(key) ?? null;
    if (candidateMs !== null && (prevBest === null || candidateMs < prevBest)) {
      personalBestsMs.set(key, candidateMs);
    }
  }

  if (driverMode === 'theory' && theoryQuickTrainRemaining > 0) {
    theoryQuickTrainRemaining -= 1;
    if (theoryQuickTrainBtn) {
      theoryQuickTrainBtn.textContent =
        theoryQuickTrainRemaining > 0
          ? `Training (${15 - theoryQuickTrainRemaining}/15)…`
          : 'Train +15 More Iters';
    }
    if (!aiReplaySummary || summary.isNewRecord) {
      startReplayFromSummary(summary);
    }
    if (theoryQuickTrainRemaining <= 0) {
      pauseAiTraining();
      replayChampion();
    }
  } else if (fromTurbo) {
    if (!aiReplaySummary || summary.isNewRecord) {
      aiReplaySummary = summary;
      aiReplayWeights = deserializeWeights(summary.bestWeights);
      sim.reset({
        trackId: trackSelect.value,
        mode: modeSelect.value,
        computeSensors: true,
      });
      renderer.resetDynamicEffects(sim.track);
      miniRenderer.resetDynamicEffects(sim.track);
    }
  } else if (stopAfterCurrentIter || !aiTrainingActive) {
    aiTrainingActive = false;
    stopAfterCurrentIter = false;
    startReplayFromSummary(summary);
  } else if (aiSpeedSelect.value !== 'turbo') {
    liveSwarmSession = trainer.createLiveSession();
    renderer.resetDynamicEffects(sim.track);
  }

  refreshAiAnalyticsUi(aiReplaySummary ? aiReplaySummary.iteration : summary.iteration);
  updateAiControlsUi();
  updateAiStageBadge();
}

async function runFallbackMainThreadTurbo(loopId, singleStep = false) {
  const { evaluateCandidate } = await import('/engine/ai/trainer.js');
  while ((aiTrainingActive || singleStep) && loopId === fallbackTurboLoopId && trainer) {
    const cohort = trainer.sampleCohort();
    const maxTicks = trainer._computeCurrentMaxTicks();
    const evaluations = new Array(cohort.length);
    let deadline = performance.now() + 45;

    for (let i = 0; i < cohort.length; i++) {
      if (loopId !== fallbackTurboLoopId) return;
      evaluations[i] = evaluateCandidate(cohort[i].weights, {
        trackId: trainer.trackId,
        mode: trainer.mode,
        maxTicks,
        recordTrajectory: false,
        simInstance: trainer.reusableSim,
      });
      if (performance.now() >= deadline) {
        await yieldToMainThread();
        deadline = performance.now() + 45;
      }
    }

    if (loopId !== fallbackTurboLoopId) return;
    const summary = trainer.commitCohort(cohort, evaluations);
    handleCompletedIteration(summary, { fromTurbo: !singleStep });

    if (singleStep) break;
    await yieldToMainThread();
  }
}

function startAiTraining({ singleIteration = false } = {}) {
  trainer = getOrCreateTrainerForCurrentSelection();
  const speedMode = aiSpeedSelect.value;

  stopAfterCurrentIter = Boolean(singleIteration);
  aiTrainingActive = true;
  aiReplayWeights = null;
  aiReplaySummary = null;

  if (speedMode === 'turbo') {
    liveSwarmSession = null;
    if (trainer.history.length > 0) {
      const latest = trainer.history[trainer.history.length - 1];
      aiReplaySummary = latest;
      aiReplayWeights = deserializeWeights(latest.bestWeights);
      sim.reset({ trackId: trackSelect.value, mode: modeSelect.value, computeSensors: true });
      renderer.resetDynamicEffects(sim.track);
    }
    if (aiWorker) {
      aiWorker.postMessage({
        type: 'syncCheckpoint',
        checkpoint: trainer.exportCheckpoint(),
      });
      aiWorker.postMessage({ type: singleIteration ? 'stepOne' : 'start' });
    } else {
      fallbackTurboLoopId += 1;
      runFallbackMainThreadTurbo(fallbackTurboLoopId, singleIteration);
    }
  } else {
    if (aiWorker) aiWorker.postMessage({ type: 'pause' });
    fallbackTurboLoopId += 1;
    if (!liveSwarmSession) {
      liveSwarmSession = trainer.createLiveSession();
      renderer.resetDynamicEffects(sim.track);
    }
  }

  updateAiControlsUi();
  updateAiStageBadge();
}

function resetAiModelForCurrentTrack() {
  pauseAiTraining();
  liveSwarmSession = null;
  aiReplayWeights = null;
  aiReplaySummary = null;

  trainer = getOrCreateTrainerForCurrentSelection();
  const randomFreshSeed = (Date.now() ^ Math.floor(Math.random() * 0xffffffff)) >>> 0;
  trainer.reset({
    trackId: trackSelect.value,
    mode: modeSelect.value,
    populationSize: 48,
    seed: randomFreshSeed,
  });

  if (aiWorker) {
    aiWorker.postMessage({
      type: 'syncCheckpoint',
      checkpoint: trainer.exportCheckpoint(),
    });
  }

  sim.reset({
    trackId: trackSelect.value,
    mode: modeSelect.value,
    computeSensors: true,
  });
  renderer.resetDynamicEffects(sim.track);
  miniRenderer.resetDynamicEffects(sim.track);
  syncPadHighlights(null);
  refreshAiAnalyticsUi(null);
  updateAiControlsUi();
  updateAiStageBadge();
  updateHud(sim.getState());
  srStatus.textContent = `AI model reset to Iteration 0 on ${sim.track.name}.`;
}

function updateAiControlsUi() {
  const hasHistory = Boolean(trainer && trainer.history.length > 0);

  if (aiTrainingActive && !stopAfterCurrentIter) {
    aiTrainBtn.textContent = '⏸ Pause Training';
    aiTrainBtn.className = 'btn amber';
  } else {
    aiTrainBtn.textContent = hasHistory ? '▶ Resume Training' : '▶ Train AI';
    aiTrainBtn.className = 'btn primary';
  }

  aiStepBtn.disabled = aiTrainingActive && stopAfterCurrentIter;
  aiReplayBestBtn.disabled = !hasHistory;
}

function updateAiStageBadge() {
  if (driverMode !== 'ai') {
    aiStageBadge.classList.add('is-hidden');
    return;
  }

  aiStageBadge.classList.remove('is-hidden');
  const nextIter = trainer ? trainer.iteration + 1 : 1;

  if (aiTrainingActive && aiSpeedSelect.value === 'turbo') {
    const label = `Turbo training · Iter #${trainer ? trainer.iteration : 0} (showcasing latest best)`;
    aiStageBadge.textContent = label;
    stageSummaryText.textContent = label;
  } else if (liveSwarmSession) {
    const snap = liveSwarmSession.getSnapshot({ computeLeaderSensors: false });
    const label = `Training Iter #${nextIter} · ${snap.activeCount}/${snap.populationSize} cars active (${aiSpeedSelect.value.toUpperCase()})`;
    aiStageBadge.textContent = label;
    stageSummaryText.textContent = label;
  } else if (aiReplaySummary) {
    const metric = aiReplaySummary.solved
      ? formatSeconds(aiReplaySummary.bestTimeMs)
      : `crash @ ${aiReplaySummary.bestProgressPct.toFixed(1)}%`;
    const label = `Replaying Iter #${aiReplaySummary.iteration} best car (${metric})`;
    aiStageBadge.textContent = label;
    stageSummaryText.textContent = label;
  } else {
    aiStageBadge.textContent = 'Untrained AI (Iter #0) — click "Train AI" to start';
    stageSummaryText.textContent = 'Untrained policy ready. Start training to evolve racing lines.';
  }
}

function formatRowDelta(s) {
  if (s.iteration === 1) return { text: 'baseline', cls: '' };
  if (s.solved && s.firstSolvedIteration === s.iteration) {
    return { text: '1st solve ★', cls: 'up' };
  }
  if (s.deltaTimeMs !== null) {
    if (s.deltaTimeMs < -0.5) {
      return { text: `▼ ${(s.deltaTimeMs / 1000).toFixed(3)}s`, cls: 'up' };
    }
    return { text: '·', cls: '' };
  }
  if (s.deltaProgressPct !== null) {
    if (s.deltaProgressPct > 0.05) {
      return { text: `▲ +${s.deltaProgressPct.toFixed(1)}%`, cls: 'up' };
    }
    return { text: '·', cls: '' };
  }
  return { text: '·', cls: '' };
}

function highlightSelectedTableRow(iterationNumber) {
  for (const row of aiIterTbody.querySelectorAll('tr[data-iter]')) {
    const rowIter = Number.parseInt(row.getAttribute('data-iter') || '0', 10);
    row.classList.toggle('is-selected', rowIter === iterationNumber);
  }
}

function refreshAiAnalyticsUi(selectedIteration = null) {
  if (!trainer) return;
  const history = trainer.history;
  const latest = history.length > 0 ? history[history.length - 1] : null;

  aiKpiIter.textContent = `#${trainer.iteration}`;

  if (!latest) {
    aiKpiChampion.textContent = '--';
    aiKpiDelta.textContent = '--';
    aiKpiDelta.className = 'mono';
    aiKpiSolved.textContent = `0/${trainer.populationSize} (0%)`;
  } else {
    if (latest.allTimeBestTimeMs !== null) {
      aiKpiChampion.textContent = formatSeconds(latest.allTimeBestTimeMs);
      if (latest.firstSolvedTimeMs !== null) {
        const savedMs = Math.max(0, latest.firstSolvedTimeMs - latest.allTimeBestTimeMs);
        aiKpiDelta.textContent =
          savedMs > 0.5
            ? `−${(savedMs / 1000).toFixed(3)}s vs #${latest.firstSolvedIteration}`
            : `solved @ #${latest.firstSolvedIteration}`;
        aiKpiDelta.className = 'mono up';
      }
    } else {
      aiKpiChampion.textContent = `${latest.bestProgressPct.toFixed(1)}%`;
      const baseProg = history[0].bestProgressPct;
      const gain = Math.max(0, latest.bestProgressPct - baseProg);
      aiKpiDelta.textContent = `+${gain.toFixed(1)}% vs #1`;
      aiKpiDelta.className = gain > 0 ? 'mono up' : 'mono';
    }

    const pctSolved = Math.round((latest.solvedCount / latest.populationSize) * 100);
    aiKpiSolved.textContent = `${latest.solvedCount}/${latest.populationSize} (${pctSolved}%)`;
  }

  const activeSel =
    selectedIteration ?? (aiReplaySummary ? aiReplaySummary.iteration : latest?.iteration ?? null);
  chart.setHistory(history, activeSel);

  aiIterTbody.replaceChildren();
  if (history.length === 0) {
    const tr = document.createElement('tr');
    const th = document.createElement('th');
    th.setAttribute('scope', 'row');
    th.textContent = '--';
    const td = document.createElement('td');
    td.setAttribute('colspan', '6');
    td.className = 'muted-cell';
    td.textContent = 'No iterations run yet. Click "Train AI" or "+1 Iteration" to begin.';
    tr.appendChild(th);
    tr.appendChild(td);
    aiIterTbody.appendChild(tr);
    return;
  }

  for (let i = history.length - 1; i >= 0; i--) {
    const s = history[i];
    const tr = document.createElement('tr');
    tr.setAttribute('data-iter', String(s.iteration));
    if (s.iteration === activeSel) {
      tr.classList.add('is-selected');
    }

    const thIter = document.createElement('th');
    thIter.setAttribute('scope', 'row');
    thIter.textContent = `#${s.iteration}`;

    const tdOutcome = document.createElement('td');
    if (s.solved && s.isNewRecord) {
      tdOutcome.className = 'record-star';
      tdOutcome.textContent = 'best ★';
    } else if (s.solved) {
      tdOutcome.className = 'up';
      tdOutcome.textContent = 'solved';
    } else {
      tdOutcome.className = 'down';
      tdOutcome.textContent = s.bestOutcome;
    }

    const tdMetric = document.createElement('td');
    tdMetric.className = 'num';
    tdMetric.textContent = s.solved
      ? formatSeconds(s.bestTimeMs)
      : `${s.bestProgressPct.toFixed(1)}%`;

    const tdDelta = document.createElement('td');
    const deltaInfo = formatRowDelta(s);
    tdDelta.className = `num ${deltaInfo.cls}`.trim();
    tdDelta.textContent = deltaInfo.text;

    const tdSolved = document.createElement('td');
    tdSolved.className = 'num';
    tdSolved.textContent = `${s.solvedCount}/${s.populationSize}`;

    const tdSpeed = document.createElement('td');
    tdSpeed.className = 'num';
    tdSpeed.textContent = `${s.avgSpeedKmh.toFixed(0)} km/h`;

    const tdAction = document.createElement('td');
    tdAction.className = 'num';
    const watchBtn = document.createElement('button');
    watchBtn.type = 'button';
    watchBtn.className = 'btn-replay-row';
    watchBtn.textContent = 'Watch';
    watchBtn.setAttribute('aria-label', `Watch Iteration ${s.iteration} replay`);
    watchBtn.addEventListener('click', () => {
      replaySpecificIteration(s.iteration);
    });
    tdAction.appendChild(watchBtn);

    tr.appendChild(thIter);
    tr.appendChild(tdOutcome);
    tr.appendChild(tdMetric);
    tr.appendChild(tdDelta);
    tr.appendChild(tdSolved);
    tr.appendChild(tdSpeed);
    tr.appendChild(tdAction);

    aiIterTbody.appendChild(tr);
  }
}

// ---- Top-of-Page Tab Switching & Accessible Tablist ----
function setDriverMode(nextMode, { focusTab = false } = {}) {
  if (nextMode !== 'manual' && nextMode !== 'ai' && nextMode !== 'theory') return;
  if (resultDialog.open) {
    resultDialog.close();
  }

  if (nextMode !== 'ai') {
    pauseAiTraining();
    liveSwarmSession = null;
  }

  driverMode = nextMode;
  const isManual = driverMode === 'manual';
  const isAi = driverMode === 'ai';
  const isTheory = driverMode === 'theory';

  for (const tab of allTabs) {
    const selected = tab.getAttribute('data-tab') === driverMode;
    tab.setAttribute('aria-selected', String(selected));
    tab.setAttribute('tabindex', selected ? '0' : '-1');
    if (selected) {
      tab.scrollIntoView({ block: 'nearest', inline: 'nearest' });
      if (focusTab) tab.focus();
    }
  }

  panelWorkspace.hidden = isTheory;
  panelTheory.hidden = !isTheory;
  if (!isTheory) {
    panelWorkspace.setAttribute('aria-labelledby', isManual ? 'tab-manual' : 'tab-ai');
  }

  manualControlsPanel.hidden = !isManual;
  aiControlsPanel.hidden = !isAi;
  aiAnalyticsDeck.hidden = !isAi;
  aiInlineKpis.hidden = !isAi;

  hudBestLabel.textContent =
    modeSelect.value === 'endless' ? 'Best flying lap' : 'Best solve / lap';

  if (isAi) {
    waitingForLaunch = false;
    launchBanner.classList.add('is-hidden');
    trainer = getOrCreateTrainerForCurrentSelection();
    if (trainer.history.length > 0) {
      replayChampion();
    } else {
      aiReplaySummary = null;
      aiReplayWeights = null;
      sim.reset({ trackId: trackSelect.value, mode: modeSelect.value, computeSensors: true });
      renderer.resetDynamicEffects(sim.track);
    }
    refreshAiAnalyticsUi();
    updateAiControlsUi();
    updateAiStageBadge();
    requestAnimationFrame(() => chart.render());
  } else if (isTheory) {
    waitingForLaunch = false;
    trainer = getOrCreateTrainerForCurrentSelection();
    if (trainer.history.length > 0) {
      replayChampion();
    } else {
      aiReplaySummary = null;
      aiReplayWeights = untrainedDemoWeights;
      sim.reset({ trackId: trackSelect.value, mode: modeSelect.value, computeSensors: true });
      miniRenderer.resetDynamicEffects(sim.track);
    }
    if (theoryQuickTrainBtn) {
      theoryQuickTrainBtn.textContent =
        trainer.history.length > 0 ? 'Train +15 More Iters' : 'Quick-Train 15 Iters';
    }
    requestAnimationFrame(() => {
      theoryInspector.renderCmaDiagram();
      extractPolicyFeatures(sim, aiFeatureScratch);
      theoryInspector.updateLive(
        aiReplayWeights || untrainedDemoWeights,
        aiFeatureScratch,
        aiReplaySummary
          ? `Brain: Iter #${aiReplaySummary.iteration} (${aiReplaySummary.solved ? formatSeconds(aiReplaySummary.bestTimeMs) : 'unsolved'})`
          : 'Brain: Untrained (Iter #0)'
      );
    });
  } else {
    aiStageBadge.classList.add('is-hidden');
    resetManualRace();
  }
}

for (let idx = 0; idx < allTabs.length; idx++) {
  const tab = allTabs[idx];
  tab.addEventListener('click', () => {
    setDriverMode(tab.getAttribute('data-tab'));
  });

  tab.addEventListener('keydown', (e) => {
    let targetIdx = null;
    if (e.key === 'ArrowRight') targetIdx = (idx + 1) % allTabs.length;
    else if (e.key === 'ArrowLeft') targetIdx = (idx - 1 + allTabs.length) % allTabs.length;
    else if (e.key === 'Home') targetIdx = 0;
    else if (e.key === 'End') targetIdx = allTabs.length - 1;

    if (targetIdx !== null) {
      e.preventDefault();
      setDriverMode(allTabs[targetIdx].getAttribute('data-tab'), { focusTab: true });
    }
  });
}

function resetManualRace() {
  if (resultDialog.open) {
    resultDialog.close();
  }
  sim.reset({
    trackId: trackSelect.value,
    mode: modeSelect.value,
    computeSensors: true,
  });
  waitingForLaunch = true;
  resultShownForRun = false;
  renderer.resetDynamicEffects(sim.track);
  syncPadHighlights(null);

  const preset = TRACK_PRESETS[sim.track.id];
  if (preset) {
    trackHint.textContent = `${preset.name}: ${preset.description}`;
  }
  stageSummaryText.textContent = `Ready on ${sim.track.name} — press W or ↑ to launch.`;
  srStatus.textContent = `Ready on ${sim.track.name}.`;
  updateHud(sim.getState());
}

function handleRestartAction() {
  if (driverMode === 'ai' || driverMode === 'theory') {
    if (aiReplaySummary) {
      startReplayFromSummary(aiReplaySummary);
    } else if (trainer && trainer.history.length > 0) {
      replayChampion();
    } else {
      aiReplayWeights = driverMode === 'theory' ? untrainedDemoWeights : null;
      sim.reset({ trackId: trackSelect.value, mode: modeSelect.value, computeSensors: true });
      renderer.resetDynamicEffects(sim.track);
      miniRenderer.resetDynamicEffects(sim.track);
    }
  } else {
    resetManualRace();
  }
}

function toggleSensors() {
  showSensors = !showSensors;
  sensorsCheck.checked = showSensors;
}

const input = new InputController({
  onReset: handleRestartAction,
  onToggleSensors: toggleSensors,
});
input.attach(document, window);

if (aiOpenTheoryBtn) {
  aiOpenTheoryBtn.addEventListener('click', () => {
    setDriverMode('theory', { focusTab: true });
  });
}

if (theoryQuickTrainBtn) {
  theoryQuickTrainBtn.addEventListener('click', () => {
    trainer = getOrCreateTrainerForCurrentSelection();
    theoryQuickTrainRemaining = 15;
    aiTrainingActive = true;
    stopAfterCurrentIter = false;
    theoryQuickTrainBtn.disabled = true;
    theoryQuickTrainBtn.textContent = 'Training (0/15)…';

    if (aiWorker) {
      aiWorker.postMessage({
        type: 'syncCheckpoint',
        checkpoint: trainer.exportCheckpoint(),
      });
      aiWorker.postMessage({ type: 'start' });
    } else {
      fallbackTurboLoopId += 1;
      runFallbackMainThreadTurbo(fallbackTurboLoopId, false);
    }
  });
}

trackSelect.addEventListener('change', () => {
  trackSelect.blur();
  const preset = TRACK_PRESETS[trackSelect.value];
  if (preset) {
    trackHint.textContent = `${preset.name}: ${preset.description}`;
  }
  if (driverMode === 'ai' || driverMode === 'theory') {
    pauseAiTraining();
    liveSwarmSession = null;
    trainer = getOrCreateTrainerForCurrentSelection();
    if (trainer.history.length > 0) {
      replayChampion();
    } else {
      aiReplaySummary = null;
      aiReplayWeights = driverMode === 'theory' ? untrainedDemoWeights : null;
      sim.reset({ trackId: trackSelect.value, mode: modeSelect.value, computeSensors: true });
      renderer.resetDynamicEffects(sim.track);
      miniRenderer.resetDynamicEffects(sim.track);
    }
    refreshAiAnalyticsUi();
    updateAiControlsUi();
    updateAiStageBadge();
  } else {
    resetManualRace();
  }
});

modeSelect.addEventListener('change', () => {
  modeSelect.blur();
  hudBestLabel.textContent =
    modeSelect.value === 'endless' ? 'Best flying lap' : 'Best solve / lap';
  if (driverMode === 'ai' || driverMode === 'theory') {
    pauseAiTraining();
    liveSwarmSession = null;
    trainer = getOrCreateTrainerForCurrentSelection();
    if (trainer.history.length > 0) {
      replayChampion();
    } else {
      aiReplaySummary = null;
      aiReplayWeights = driverMode === 'theory' ? untrainedDemoWeights : null;
      sim.reset({ trackId: trackSelect.value, mode: modeSelect.value, computeSensors: true });
      renderer.resetDynamicEffects(sim.track);
      miniRenderer.resetDynamicEffects(sim.track);
    }
    refreshAiAnalyticsUi();
    updateAiControlsUi();
    updateAiStageBadge();
  } else {
    resetManualRace();
  }
});

sensorsCheck.addEventListener('change', () => {
  showSensors = sensorsCheck.checked;
});

resetBtn.addEventListener('click', () => {
  handleRestartAction();
  resetBtn.blur();
});

aiTrainBtn.addEventListener('click', () => {
  if (aiTrainingActive && !stopAfterCurrentIter) {
    pauseAiTraining();
    if (trainer && trainer.history.length > 0) {
      replayChampion();
    }
  } else {
    startAiTraining({ singleIteration: false });
  }
  aiTrainBtn.blur();
});

aiStepBtn.addEventListener('click', () => {
  startAiTraining({ singleIteration: true });
  aiStepBtn.blur();
});

aiSpeedSelect.addEventListener('change', () => {
  aiSpeedSelect.blur();
  if (aiTrainingActive) {
    const wasSingle = stopAfterCurrentIter;
    liveSwarmSession = null;
    if (aiWorker) aiWorker.postMessage({ type: 'pause' });
    fallbackTurboLoopId += 1;
    startAiTraining({ singleIteration: wasSingle });
  } else {
    updateAiStageBadge();
  }
});

aiLineCheck.addEventListener('change', () => {
  showRacingLine = aiLineCheck.checked;
});

aiReplayBestBtn.addEventListener('click', () => {
  replayChampion();
  aiReplayBestBtn.blur();
});

aiResetBtn.addEventListener('click', () => {
  resetAiModelForCurrentTrack();
  aiResetBtn.blur();
});

resultDialog.addEventListener('close', () => {
  const action = resultDialog.returnValue;
  resultDialog.returnValue = '';
  if (action === 'retry') {
    resetManualRace();
  }
});

function updateBestRecordFromState(state) {
  const key = recordKey();
  const prevBest = personalBestsMs.get(key) ?? null;

  let candidate = null;
  if (state.mode === 'endless') {
    candidate = state.bestLapMs;
  } else if (state.status === 'finished') {
    candidate = state.solveTimeMs;
  }

  if (candidate !== null && (prevBest === null || candidate < prevBest)) {
    personalBestsMs.set(key, candidate);
    return true;
  }
  return false;
}

function showRunOutcomeDialog(state, isNewRecord) {
  resultShownForRun = true;
  const best = personalBestsMs.get(recordKey()) ?? null;

  if (state.status === 'finished') {
    resultBadge.textContent = isNewRecord ? 'NEW RECORD ★' : 'SOLVED';
    resultBadge.className = 'tag ok';
    resultTitle.textContent = 'Circuit Solved!';
    resultSubtitle.textContent =
      state.targetLaps === 1
        ? `Completed 1 clean lap around ${sim.track.name}.`
        : `Completed all ${state.targetLaps} laps cleanly around ${sim.track.name}.`;
    statPrimaryLabel.textContent = 'Solve Time';
    statPrimaryValue.textContent = formatSeconds(state.solveTimeMs);
    statBestValue.textContent = formatSeconds(best);
    statProgressValue.textContent = '100%';
    srStatus.textContent = `Circuit solved in ${formatSeconds(state.solveTimeMs)}.`;
  } else if (state.status === 'crashed') {
    resultBadge.textContent = 'CRASHED';
    resultBadge.className = 'tag bad';
    resultTitle.textContent = 'Crashed Into Circuit Wall';
    resultSubtitle.textContent =
      'Keep all four wheels inside the curbs — brake before sharp corners to hold your line.';
    statPrimaryLabel.textContent = state.mode === 'endless' ? 'Completed Laps' : 'Run Duration';
    statPrimaryValue.textContent =
      state.mode === 'endless'
        ? `${state.completedLaps} ${state.completedLaps === 1 ? 'lap' : 'laps'}`
        : formatSeconds(state.elapsedMs);
    statBestValue.textContent = formatSeconds(best);
    const pct = Number.isFinite(state.targetLaps)
      ? Math.min(100, Math.max(0, (state.maxProgress / state.targetLaps) * 100)).toFixed(1)
      : (Math.max(0, state.lapProgress) * 100).toFixed(1);
    statProgressValue.textContent = `${pct}%`;
    srStatus.textContent = `Game over. Crashed at ${pct}% progress.`;
  }

  if (!resultDialog.open && typeof resultDialog.showModal === 'function') {
    resultDialog.showModal();
  }
}

function updateHud(state) {
  if (driverMode === 'ai' || driverMode === 'theory') {
    if (aiTrainingActive) {
      statusBadge.textContent = `TRAIN #${trainer ? trainer.iteration + (liveSwarmSession ? 1 : 0) : 1}`;
      statusBadge.className = 'tag info';
    } else if (aiReplaySummary) {
      statusBadge.textContent = `ITER #${aiReplaySummary.iteration}`;
      statusBadge.className = aiReplaySummary.solved ? 'tag ok' : 'tag bad';
    } else {
      statusBadge.textContent = driverMode === 'theory' ? 'ITER #0' : 'AI READY';
      statusBadge.className = 'tag info';
    }
    launchBanner.classList.add('is-hidden');
  } else {
    if (waitingForLaunch && state.status === 'running') {
      statusBadge.textContent = 'READY';
      statusBadge.className = 'tag info';
    } else if (state.status === 'running') {
      statusBadge.textContent = 'RACING';
      statusBadge.className = 'tag ok';
      stageSummaryText.textContent = `Driving ${sim.track.name} — avoid inner and outer curbs.`;
    } else if (state.status === 'finished') {
      statusBadge.textContent = 'SOLVED';
      statusBadge.className = 'tag ok';
      stageSummaryText.textContent = `Solved ${sim.track.name} in ${formatSeconds(state.solveTimeMs)}.`;
    } else {
      statusBadge.textContent = 'CRASHED';
      statusBadge.className = 'tag bad';
      stageSummaryText.textContent = `Wall impact on ${sim.track.name} — press R to restart.`;
    }
    launchBanner.classList.toggle('is-hidden', !waitingForLaunch);
  }

  hudLapTime.textContent = formatSeconds(state.currentLapElapsedMs);
  hudTotalTime.textContent = formatSeconds(state.elapsedMs);

  const best = personalBestsMs.get(recordKey()) ?? null;
  hudBestTime.textContent = formatSeconds(best);

  const kmh = Math.round(state.car.speed * 0.6);
  hudSpeed.textContent = `${kmh} km/h`;

  const lapPct = Math.min(100, Math.max(0, Math.floor(state.lapProgress * 100)));
  if (Number.isFinite(state.targetLaps)) {
    const shownLap = Math.min(state.targetLaps, state.completedLaps + 1);
    hudProgress.textContent = `Lap ${shownLap}/${state.targetLaps} · ${lapPct}%`;
  } else {
    hudProgress.textContent = `Lap ${state.completedLaps + 1} · ${lapPct}%`;
  }

  if (state.status === 'crashed') {
    hudTraction.textContent = 'IMPACT';
    hudTraction.className = 'tel-val down';
  } else if (state.car.drifting) {
    hudTraction.textContent = 'DRIFT';
    hudTraction.className = 'tel-val record-star';
  } else {
    hudTraction.textContent = 'GRIP';
    hudTraction.className = 'tel-val up';
  }
}

let lastFrameTime = performance.now();
let accumulatorSec = 0;

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    lastFrameTime = performance.now();
    accumulatorSec = 0;
  }
});

function stepManualFrame(frameDelta) {
  const controls = input.getControls();
  if (waitingForLaunch && controls.accelerate) {
    waitingForLaunch = false;
    accumulatorSec = FIXED_DT;
  }

  if (!waitingForLaunch && sim.status === 'running') {
    accumulatorSec += frameDelta;
    while (accumulatorSec >= FIXED_DT && sim.status === 'running') {
      sim.step(controls);
      accumulatorSec -= FIXED_DT;
    }
  }

  const state = sim.getState();
  const isNewRecord = updateBestRecordFromState(state);
  updateHud(state);
  renderer.render(sim.track, state, { showSensors });

  if (state.status !== 'running' && !resultShownForRun) {
    showRunOutcomeDialog(state, isNewRecord);
  }
}

function stepAiFrame(frameDelta) {
  const latestSummary =
    trainer && trainer.history.length > 0 ? trainer.history[trainer.history.length - 1] : null;
  const activeSummary = aiReplaySummary || latestSummary;

  const racingLine = showRacingLine && activeSummary ? activeSummary.bestTrajectory : null;
  const prevRacingLine = showRacingLine && activeSummary ? activeSummary.prevBestTrajectory : null;

  if (liveSwarmSession) {
    const speedMultiplier = aiSpeedSelect.value === '4x' ? 4 : 1;
    accumulatorSec += frameDelta * speedMultiplier;

    let snap = null;
    let stepsThisFrame = 0;
    while (accumulatorSec >= FIXED_DT && !liveSwarmSession.done && stepsThisFrame < 12) {
      snap = liveSwarmSession.stepTick({ computeLeaderSensors: showSensors });
      accumulatorSec -= FIXED_DT;
      stepsThisFrame += 1;
    }
    if (!snap) {
      snap = liveSwarmSession.getSnapshot({ computeLeaderSensors: showSensors });
    }

    updateHud(snap.leaderState);
    updateAiStageBadge();
    renderer.render(sim.track, snap.leaderState, {
      showSensors,
      ghostCars: snap.ghostCars,
      racingLine,
      prevRacingLine,
    });

    if (snap.done) {
      accumulatorSec = 0;
      const summary = liveSwarmSession.finalize();
      handleCompletedIteration(summary, { fromTurbo: false });
    }
    return;
  }

  if (aiReplayWeights) {
    accumulatorSec += frameDelta;
    while (accumulatorSec >= FIXED_DT) {
      accumulatorSec -= FIXED_DT;
      if (sim.status === 'running') {
        extractPolicyFeatures(sim, aiFeatureScratch);
        const aiControls = selectControls(aiReplayWeights, aiFeatureScratch);
        sim.step(aiControls);

        if (sim.tickCount > 1300 && modeSelect.value === '1-lap') {
          aiReplayPauseTicks = 45;
          break;
        }
      } else {
        aiReplayPauseTicks += 1;
        if (aiReplayPauseTicks >= 54) {
          aiReplayPauseTicks = 0;
          sim.reset({
            trackId: trackSelect.value,
            mode: modeSelect.value,
            computeSensors: true,
          });
          renderer.resetDynamicEffects(sim.track);
          miniRenderer.resetDynamicEffects(sim.track);
        }
      }
    }

    const state = sim.getState();
    updateBestRecordFromState(state);
    updateHud(state);

    if (driverMode === 'theory') {
      miniRenderer.render(sim.track, state, {
        showSensors: true,
        racingLine,
        prevRacingLine,
      });
      extractPolicyFeatures(sim, aiFeatureScratch);
      const label = aiReplaySummary
        ? `Brain: Iter #${aiReplaySummary.iteration} (${aiReplaySummary.solved ? formatSeconds(aiReplaySummary.bestTimeMs) : `crash ${aiReplaySummary.bestProgressPct.toFixed(0)}%`})`
        : 'Brain: Untrained (Iter #0)';
      theoryInspector.updateLive(aiReplayWeights, aiFeatureScratch, label);
    } else {
      renderer.render(sim.track, state, {
        showSensors,
        racingLine,
        prevRacingLine,
      });
    }
    return;
  }

  const state = sim.getState();
  updateHud(state);
  renderer.render(sim.track, state, { showSensors });
}

function frame(now) {
  if (!document.hidden) {
    const frameDelta = Math.min(0.1, Math.max(0, (now - lastFrameTime) / 1000));
    lastFrameTime = now;

    if (driverMode === 'ai' || driverMode === 'theory') {
      stepAiFrame(frameDelta);
    } else {
      stepManualFrame(frameDelta);
    }
  }

  requestAnimationFrame(frame);
}

resetManualRace();
const paramTab = initialParams.get('tab');
if (paramTab === 'theory' || initialParams.get('theory') === '1') {
  setDriverMode('theory');
} else if (paramTab === 'ai' || initialParams.get('ai') === '1') {
  setDriverMode('ai');
}
requestAnimationFrame(frame);
