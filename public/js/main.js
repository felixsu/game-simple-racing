/**
 * Browser game loop, fixed-timestep orchestration, HUD updates, and native `<dialog>` handling.
 * Uses strictly safe DOM updates (`textContent` only — zero `innerHTML`).
 */

import { FIXED_DT, RACE_MODES, RaceSimulation } from '/engine/simulation.js';
import { TRACK_PRESETS } from '/engine/tracks.js';
import { InputController } from './input.js';
import { RaceRenderer } from './renderer.js';

function formatSeconds(ms) {
  if (ms === null || ms === undefined || !Number.isFinite(ms)) {
    return '--';
  }
  const sec = Math.max(0, ms) / 1000;
  return `${sec.toFixed(3).padStart(6, '0')}s`;
}

const canvas = document.getElementById('race-canvas');
const trackSelect = document.getElementById('track-select');
const modeSelect = document.getElementById('mode-select');
const sensorsBtn = document.getElementById('sensors-btn');
const resetBtn = document.getElementById('reset-btn');
const statusBadge = document.getElementById('status-badge');
const launchBanner = document.getElementById('launch-banner');
const trackHint = document.getElementById('track-hint');
const srStatus = document.getElementById('sr-status');

const hudLapTime = document.getElementById('hud-lap-time');
const hudTotalTime = document.getElementById('hud-total-time');
const hudBestTime = document.getElementById('hud-best-time');
const hudSpeed = document.getElementById('hud-speed');
const hudProgress = document.getElementById('hud-progress');
const hudTraction = document.getElementById('hud-traction');

const resultDialog = document.getElementById('result-dialog');
const resultBadge = document.getElementById('result-badge');
const resultTitle = document.getElementById('result-title');
const resultSubtitle = document.getElementById('result-subtitle');
const statPrimaryLabel = document.getElementById('stat-primary-label');
const statPrimaryValue = document.getElementById('stat-primary-value');
const statBestValue = document.getElementById('stat-best-value');
const statProgressValue = document.getElementById('stat-progress-value');

let showSensors = false;
let waitingForLaunch = true;
let resultShownForRun = false;

// Strictly allowlist-validated initial URL options (never echoes raw input to DOM)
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
  sensorsBtn.setAttribute('aria-pressed', 'true');
}

// Personal-best solve/lap records keyed by `${trackId}:${mode}` in memory
const personalBestsMs = new Map();

const sim = new RaceSimulation({
  trackId: trackSelect.value,
  mode: modeSelect.value,
  computeSensors: true,
});

const renderer = new RaceRenderer(canvas);

function recordKey() {
  return `${sim.track.id}:${sim.modeConfig.id}`;
}

function resetRace() {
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

  const preset = TRACK_PRESETS[sim.track.id];
  if (preset) {
    trackHint.textContent = `${preset.name}: ${preset.description}`;
  }
  srStatus.textContent = `Ready on ${sim.track.name}.`;
  updateHud(sim.getState());
}

function toggleSensors() {
  showSensors = !showSensors;
  sensorsBtn.setAttribute('aria-pressed', String(showSensors));
}

const input = new InputController({
  onReset: resetRace,
  onToggleSensors: toggleSensors,
});
input.attach(document, window);

trackSelect.addEventListener('change', () => {
  trackSelect.blur();
  resetRace();
});

modeSelect.addEventListener('change', () => {
  modeSelect.blur();
  resetRace();
});

sensorsBtn.addEventListener('click', () => {
  toggleSensors();
  sensorsBtn.blur();
});

resetBtn.addEventListener('click', () => {
  resetRace();
  resetBtn.blur();
});

resultDialog.addEventListener('close', () => {
  const action = resultDialog.returnValue;
  resultDialog.returnValue = '';
  if (action === 'retry') {
    resetRace();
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
    resultBadge.textContent = isNewRecord ? 'NEW RECORD!' : 'SOLVED';
    resultBadge.className = 'result-badge badge-win';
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
    resultBadge.textContent = 'GAME OVER';
    resultBadge.className = 'result-badge badge-crash';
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
  // Status badge
  if (waitingForLaunch && state.status === 'running') {
    statusBadge.textContent = 'READY';
    statusBadge.className = 'status-badge status-ready';
  } else if (state.status === 'running') {
    statusBadge.textContent = 'RACING';
    statusBadge.className = 'status-badge status-running';
  } else if (state.status === 'finished') {
    statusBadge.textContent = 'SOLVED';
    statusBadge.className = 'status-badge status-finished';
  } else {
    statusBadge.textContent = 'CRASHED';
    statusBadge.className = 'status-badge status-crashed';
  }

  launchBanner.classList.toggle('is-hidden', !waitingForLaunch);

  hudLapTime.textContent = formatSeconds(state.currentLapElapsedMs);
  hudTotalTime.textContent = formatSeconds(state.elapsedMs);

  const best = personalBestsMs.get(recordKey()) ?? null;
  hudBestTime.textContent = formatSeconds(best);

  // Display speed scaled cleanly to km/h (400 px/s => 240 km/h)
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
    hudTraction.className = 'metric-value traction-crash';
  } else if (state.car.drifting) {
    hudTraction.textContent = 'DRIFT';
    hudTraction.className = 'metric-value traction-drift';
  } else {
    hudTraction.textContent = 'GRIP';
    hudTraction.className = 'metric-value traction-grip';
  }
}

// Fixed-timestep 60 Hz accumulator loop with pause-when-hidden conservation
let lastFrameTime = performance.now();
let accumulatorSec = 0;

document.addEventListener('visibilitychange', () => {
  if (!document.hidden) {
    lastFrameTime = performance.now();
    accumulatorSec = 0;
  }
});

function frame(now) {
  if (!document.hidden) {
    const frameDelta = Math.min(0.1, Math.max(0, (now - lastFrameTime) / 1000));
    lastFrameTime = now;

    const controls = input.getControls();
    if (waitingForLaunch && controls.accelerate) {
      waitingForLaunch = false;
      accumulatorSec = FIXED_DT; // Step immediately on launch input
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

  requestAnimationFrame(frame);
}

resetRace();
requestAnimationFrame(frame);
