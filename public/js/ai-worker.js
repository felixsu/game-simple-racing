/**
 * Dedicated ES Module Web Worker for Turbo background AI training iterations.
 * Runs Separable CMA-ES population rollouts off the main UI thread so 60 FPS canvas
 * rendering and user interactions stay completely responsive.
 */

import { SeparableCmaTrainer } from '/engine/ai/trainer.js';
import { RACE_MODES } from '/engine/simulation.js';
import { TRACK_PRESETS } from '/engine/tracks.js';

const ALLOWED_COMMANDS = new Set(['init', 'start', 'pause', 'stepOne', 'reset', 'syncCheckpoint']);

let trainer = new SeparableCmaTrainer();
let isRunning = false;
let runToken = 0;

function sanitizeConfig(msg = {}) {
  const out = {};
  if (typeof msg.trackId === 'string' && Object.hasOwn(TRACK_PRESETS, msg.trackId)) {
    out.trackId = msg.trackId;
  }
  if (typeof msg.mode === 'string' && Object.hasOwn(RACE_MODES, msg.mode)) {
    out.mode = msg.mode;
  }
  if (Number.isInteger(msg.populationSize) && msg.populationSize >= 12 && msg.populationSize <= 160) {
    out.populationSize = msg.populationSize;
  }
  if (Number.isInteger(msg.seed)) {
    out.seed = msg.seed >>> 0;
  }
  return out;
}

async function runTurboLoop(token) {
  while (isRunning && token === runToken) {
    const summary = trainer.runIteration();
    self.postMessage({
      type: 'iteration',
      summary,
      checkpoint: trainer.exportCheckpoint(),
    });

    // Yield macrotask inside worker so incoming `pause` / `reset` commands take effect immediately
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

self.addEventListener('message', (event) => {
  const msg = event.data;
  if (!msg || typeof msg.type !== 'string' || !ALLOWED_COMMANDS.has(msg.type)) {
    return;
  }

  if (msg.type === 'init' || msg.type === 'reset') {
    isRunning = false;
    runToken += 1;
    trainer.reset(sanitizeConfig(msg));
    self.postMessage({
      type: 'resetAck',
      trackId: trainer.trackId,
      mode: trainer.mode,
    });
    return;
  }

  if (msg.type === 'syncCheckpoint') {
    isRunning = false;
    runToken += 1;
    if (msg.checkpoint && typeof msg.checkpoint === 'object') {
      trainer.importCheckpoint(msg.checkpoint);
    }
    return;
  }

  if (msg.type === 'pause') {
    isRunning = false;
    runToken += 1;
    self.postMessage({ type: 'paused' });
    return;
  }

  if (msg.type === 'stepOne') {
    isRunning = false;
    runToken += 1;
    const summary = trainer.runIteration();
    self.postMessage({
      type: 'iteration',
      summary,
      checkpoint: trainer.exportCheckpoint(),
    });
    return;
  }

  if (msg.type === 'start') {
    if (!isRunning) {
      isRunning = true;
      runToken += 1;
      runTurboLoop(runToken);
    }
  }
});
