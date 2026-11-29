/**
 * Elitist Separable CMA-ES (Diagonal Covariance Matrix Adaptation Evolution Strategy)
 * trainer and live multi-car generation stepper for autonomous circuit racing.
 *
 * Designed for:
 * 1. Fast lap-time minimization via rank-weighted updates + multi-scale elitism.
 * 2. Clear, non-regressing iteration-by-iteration progress visibility (both headless & live 60 FPS swarm).
 * 3. Bit-for-bit deterministic reproducibility given an integer PRNG seed.
 */

import { CAR_CONFIG } from '../car.js';
import { castCarSensors } from '../sensors.js';
import { FIXED_DT_MS, RACE_MODES, RaceSimulation } from '../simulation.js';
import { TRACK_PRESETS } from '../tracks.js';
import { OBSERVATION_DIM, extractPolicyFeatures } from './features.js';
import {
  PARAMETER_COUNT,
  createInitialMeanWeights,
  deserializeWeights,
  selectControls,
  serializeWeights,
} from './mlp.js';

export const DEFAULT_POPULATION_SIZE = 48;
export const DEFAULT_SEED = 20261128;

const STALL_WINDOW_TICKS = 90; // 1.5s without forward progress gain terminates stalled candidate
const STALL_MIN_PROGRESS_GAIN = 0.015;
const REVERSE_CUTOFF_PROGRESS = -0.03;

/**
 * Fast deterministic 32-bit PRNG (`mulberry32`) + Box-Muller Gaussian sampler.
 */
export function createSeededRng(seed = DEFAULT_SEED) {
  let state = (Number(seed) >>> 0) || 1;
  let spareNormal = null;

  function nextUniform() {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  function nextNormal() {
    if (spareNormal !== null) {
      const val = spareNormal;
      spareNormal = null;
      return val;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = nextUniform();
    while (v <= 1e-12) v = nextUniform();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    const angle = 2.0 * Math.PI * v;
    spareNormal = mag * Math.sin(angle);
    return mag * Math.cos(angle);
  }

  return {
    nextUniform,
    nextNormal,
    getState() {
      return { state, spareNormal };
    },
    setState(saved) {
      if (saved && Number.isInteger(saved.state)) {
        state = saved.state >>> 0;
        spareNormal =
          typeof saved.spareNormal === 'number' && Number.isFinite(saved.spareNormal)
            ? saved.spareNormal
            : null;
      }
    },
  };
}

/**
 * Resolves finite evaluation settings for a given UI race mode.
 * In `endless` mode, policies train on a 2-lap rollout (standing launch + flying hot-lap)
 * optimizing `bestLapMs` so the resulting driver excels on continuous flying laps.
 */
export function getTrainingRolloutConfig(mode = '1-lap') {
  if (mode === '3-lap') {
    return {
      simMode: '3-lap',
      targetLaps: 3,
      metricKind: 'solveTimeMs',
      baseMaxTicks: 3300,
    };
  }
  if (mode === 'endless') {
    return {
      simMode: 'endless',
      targetLaps: 2,
      metricKind: 'bestLapMs',
      baseMaxTicks: 2200,
    };
  }
  return {
    simMode: '1-lap',
    targetLaps: 1,
    metricKind: 'solveTimeMs',
    baseMaxTicks: 1250,
  };
}

function clamp(val, min, max) {
  return val < min ? min : val > max ? max : val;
}

function actionCodeFromControls(controls) {
  if (controls.brake) return 'brake';
  if (controls.accelerate) return 'accel';
  return 'coast';
}

/**
 * Evaluates a single candidate policy deterministically in headless simulation.
 */
export function evaluateCandidate(
  weights,
  {
    trackId = 'circuit',
    mode = '1-lap',
    maxTicks = null,
    recordTrajectory = false,
    simInstance = null,
  } = {}
) {
  const cfg = getTrainingRolloutConfig(mode);
  const horizonTicks = maxTicks || cfg.baseMaxTicks;

  const sim =
    simInstance ||
    new RaceSimulation({
      trackId,
      mode: cfg.simMode,
      computeSensors: false,
    });

  if (simInstance) {
    sim.reset({ trackId, mode: cfg.simMode, computeSensors: false });
  }

  const featureBuf = new Float64Array(OBSERVATION_DIM);
  const trajectory = recordTrajectory ? [] : null;

  let speedAccum = 0;
  let peakSpeedPx = 0;
  let progressAnchor = 0;
  let lastProgressGainTick = 0;
  let stalled = false;

  for (let tick = 0; tick < horizonTicks; tick++) {
    extractPolicyFeatures(sim, featureBuf);
    const controls = selectControls(weights, featureBuf);

    if (recordTrajectory && tick % 2 === 0) {
      trajectory.push({
        x: Number(sim.car.x.toFixed(1)),
        y: Number(sim.car.y.toFixed(1)),
        action: actionCodeFromControls(controls),
      });
    }

    sim.step(controls);

    const spd = sim.car.forwardSpeed;
    speedAccum += spd;
    if (spd > peakSpeedPx) peakSpeedPx = spd;

    if (sim.maxProgress >= progressAnchor + STALL_MIN_PROGRESS_GAIN) {
      progressAnchor = sim.maxProgress;
      lastProgressGainTick = sim.tickCount;
    }

    if (sim.status !== 'running') {
      break;
    }

    // Endless mode finishes training rollout cleanly once `targetLaps` (2 laps) are completed
    if (mode === 'endless' && sim.completedLaps >= cfg.targetLaps) {
      break;
    }

    if (
      sim.tickCount - lastProgressGainTick >= STALL_WINDOW_TICKS ||
      sim.totalProgress < REVERSE_CUTOFF_PROGRESS
    ) {
      stalled = true;
      break;
    }
  }

  if (recordTrajectory) {
    trajectory.push({
      x: Number(sim.car.x.toFixed(1)),
      y: Number(sim.car.y.toFixed(1)),
      action: sim.status === 'crashed' ? 'crash' : 'finish',
    });
  }

  const solved =
    mode === 'endless'
      ? sim.completedLaps >= cfg.targetLaps && sim.status !== 'crashed'
      : sim.status === 'finished' && sim.completedLaps >= cfg.targetLaps;

  const targetTimeMs = solved
    ? cfg.metricKind === 'bestLapMs'
      ? sim.bestLapMs
      : sim.solveTimeMs
    : null;

  const ticksRun = Math.max(1, sim.tickCount);
  const avgSpeedPx = speedAccum / ticksRun;
  const avgSpeedNorm = avgSpeedPx / CAR_CONFIG.maxSpeed;
  const avgSpeedKmh = avgSpeedPx * 0.6;
  const peakSpeedKmh = peakSpeedPx * 0.6;

  const clampedMaxProgress = Math.max(0, Math.min(cfg.targetLaps, sim.maxProgress));
  const progressPct = solved ? 100 : (clampedMaxProgress / cfg.targetLaps) * 100;

  let outcome = 'timeout';
  if (solved) outcome = 'finished';
  else if (sim.status === 'crashed') outcome = 'crashed';
  else if (stalled) outcome = 'stalled';

  // Monotonic scalar fitness for charting & diagnostics (ranking itself uses exact lexicographic comparator)
  const fitness = solved
    ? 2000 + 120000 / Math.max(250, targetTimeMs)
    : (clampedMaxProgress / cfg.targetLaps) * 1000 + avgSpeedNorm * 35;

  return {
    solved,
    outcome,
    ticksRun,
    maxProgress: clampedMaxProgress,
    progressPct,
    targetLaps: cfg.targetLaps,
    solveTimeMs: sim.solveTimeMs,
    bestLapMs: sim.bestLapMs,
    targetTimeMs,
    avgSpeedNorm,
    avgSpeedKmh,
    peakSpeedKmh,
    fitness,
    trajectory,
  };
}

/**
 * Strict lexicographic comparator (< 0 means `a` outranks `b`):
 * 1. Completed race/target laps ALWAYS outranks incomplete runs.
 * 2. Among completed runs: strictly lower `targetTimeMs` wins (ties broken by `solveTimeMs` / `avgSpeedKmh`).
 * 3. Among incomplete runs: higher forward `maxProgress + 0.035 * avgSpeedNorm` wins.
 */
export function compareEvaluations(a, b) {
  if (a.solved !== b.solved) {
    return a.solved ? -1 : 1;
  }
  if (a.solved && b.solved) {
    const dt = a.targetTimeMs - b.targetTimeMs;
    if (Math.abs(dt) > 1e-6) return dt;
    if (a.solveTimeMs !== null && b.solveTimeMs !== null) {
      const ds = a.solveTimeMs - b.solveTimeMs;
      if (Math.abs(ds) > 1e-6) return ds;
    }
    return b.avgSpeedKmh - a.avgSpeedKmh;
  }
  const scoreA = a.maxProgress + 0.008 * a.avgSpeedNorm;
  const scoreB = b.maxProgress + 0.008 * b.avgSpeedNorm;
  if (Math.abs(scoreB - scoreA) > 1e-9) {
    return scoreB - scoreA;
  }
  return b.avgSpeedKmh - a.avgSpeedKmh;
}

/**
 * Steppable multi-car generation session for 60 FPS live visual swarm rendering in the browser.
 */
export class LiveGenerationSession {
  constructor(trainer, cohort) {
    this.trainer = trainer;
    this.cohort = cohort;
    this.cfg = getTrainingRolloutConfig(trainer.mode);
    this.maxTicks = trainer._computeCurrentMaxTicks();
    this.tick = 0;
    this.done = false;
    this.featureBuf = new Float64Array(OBSERVATION_DIM);

    this.runners = cohort.map((candidate) => {
      const sim = new RaceSimulation({
        trackId: trainer.trackId,
        mode: this.cfg.simMode,
        computeSensors: false,
      });
      return {
        candidate,
        sim,
        active: true,
        stalled: false,
        speedAccum: 0,
        peakSpeedPx: 0,
        progressAnchor: 0,
        lastProgressGainTick: 0,
      };
    });

    this.leaderIndex = 0;
  }

  /**
   * Advances all active population cars by 1 fixed physics timestep.
   */
  stepTick({ computeLeaderSensors = false } = {}) {
    if (this.done) {
      return this.getSnapshot({ computeLeaderSensors });
    }

    this.tick += 1;
    let activeCount = 0;
    let bestRunnerIdx = 0;
    let bestScore = -Infinity;

    for (let i = 0; i < this.runners.length; i++) {
      const r = this.runners[i];
      const sim = r.sim;

      if (r.active) {
        extractPolicyFeatures(sim, this.featureBuf);
        const controls = selectControls(r.candidate.weights, this.featureBuf);
        sim.step(controls);

        const spd = sim.car.forwardSpeed;
        r.speedAccum += spd;
        if (spd > r.peakSpeedPx) r.peakSpeedPx = spd;

        if (sim.maxProgress >= r.progressAnchor + STALL_MIN_PROGRESS_GAIN) {
          r.progressAnchor = sim.maxProgress;
          r.lastProgressGainTick = sim.tickCount;
        }

        const finishedEndlessTarget =
          this.trainer.mode === 'endless' &&
          sim.completedLaps >= this.cfg.targetLaps &&
          sim.status !== 'crashed';

        if (sim.status !== 'running' || finishedEndlessTarget) {
          r.active = false;
        } else if (
          sim.tickCount - r.lastProgressGainTick >= STALL_WINDOW_TICKS ||
          sim.totalProgress < REVERSE_CUTOFF_PROGRESS ||
          this.tick >= this.maxTicks
        ) {
          r.stalled = sim.tickCount - r.lastProgressGainTick >= STALL_WINDOW_TICKS;
          r.active = false;
        } else {
          activeCount += 1;
        }
      }

      // Determine live visual leader on track
      const solvedNow =
        this.trainer.mode === 'endless'
          ? sim.completedLaps >= this.cfg.targetLaps && sim.status !== 'crashed'
          : sim.status === 'finished';
      const liveScore = solvedNow
        ? 1e6 - (sim.solveTimeMs ?? sim.bestLapMs ?? this.tick * FIXED_DT_MS)
        : sim.maxProgress * 1000 + (sim.status === 'crashed' ? -25 : 0);

      if (liveScore > bestScore) {
        bestScore = liveScore;
        bestRunnerIdx = i;
      }
    }

    this.leaderIndex = bestRunnerIdx;
    if (activeCount === 0 || this.tick >= this.maxTicks) {
      this.done = true;
    }

    return this.getSnapshot({ computeLeaderSensors });
  }

  getSnapshot({ computeLeaderSensors = false } = {}) {
    const leaderRunner = this.runners[this.leaderIndex];
    if (computeLeaderSensors) {
      leaderRunner.sim.sensors = castCarSensors(leaderRunner.sim.track, leaderRunner.sim.car);
    } else {
      leaderRunner.sim.sensors = null;
    }

    const ghostCars = new Array(this.runners.length);
    let activeCount = 0;
    for (let i = 0; i < this.runners.length; i++) {
      const r = this.runners[i];
      if (r.active) activeCount += 1;
      const c = r.sim.car;
      ghostCars[i] = {
        x: c.x,
        y: c.y,
        heading: c.heading,
        status: r.sim.status,
        active: r.active,
        isChampionSeed: r.candidate.role === 'champion',
        isLeader: i === this.leaderIndex,
      };
    }

    return {
      done: this.done,
      tick: this.tick,
      maxTicks: this.maxTicks,
      activeCount,
      populationSize: this.runners.length,
      leaderIndex: this.leaderIndex,
      leaderState: leaderRunner.sim.getState(),
      ghostCars,
    };
  }

  /**
   * Converts finished live runners into evaluations and commits the CMA-ES update.
   */
  finalize() {
    const evaluations = this.runners.map((r) => {
      const sim = r.sim;
      const solved =
        this.trainer.mode === 'endless'
          ? sim.completedLaps >= this.cfg.targetLaps && sim.status !== 'crashed'
          : sim.status === 'finished' && sim.completedLaps >= this.cfg.targetLaps;

      const targetTimeMs = solved
        ? this.cfg.metricKind === 'bestLapMs'
          ? sim.bestLapMs
          : sim.solveTimeMs
        : null;

      const ticksRun = Math.max(1, sim.tickCount);
      const avgSpeedPx = r.speedAccum / ticksRun;
      const avgSpeedNorm = avgSpeedPx / CAR_CONFIG.maxSpeed;
      const clampedMaxProgress = Math.max(0, Math.min(this.cfg.targetLaps, sim.maxProgress));
      const progressPct = solved ? 100 : (clampedMaxProgress / this.cfg.targetLaps) * 100;

      let outcome = 'timeout';
      if (solved) outcome = 'finished';
      else if (sim.status === 'crashed') outcome = 'crashed';
      else if (r.stalled) outcome = 'stalled';

      const fitness = solved
        ? 2000 + 120000 / Math.max(250, targetTimeMs)
        : (clampedMaxProgress / this.cfg.targetLaps) * 1000 + avgSpeedNorm * 35;

      return {
        solved,
        outcome,
        ticksRun,
        maxProgress: clampedMaxProgress,
        progressPct,
        targetLaps: this.cfg.targetLaps,
        solveTimeMs: sim.solveTimeMs,
        bestLapMs: sim.bestLapMs,
        targetTimeMs,
        avgSpeedNorm,
        avgSpeedKmh: avgSpeedPx * 0.6,
        peakSpeedKmh: r.peakSpeedPx * 0.6,
        fitness,
        trajectory: null,
      };
    });

    return this.trainer.commitCohort(this.cohort, evaluations);
  }
}

export class SeparableCmaTrainer {
  constructor({
    trackId = 'circuit',
    mode = '1-lap',
    populationSize = DEFAULT_POPULATION_SIZE,
    seed = DEFAULT_SEED,
    initialSigma = 0.22,
  } = {}) {
    this.trackId = Object.hasOwn(TRACK_PRESETS, trackId) ? trackId : 'circuit';
    this.mode = Object.hasOwn(RACE_MODES, mode) ? mode : '1-lap';
    this.populationSize = Math.max(12, Math.min(160, Math.floor(populationSize)));
    this.seed = Number(seed) >>> 0;
    this.initialSigma = initialSigma;

    this.reusableSim = new RaceSimulation({
      trackId: this.trackId,
      mode: getTrainingRolloutConfig(this.mode).simMode,
      computeSensors: false,
    });

    this.reset();
  }

  reset({ trackId, mode, populationSize, seed } = {}) {
    if (trackId && Object.hasOwn(TRACK_PRESETS, trackId)) {
      this.trackId = trackId;
    }
    if (mode && Object.hasOwn(RACE_MODES, mode)) {
      this.mode = mode;
    }
    if (populationSize !== undefined) {
      this.populationSize = Math.max(12, Math.min(160, Math.floor(populationSize)));
    }
    if (seed !== undefined) {
      this.seed = Number(seed) >>> 0;
    }

    this.rng = createSeededRng(this.seed);
    this.iteration = 0;
    this.stagnantIterations = 0;

    const D = PARAMETER_COUNT;
    this.mean = createInitialMeanWeights();
    this.sigma = this.initialSigma;
    this.diagD = new Float64Array(D).fill(1.0);
    this.pSigma = new Float64Array(D);
    this.pC = new Float64Array(D);

    // Precompute default parent pool size; per-iteration weights adapt to solved count
    this.mu = Math.max(4, Math.floor(this.populationSize / 4));
    this.cSigma = 0.11;
    this.dSigma = 1.25;
    this.chiD = Math.sqrt(D) * (1 - 1 / (4 * D) + 1 / (21 * D * D));
    this.cC = 0.08;
    this.cCov1 = 0.06;
    this.cCovMu = 0.18;

    this.championWeights = null;
    this.championEval = null;
    this.firstSolvedIteration = null;
    this.firstSolvedTimeMs = null;
    this.history = [];
  }

  _buildLogRankWeights(count) {
    const raw = new Float64Array(count);
    let sum = 0;
    for (let i = 0; i < count; i++) {
      raw[i] = Math.log(count + 0.5) - Math.log(i + 1);
      sum += raw[i];
    }
    const weights = new Float64Array(count);
    let sumSq = 0;
    for (let i = 0; i < count; i++) {
      const w = raw[i] / sum;
      weights[i] = w;
      sumSq += w * w;
    }
    return { weights, muEff: 1 / sumSq };
  }

  _computeCurrentMaxTicks() {
    const cfg = getTrainingRolloutConfig(this.mode);
    if (this.championEval && this.championEval.solved) {
      // Once solved, cap horizon dynamically to 1.35x champion ticks (with floor) to accelerate training
      return Math.min(cfg.baseMaxTicks, Math.max(320, Math.ceil(this.championEval.ticksRun * 1.35)));
    }
    return cfg.baseMaxTicks;
  }

  /**
   * Generates the next population cohort combining elitism, multi-scale local refinement,
   * and antithetic global exploration around `this.mean`.
   */
  sampleCohort() {
    const D = PARAMETER_COUNT;
    const pop = this.populationSize;
    const cohort = [];

    // On Iteration 1 (`championWeights === null`), sample exploratory rookies with modest initial scale
    // so Iteration 1 authentically exhibits early-corner rookie learning before selection refines lines.
    if (this.championWeights === null) {
      const iter1Sigma = 0.16;
      const noiseVec = new Float64Array(D);
      while (cohort.length < pop) {
        for (let j = 0; j < D; j++) {
          noiseVec[j] = this.rng.nextNormal();
        }
        const wPos = new Float64Array(D);
        for (let j = 0; j < D; j++) {
          wPos[j] = this.mean[j] + iter1Sigma * noiseVec[j];
        }
        cohort.push({ id: cohort.length, role: 'explore', weights: wPos });

        if (cohort.length < pop) {
          const wNeg = new Float64Array(D);
          for (let j = 0; j < D; j++) {
            wNeg[j] = this.mean[j] - iter1Sigma * noiseVec[j];
          }
          cohort.push({ id: cohort.length, role: 'explore', weights: wNeg });
        }
      }
      return cohort;
    }

    // Slot 0: Unmutated Champion (guarantees strictly non-regressing best run)
    cohort.push({
      id: cohort.length,
      role: 'champion',
      weights: new Float64Array(this.championWeights),
    });

    // Slot 1: Current noiseless distribution mean
    cohort.push({
      id: cohort.length,
      role: 'mean',
      weights: new Float64Array(this.mean),
    });

    // Multi-scale mirrored perturbations around Champion (ultra-fine & medium scales for tight curb polish)
    const champScales = [0.18, 0.35, 0.6];
    const noiseVec = new Float64Array(D);
    for (let s = 0; s < champScales.length && cohort.length + 1 < Math.floor(pop * 0.45); s++) {
      const localSigma = Math.max(0.008, this.sigma * champScales[s]);
      for (let pair = 0; pair < 2 && cohort.length + 1 < pop; pair++) {
        for (let j = 0; j < D; j++) {
          noiseVec[j] = this.rng.nextNormal();
        }
        const wPos = new Float64Array(D);
        const wNeg = new Float64Array(D);
        for (let j = 0; j < D; j++) {
          const step = localSigma * this.diagD[j] * noiseVec[j];
          wPos[j] = this.championWeights[j] + step;
          wNeg[j] = this.championWeights[j] - step;
        }
        cohort.push({ id: cohort.length, role: 'fine', weights: wPos });
        cohort.push({ id: cohort.length, role: 'fine', weights: wNeg });
      }
    }

    // Fill remainder with multi-scale antithetic mirrored samples around distribution mean
    const meanScales = [0.55, 0.85, 1.15, 1.45];
    let scaleIdx = 0;
    while (cohort.length < pop) {
      const mult = meanScales[scaleIdx % meanScales.length];
      scaleIdx += 1;
      const effSigma = this.sigma * mult;

      for (let j = 0; j < D; j++) {
        noiseVec[j] = this.rng.nextNormal();
      }
      const wPos = new Float64Array(D);
      for (let j = 0; j < D; j++) {
        wPos[j] = this.mean[j] + effSigma * this.diagD[j] * noiseVec[j];
      }
      cohort.push({ id: cohort.length, role: 'explore', weights: wPos });

      if (cohort.length < pop) {
        const wNeg = new Float64Array(D);
        for (let j = 0; j < D; j++) {
          wNeg[j] = this.mean[j] - effSigma * this.diagD[j] * noiseVec[j];
        }
        cohort.push({ id: cohort.length, role: 'explore', weights: wNeg });
      }
    }

    return cohort;
  }

  /**
   * Creates a live tick-by-tick generation session for visual browser playback.
   */
  createLiveSession() {
    const cohort = this.sampleCohort();
    return new LiveGenerationSession(this, cohort);
  }

  /**
   * Runs one complete iteration headlessly and returns its `IterationSummary`.
   */
  runIteration() {
    const cohort = this.sampleCohort();
    const maxTicks = this._computeCurrentMaxTicks();
    const evaluations = new Array(cohort.length);

    for (let i = 0; i < cohort.length; i++) {
      evaluations[i] = evaluateCandidate(cohort[i].weights, {
        trackId: this.trackId,
        mode: this.mode,
        maxTicks,
        recordTrajectory: false,
        simInstance: this.reusableSim,
      });
    }

    return this.commitCohort(cohort, evaluations);
  }

  /**
   * Ranks evaluated cohort, updates Separable CMA-ES state, records trajectory for the winner,
   * and appends an `IterationSummary` entry to `this.history`.
   */
  commitCohort(cohort, evaluations) {
    this.iteration += 1;
    const D = PARAMETER_COUNT;

    const prevBestEval = this.championEval;
    const prevBestTrajectory =
      this.history.length > 0 ? this.history[this.history.length - 1].bestTrajectory : null;

    const ranked = cohort.map((candidate, idx) => ({
      candidate,
      eval: evaluations[idx],
    }));
    ranked.sort((a, b) => compareEvaluations(a.eval, b.eval));

    const iterBest = ranked[0];
    const medianItem = ranked[Math.floor(ranked.length / 2)];

    let solvedCount = 0;
    for (let i = 0; i < ranked.length; i++) {
      if (ranked[i].eval.solved) solvedCount += 1;
    }

    const isNewChampion =
      this.championEval === null || compareEvaluations(iterBest.eval, this.championEval) < 0;

    let deltaTimeMs = null;
    let deltaProgressPct = null;

    if (prevBestEval) {
      if (iterBest.eval.solved && prevBestEval.solved) {
        deltaTimeMs = iterBest.eval.targetTimeMs - prevBestEval.targetTimeMs;
      } else {
        deltaProgressPct = iterBest.eval.progressPct - prevBestEval.progressPct;
      }
    }

    if (isNewChampion) {
      this.championWeights = new Float64Array(iterBest.candidate.weights);
      this.championEval = iterBest.eval;
      this.stagnantIterations = 0;
      if (iterBest.eval.solved && this.firstSolvedIteration === null) {
        this.firstSolvedIteration = this.iteration;
        this.firstSolvedTimeMs = iterBest.eval.targetTimeMs;
      }
    } else {
      this.stagnantIterations += 1;
    }

    // Adaptive parent pool: never dilute solved policies with crashed runs once circuits are solved!
    const activeMu =
      solvedCount > 0
        ? Math.min(this.mu, solvedCount)
        : Math.min(this.mu, Math.max(4, Math.floor(ranked.length / 5)));

    const { weights: activeWeights, muEff } = this._buildLogRankWeights(activeMu);

    const oldMean = new Float64Array(this.mean);
    const oldSigma = this.sigma;
    const oldDiag = new Float64Array(this.diagD);

    const nextMean = new Float64Array(D);
    for (let i = 0; i < activeMu; i++) {
      const w = activeWeights[i];
      const theta = ranked[i].candidate.weights;
      for (let j = 0; j < D; j++) {
        nextMean[j] += w * theta[j];
      }
    }
    this.mean = nextMean;

    // Standardized mean displacement y_mean = (mean_new - mean_old) / (sigma_old * diag_old)
    let pSigmaNormSq = 0;
    const cSigFactor = Math.sqrt(this.cSigma * (2 - this.cSigma) * muEff);
    const yMean = new Float64Array(D);

    for (let j = 0; j < D; j++) {
      const denom = Math.max(1e-8, oldSigma * oldDiag[j]);
      const yj = clamp((nextMean[j] - oldMean[j]) / denom, -3.5, 3.5);
      yMean[j] = yj;
      const ps = (1 - this.cSigma) * this.pSigma[j] + cSigFactor * yj;
      this.pSigma[j] = ps;
      pSigmaNormSq += ps * ps;
    }

    const pSigmaNorm = Math.sqrt(pSigmaNormSq);
    const sigmaExp = Math.exp(
      (this.cSigma / this.dSigma) * (pSigmaNorm / this.chiD - 1)
    );

    if (solvedCount === 0) {
      // Pre-solve exploration phase: expand search radius briskly so S-bends & hairpins are solved within a few iterations
      this.sigma = clamp(Math.max(0.28, oldSigma * sigmaExp * 1.12), 0.24, 0.38);
    } else if (isNewChampion) {
      // Once solved, transition smoothly from global search into tight cornering & braking refinement
      const basePostSolve = Math.min(oldSigma, 0.21);
      this.sigma = clamp(basePostSolve * sigmaExp * 0.94, 0.015, 0.26);
    } else {
      // Cool step-size smoothly when current radius hits curbs, re-pulsing only if ultra-tight
      if (oldSigma <= 0.022 && this.stagnantIterations >= 4) {
        for (let j = 0; j < D; j++) {
          this.mean[j] = 0.75 * this.championWeights[j] + 0.25 * this.mean[j];
        }
        this.sigma = 0.12;
        this.stagnantIterations = 0;
      } else {
        this.sigma = clamp(oldSigma * 0.87, 0.015, 0.34);
        if (this.stagnantIterations >= 3 && this.championWeights) {
          for (let j = 0; j < D; j++) {
            this.mean[j] = 0.5 * this.championWeights[j] + 0.5 * this.mean[j];
          }
        }
      }
    }

    const pCFactor = Math.sqrt(this.cC * (2 - this.cC) * muEff);
    let diagRmsSq = 0;
    const keepCov = Math.max(0, 1 - this.cCov1 - this.cCovMu);

    for (let j = 0; j < D; j++) {
      const pc = (1 - this.cC) * this.pC[j] + pCFactor * (oldDiag[j] * yMean[j]);
      this.pC[j] = pc;

      let rankMuSum = 0;
      const stepCap = 3.5 * oldDiag[j];
      for (let i = 0; i < activeMu; i++) {
        const diff = clamp(
          (ranked[i].candidate.weights[j] - oldMean[j]) / Math.max(1e-8, oldSigma),
          -stepCap,
          stepCap
        );
        rankMuSum += activeWeights[i] * diff * diff;
      }

      const oldVar = oldDiag[j] * oldDiag[j];
      const nextVar = keepCov * oldVar + this.cCov1 * pc * pc + this.cCovMu * rankMuSum;
      const dj = clamp(Math.sqrt(Math.max(1e-4, nextVar)), 0.3, 2.8);
      this.diagD[j] = dj;
      diagRmsSq += dj * dj;
    }

    // Normalize `diagD` to unit RMS so overall step scale lives cleanly in `this.sigma`
    const diagRms = Math.sqrt(diagRmsSq / D) || 1;
    for (let j = 0; j < D; j++) {
      this.diagD[j] = clamp(this.diagD[j] / diagRms, 0.3, 2.8);
    }

    // Capture downsampled trajectory for this iteration's winning car (single 1-car pass)
    const winnerRollout = evaluateCandidate(iterBest.candidate.weights, {
      trackId: this.trackId,
      mode: this.mode,
      maxTicks: this._computeCurrentMaxTicks(),
      recordTrajectory: true,
      simInstance: this.reusableSim,
    });

    const summary = {
      iteration: this.iteration,
      trackId: this.trackId,
      mode: this.mode,
      isNewRecord: isNewChampion,
      bestOutcome: iterBest.eval.outcome,
      solved: iterBest.eval.solved,
      bestProgressPct: Number(iterBest.eval.progressPct.toFixed(2)),
      bestTimeMs:
        iterBest.eval.targetTimeMs !== null
          ? Number(iterBest.eval.targetTimeMs.toFixed(3))
          : null,
      solveTimeMs:
        iterBest.eval.solveTimeMs !== null
          ? Number(iterBest.eval.solveTimeMs.toFixed(3))
          : null,
      bestLapMs:
        iterBest.eval.bestLapMs !== null
          ? Number(iterBest.eval.bestLapMs.toFixed(3))
          : null,
      allTimeBestTimeMs:
        this.championEval && this.championEval.targetTimeMs !== null
          ? Number(this.championEval.targetTimeMs.toFixed(3))
          : null,
      firstSolvedIteration: this.firstSolvedIteration,
      firstSolvedTimeMs:
        this.firstSolvedTimeMs !== null ? Number(this.firstSolvedTimeMs.toFixed(3)) : null,
      deltaTimeMs: deltaTimeMs !== null ? Number(deltaTimeMs.toFixed(3)) : null,
      deltaProgressPct:
        deltaProgressPct !== null ? Number(deltaProgressPct.toFixed(2)) : null,
      solvedCount,
      populationSize: ranked.length,
      avgSpeedKmh: Number(iterBest.eval.avgSpeedKmh.toFixed(1)),
      peakSpeedKmh: Number(iterBest.eval.peakSpeedKmh.toFixed(1)),
      medianProgressPct: Number(medianItem.eval.progressPct.toFixed(1)),
      medianTimeMs:
        medianItem.eval.targetTimeMs !== null
          ? Number(medianItem.eval.targetTimeMs.toFixed(3))
          : null,
      fitness: Number(iterBest.eval.fitness.toFixed(2)),
      sigma: Number(this.sigma.toFixed(4)),
      bestWeights: serializeWeights(iterBest.candidate.weights),
      bestTrajectory: winnerRollout.trajectory,
      prevBestTrajectory: isNewChampion ? prevBestTrajectory : null,
    };

    this.history.push(summary);
    return summary;
  }

  getChampionWeights() {
    return this.championWeights ? new Float64Array(this.championWeights) : deserializeWeights(this.mean);
  }

  /**
   * Exports serializable trainer state so main-thread live swarm and Turbo Web Worker stay in sync.
   */
  exportCheckpoint() {
    return {
      trackId: this.trackId,
      mode: this.mode,
      populationSize: this.populationSize,
      seed: this.seed,
      rngState: this.rng.getState(),
      iteration: this.iteration,
      stagnantIterations: this.stagnantIterations,
      sigma: this.sigma,
      mean: Array.from(this.mean),
      diagD: Array.from(this.diagD),
      pSigma: Array.from(this.pSigma),
      pC: Array.from(this.pC),
      championWeights: this.championWeights ? Array.from(this.championWeights) : null,
      championEval: this.championEval ? { ...this.championEval, trajectory: null } : null,
      firstSolvedIteration: this.firstSolvedIteration,
      firstSolvedTimeMs: this.firstSolvedTimeMs,
      history: this.history,
    };
  }

  /**
   * Restores trainer state from a validated checkpoint object.
   */
  importCheckpoint(cp) {
    if (!cp || typeof cp !== 'object') return;
    if (typeof cp.trackId === 'string' && Object.hasOwn(TRACK_PRESETS, cp.trackId)) {
      this.trackId = cp.trackId;
    }
    if (typeof cp.mode === 'string' && Object.hasOwn(RACE_MODES, cp.mode)) {
      this.mode = cp.mode;
    }
    if (Number.isInteger(cp.populationSize) && cp.populationSize >= 12 && cp.populationSize <= 160) {
      this.populationSize = cp.populationSize;
      this.mu = Math.max(4, Math.floor(this.populationSize / 4));
    }
    if (Number.isInteger(cp.seed)) {
      this.seed = cp.seed >>> 0;
      this.rng = createSeededRng(this.seed);
    }
    if (cp.rngState && typeof cp.rngState === 'object') {
      this.rng.setState(cp.rngState);
    }
    if (Number.isInteger(cp.iteration) && cp.iteration >= 0) {
      this.iteration = cp.iteration;
    }
    if (Number.isInteger(cp.stagnantIterations) && cp.stagnantIterations >= 0) {
      this.stagnantIterations = cp.stagnantIterations;
    }
    if (typeof cp.sigma === 'number' && Number.isFinite(cp.sigma)) {
      this.sigma = clamp(cp.sigma, 0.015, 0.5);
    }
    if (cp.mean) this.mean = deserializeWeights(cp.mean);
    if (cp.diagD) this.diagD = deserializeWeights(cp.diagD);
    if (cp.pSigma) this.pSigma = deserializeWeights(cp.pSigma);
    if (cp.pC) this.pC = deserializeWeights(cp.pC);
    this.championWeights = cp.championWeights ? deserializeWeights(cp.championWeights) : null;
    this.championEval = cp.championEval || null;
    this.firstSolvedIteration = cp.firstSolvedIteration ?? null;
    this.firstSolvedTimeMs = cp.firstSolvedTimeMs ?? null;
    if (Array.isArray(cp.history)) {
      this.history = cp.history;
    }
    this.reusableSim.reset({
      trackId: this.trackId,
      mode: getTrainingRolloutConfig(this.mode).simMode,
      computeSensors: false,
    });
  }
}
