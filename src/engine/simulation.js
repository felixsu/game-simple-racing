/**
 * Headless-capable deterministic race simulation environment.
 * Exposes `reset()`, `step(controls)`, and `getObservation()` for both
 * 60 FPS browser play and ultra-fast headless Node.js AI training.
 */

import { CAR_CONFIG, createCarState, getCarPerimeterPoints, stepCarPhysics, wrapAngle } from './car.js';
import { castCarSensors } from './sensors.js';
import { createTrack, queryTrackPoint } from './tracks.js';

export const FIXED_DT = 1 / 60;
export const FIXED_DT_MS = 1000 / 60;

export const RACE_MODES = Object.freeze({
  '1-lap': { id: '1-lap', name: '1-Lap Time Trial', targetLaps: 1 },
  '3-lap': { id: '3-lap', name: '3-Lap Race', targetLaps: 3 },
  endless: { id: 'endless', name: 'Endless Best-Lap', targetLaps: Infinity },
});

/**
 * Wraps a normalized progress difference into (-0.5, 0.5] so crossing 0.99 -> 0.01
 * yields +0.02 while reversing 0.01 -> 0.99 yields -0.02.
 */
function wrapProgressDelta(delta) {
  let d = delta;
  if (d > 0.5) d -= 1;
  else if (d <= -0.5) d += 1;
  return d;
}

export class RaceSimulation {
  constructor({ trackId = 'circuit', mode = '1-lap', computeSensors = true } = {}) {
    this.computeSensors = Boolean(computeSensors);
    this.track = createTrack(trackId);
    this.modeConfig = RACE_MODES[mode] || RACE_MODES['1-lap'];
    this.reset();
  }

  reset({ trackId, mode, computeSensors } = {}) {
    if (trackId) {
      this.track = createTrack(trackId);
    }
    if (mode && RACE_MODES[mode]) {
      this.modeConfig = RACE_MODES[mode];
    }
    if (typeof computeSensors === 'boolean') {
      this.computeSensors = computeSensors;
    }

    this.car = createCarState(this.track.spawn);
    const initialQuery = queryTrackPoint(this.track, this.car.x, this.car.y, 0);

    this.status = 'running'; // 'running' | 'crashed' | 'finished'
    this.tickCount = 0;
    this.elapsedMs = 0;
    this.currentLapStartMs = 0;
    this.lastNormalizedProgress = initialQuery.normalizedProgress;
    this.nearestSegmentIndex = initialQuery.segmentIndex;
    this.signedTrackOffset = initialQuery.signedOffset;
    this.trackTangentX = initialQuery.tangentX;
    this.trackTangentY = initialQuery.tangentY;

    this.totalProgress = 0; // Cumulative signed laps (e.g., 1.0 = 1 full forward lap)
    this.maxProgress = 0; // Highest forward progress reached (useful for AI reward shaping)
    this.completedLaps = 0;
    this.lapTimesMs = [];
    this.bestLapMs = null;
    this.solveTimeMs = null;
    this.crashPoint = null;

    this.sensors = this.computeSensors ? castCarSensors(this.track, this.car) : null;

    return this.getState();
  }

  /**
   * Advances simulation by 1 fixed physics step (`FIXED_DT = 1/60` s).
   */
  step(controls = {}) {
    if (this.status !== 'running') {
      return {
        state: this.getState(),
        observation: this.getObservation(),
        done: true,
        info: {
          status: this.status,
          progressDelta: 0,
          lapCompleted: false,
        },
      };
    }

    const prevTick = this.tickCount;
    const prevTotalProgress = this.totalProgress;

    this.car = stepCarPhysics(this.car, controls, FIXED_DT);
    this.tickCount = prevTick + 1;
    this.elapsedMs = this.tickCount * FIXED_DT_MS;

    // Query car center on track centerline for progress & alignment
    const centerQuery = queryTrackPoint(
      this.track,
      this.car.x,
      this.car.y,
      this.nearestSegmentIndex
    );
    this.nearestSegmentIndex = centerQuery.segmentIndex;
    this.signedTrackOffset = centerQuery.signedOffset;
    this.trackTangentX = centerQuery.tangentX;
    this.trackTangentY = centerQuery.tangentY;

    const progressDelta = wrapProgressDelta(
      centerQuery.normalizedProgress - this.lastNormalizedProgress
    );
    this.lastNormalizedProgress = centerQuery.normalizedProgress;
    this.totalProgress += progressDelta;
    if (this.totalProgress > this.maxProgress) {
      this.maxProgress = this.totalProgress;
    }

    // Exact 8-point perimeter hitbox check against track walls (Crash = Game Over)
    const perimeter = getCarPerimeterPoints(this.car);
    let crashedPoint = null;
    for (let i = 0; i < perimeter.length; i++) {
      const pt = perimeter[i];
      const ptQuery = queryTrackPoint(this.track, pt.x, pt.y, this.nearestSegmentIndex);
      if (ptQuery.distance > this.track.halfWidth) {
        crashedPoint = pt;
        break;
      }
    }

    let lapCompleted = false;
    if (crashedPoint) {
      this.status = 'crashed';
      this.crashPoint = crashedPoint;
      this.car = {
        ...this.car,
        vx: 0,
        vy: 0,
        speed: 0,
        forwardSpeed: 0,
        lateralSpeed: 0,
        angularVelocity: 0,
        drifting: false,
      };
    } else {
      // Check if an integer forward lap milestone was crossed on this step
      const nextLapTarget = this.completedLaps + 1;
      if (this.totalProgress >= nextLapTarget && progressDelta > 0) {
        // Sub-frame linear interpolation for millisecond-accurate lap timing
        const denom = this.totalProgress - prevTotalProgress;
        const alpha =
          denom > 1e-9
            ? Math.min(1, Math.max(0, (nextLapTarget - prevTotalProgress) / denom))
            : 1;
        const exactCrossingMs = (prevTick + alpha) * FIXED_DT_MS;
        const lapDurationMs = exactCrossingMs - this.currentLapStartMs;

        this.completedLaps = nextLapTarget;
        this.currentLapStartMs = exactCrossingMs;
        this.lapTimesMs.push(lapDurationMs);
        if (this.bestLapMs === null || lapDurationMs < this.bestLapMs) {
          this.bestLapMs = lapDurationMs;
        }
        lapCompleted = true;

        if (this.completedLaps >= this.modeConfig.targetLaps) {
          this.status = 'finished';
          this.solveTimeMs = exactCrossingMs;
          this.elapsedMs = exactCrossingMs;
        }
      }
    }

    if (this.computeSensors) {
      this.sensors = castCarSensors(this.track, this.car);
    }

    const done = this.status !== 'running';
    return {
      state: this.getState(),
      observation: this.getObservation(),
      done,
      info: {
        status: this.status,
        progressDelta,
        lapCompleted,
        completedLaps: this.completedLaps,
        bestLapMs: this.bestLapMs,
        solveTimeMs: this.solveTimeMs,
      },
    };
  }

  /**
   * Returns a normalized numeric feature dictionary/vector suitable for future AI policies.
   */
  getObservation() {
    const trackHeading = Math.atan2(this.trackTangentY, this.trackTangentX);
    const headingError = wrapAngle(this.car.heading - trackHeading);
    const rays = this.sensors
      ? this.sensors.normalizedDistances
      : castCarSensors(this.track, this.car).normalizedDistances;

    return {
      speedNormalized: this.car.forwardSpeed / CAR_CONFIG.maxSpeed,
      lateralSlipNormalized: Math.max(-1, Math.min(1, this.car.lateralSpeed / 150)),
      angularVelocityNormalized: this.car.angularVelocity / CAR_CONFIG.maxSteerRate,
      trackOffsetNormalized: Math.max(
        -1,
        Math.min(1, this.signedTrackOffset / this.track.halfWidth)
      ),
      headingErrorNormalized: headingError / Math.PI,
      rayDistancesNormalized: rays,
    };
  }

  getState() {
    const currentLapElapsedMs =
      this.status === 'finished'
        ? this.lapTimesMs[this.lapTimesMs.length - 1] ?? 0
        : Math.max(0, this.elapsedMs - this.currentLapStartMs);

    return {
      status: this.status,
      trackId: this.track.id,
      mode: this.modeConfig.id,
      targetLaps: this.modeConfig.targetLaps,
      tickCount: this.tickCount,
      elapsedMs: this.elapsedMs,
      currentLapElapsedMs,
      totalProgress: this.totalProgress,
      maxProgress: this.maxProgress,
      lapProgress: Math.max(0, this.totalProgress - this.completedLaps),
      completedLaps: this.completedLaps,
      lapTimesMs: [...this.lapTimesMs],
      bestLapMs: this.bestLapMs,
      solveTimeMs: this.solveTimeMs,
      crashPoint: this.crashPoint,
      car: { ...this.car },
      sensors: this.sensors,
    };
  }
}
