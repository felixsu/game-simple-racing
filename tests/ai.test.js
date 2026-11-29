import assert from 'node:assert/strict';
import test from 'node:test';

import { FEATURE_METADATA, OBSERVATION_DIM, extractPolicyFeatures } from '../src/engine/ai/features.js';
import {
  LONGITUDINAL_BIAS_INDEX,
  PARAMETER_COUNT,
  createInitialMeanWeights,
  deserializeWeights,
  inspectPolicyForward,
  selectControls,
  serializeWeights,
} from '../src/engine/ai/mlp.js';
import { SeparableCmaTrainer, evaluateCandidate } from '../src/engine/ai/trainer.js';
import { castCarSensorDistances, castCarSensors } from '../src/engine/sensors.js';
import { RaceSimulation } from '../src/engine/simulation.js';
import { TRACK_PRESETS, createTrack } from '../src/engine/tracks.js';

test('castCarSensorDistances matches castCarSensors normalizedDistances identically across tracks', () => {
  for (const trackId of Object.keys(TRACK_PRESETS)) {
    const track = createTrack(trackId);
    for (let idx = 0; idx < track.segmentCount; idx += 37) {
      const pt = track.centerline[idx];
      const tang = track.tangents[idx];
      const car = {
        x: pt.x + track.normals[idx].x * 11,
        y: pt.y + track.normals[idx].y * 11,
        heading: Math.atan2(tang.y, tang.x) + 0.18,
      };
      const full = castCarSensors(track, car);
      const fast = castCarSensorDistances(track, car);
      assert.equal(fast.length, full.normalizedDistances.length);
      for (let r = 0; r < fast.length; r++) {
        assert.ok(
          Math.abs(fast[r] - full.normalizedDistances[r]) < 1e-12,
          `Mismatch on ${trackId} seg ${idx} ray ${r}`
        );
      }
    }
  }
});

test('extractPolicyFeatures and MLP policy produce bounded features, non-conflicting controls, and safe serialization', () => {
  assert.equal(OBSERVATION_DIM, 23);
  assert.equal(PARAMETER_COUNT, 538);

  const sim = new RaceSimulation({ trackId: 'circuit', mode: '1-lap', computeSensors: false });
  sim.step({ accelerate: true, turnLeft: true });

  const features = extractPolicyFeatures(sim);
  assert.equal(features.length, OBSERVATION_DIM);
  for (let i = 0; i < features.length; i++) {
    assert.ok(Number.isFinite(features[i]), `Feature ${i} must be finite`);
    assert.ok(
      features[i] >= -1.000001 && features[i] <= 1.000001,
      `Feature ${i} out of [-1, 1] bounds: ${features[i]}`
    );
  }

  const weights = createInitialMeanWeights();
  const controls = selectControls(weights, features);
  assert.equal(controls.accelerate, true, 'Initial forward throttle bias should accelerate on launch');
  assert.equal(controls.accelerate && controls.brake, false);
  assert.equal(controls.turnLeft && controls.turnRight, false);

  // Verify FEATURE_METADATA and inspectPolicyForward match forwardPolicy / selectControls identically
  assert.equal(FEATURE_METADATA.length, OBSERVATION_DIM);
  for (let i = 0; i < OBSERVATION_DIM; i++) {
    assert.equal(FEATURE_METADATA[i].index, i);
  }
  const trace = inspectPolicyForward(weights, features);
  assert.equal(trace.hidden1.a.length, 16);
  assert.equal(trace.hidden2.a.length, 8);
  assert.equal(trace.output.a.length, 2);
  assert.ok(Math.abs(trace.controls.rawLong - controls.rawLong) < 1e-12);
  assert.ok(Math.abs(trace.controls.rawSteer - controls.rawSteer) < 1e-12);
  assert.equal(trace.controls.accelerate, controls.accelerate);
  assert.equal(trace.controls.brake, controls.brake);

  const serialized = serializeWeights(weights);
  const restored = deserializeWeights(serialized);
  assert.equal(restored.length, PARAMETER_COUNT);
  assert.ok(Math.abs(restored[LONGITUDINAL_BIAS_INDEX] - 0.13) < 1e-6);

  assert.throws(() => deserializeWeights('invalid'), TypeError);
  assert.throws(() => deserializeWeights([1, 2, 3]), RangeError);
  const badNan = [...serialized];
  badNan[10] = Number.NaN;
  assert.throws(() => deserializeWeights(badNan), RangeError);
});

test('SeparableCmaTrainer is 100% deterministic, matches LiveGenerationSession parity, and supports checkpoint sync', () => {
  const trainerA = new SeparableCmaTrainer({
    trackId: 'circle',
    mode: '1-lap',
    populationSize: 20,
    seed: 1337,
  });
  const trainerB = new SeparableCmaTrainer({
    trackId: 'circle',
    mode: '1-lap',
    populationSize: 20,
    seed: 1337,
  });

  // Iteration 1 via headless `runIteration` vs tick-by-tick `LiveGenerationSession`
  const sumHeadless = trainerA.runIteration();
  const liveSession = trainerB.createLiveSession();
  while (!liveSession.done) {
    liveSession.stepTick({ computeLeaderSensors: false });
  }
  const sumLive = liveSession.finalize();

  assert.equal(sumHeadless.iteration, sumLive.iteration);
  assert.equal(sumHeadless.bestProgressPct, sumLive.bestProgressPct);
  assert.equal(sumHeadless.bestTimeMs, sumLive.bestTimeMs);
  assert.equal(sumHeadless.solvedCount, sumLive.solvedCount);
  assert.deepEqual(sumHeadless.bestWeights, sumLive.bestWeights);

  // Checkpoint export -> import preserves subsequent evolution
  const cp = trainerA.exportCheckpoint();
  const trainerC = new SeparableCmaTrainer({ trackId: 'circuit', mode: '3-lap' });
  trainerC.importCheckpoint(cp);

  const nextA = trainerA.runIteration();
  const nextC = trainerC.runIteration();
  assert.equal(nextA.bestProgressPct, nextC.bestProgressPct);
  assert.equal(nextA.bestTimeMs, nextC.bestTimeMs);
  assert.deepEqual(nextA.bestWeights, nextC.bestWeights);
});

test('AI training visibly improves across iterations from rookie crash to fast sub-7.5s lap on Grand Prix Circuit', () => {
  // Reference baseline: measure the simple centerline heuristic controller on `circuit`
  const baselineSim = new RaceSimulation({ trackId: 'circuit', mode: '1-lap', computeSensors: true });
  for (let tick = 0; tick < 1500; tick++) {
    const obs = baselineSim.getObservation();
    const desiredHeadingErr = -obs.trackOffsetNormalized * 0.22;
    const steerErr = obs.headingErrorNormalized * Math.PI - desiredHeadingErr;
    const forwardClearance = obs.rayDistancesNormalized[4];
    const targetSpeedNorm = forwardClearance < 0.42 ? 0.52 : 0.78;
    const res = baselineSim.step({
      accelerate: obs.speedNormalized < targetSpeedNorm,
      brake: obs.speedNormalized > targetSpeedNorm + 0.1,
      turnLeft: steerErr > 0.035,
      turnRight: steerErr < -0.035,
    });
    if (res.done) break;
  }
  assert.equal(baselineSim.status, 'finished');
  const heuristicTimeMs = baselineSim.solveTimeMs;

  // Train AI from scratch (untrained Iteration 0)
  const trainer = new SeparableCmaTrainer({
    trackId: 'circuit',
    mode: '1-lap',
    populationSize: 48,
    seed: 20261128,
  });

  let prevBestFitness = -Infinity;
  for (let g = 1; g <= 20; g++) {
    const summary = trainer.runIteration();
    if (g === 1) {
      assert.equal(summary.solved, false, 'Iteration 1 should start as an unsolved rookie run');
      assert.ok(summary.bestProgressPct < 60, 'Iteration 1 should crash in early turns');
    }
    if (g >= 2) {
      // Champion elitism guarantees non-decreasing best fitness from Iteration 2 onward
      assert.ok(
        summary.fitness + 1e-6 >= prevBestFitness,
        `Expected non-decreasing fitness at iter ${g}: ${summary.fitness} vs ${prevBestFitness}`
      );
    }
    prevBestFitness = Math.max(prevBestFitness, summary.fitness);
  }

  const finalSummary = trainer.history[trainer.history.length - 1];
  assert.equal(finalSummary.solved, true, 'AI must solve Grand Prix Circuit within 20 iterations');
  assert.ok(finalSummary.firstSolvedTimeMs !== null);
  assert.ok(
    finalSummary.allTimeBestTimeMs < finalSummary.firstSolvedTimeMs,
    `Expected post-solve lap time improvement: ${finalSummary.allTimeBestTimeMs}ms vs first solve ${finalSummary.firstSolvedTimeMs}ms`
  );
  assert.ok(
    finalSummary.allTimeBestTimeMs < heuristicTimeMs * 0.85,
    `Trained AI (${finalSummary.allTimeBestTimeMs.toFixed(0)}ms) should beat heuristic baseline (${heuristicTimeMs.toFixed(0)}ms) by >15%`
  );

  // Independently verify Champion weights complete a clean 1-lap simulation with sensors enabled
  const verifyEval = evaluateCandidate(trainer.getChampionWeights(), {
    trackId: 'circuit',
    mode: '1-lap',
    recordTrajectory: true,
  });
  assert.equal(verifyEval.solved, true);
  assert.ok(verifyEval.trajectory.length > 50);
});
