import assert from 'node:assert/strict';
import test from 'node:test';

import { CAR_CONFIG, createCarState, stepCarPhysics, wrapAngle } from '../src/engine/car.js';
import { FIXED_DT, RaceSimulation } from '../src/engine/simulation.js';
import { TRACK_PRESETS, createTrack, queryTrackPoint } from '../src/engine/tracks.js';

test('Track presets build valid, non-self-intersecting closed loops within world bounds', () => {
  for (const trackId of Object.keys(TRACK_PRESETS)) {
    const track = createTrack(trackId);
    assert.equal(track.id, trackId);
    assert.equal(track.segmentCount, 320);
    assert.ok(track.totalLength > 1200, `${trackId} should have realistic circuit length`);

    for (let i = 0; i < track.segmentCount; i++) {
      const inner = track.innerWall[i];
      const outer = track.outerWall[i];
      assert.ok(
        outer.x > 25 && outer.x < track.worldWidth - 25,
        `${trackId} outer wall x out of safe margin at ${i}: ${outer.x}`
      );
      assert.ok(
        outer.y > 25 && outer.y < track.worldHeight - 25,
        `${trackId} outer wall y out of safe margin at ${i}: ${outer.y}`
      );

      // Verify local radius of curvature exceeds halfWidth so inner curbs never fold/self-intersect
      const prevT = track.tangents[(i - 1 + track.segmentCount) % track.segmentCount];
      const nextT = track.tangents[(i + 1) % track.segmentCount];
      const dTheta = Math.abs(
        wrapAngle(Math.atan2(nextT.y, nextT.x) - Math.atan2(prevT.y, prevT.x))
      );
      const ds = (2 * track.totalLength) / track.segmentCount;
      if (dTheta > 1e-5) {
        const radiusOfCurvature = ds / dTheta;
        assert.ok(
          radiusOfCurvature > track.halfWidth * 1.35,
          `${trackId} curvature too tight at segment ${i}: R=${radiusOfCurvature.toFixed(1)} vs halfWidth=${track.halfWidth}`
        );
      }

      // Verify hint-accelerated query matches full-loop query identically (including shared-vertex ties)
      const sampleX = (inner.x + outer.x) * 0.5 + 7;
      const sampleY = (inner.y + outer.y) * 0.5 - 5;
      const fullQ = queryTrackPoint(track, sampleX, sampleY, null);
      const hintQ = queryTrackPoint(track, sampleX, sampleY, i);
      assert.ok(Math.abs(fullQ.distance - hintQ.distance) < 1e-9);
      const progDiff = Math.abs(
        ((fullQ.normalizedProgress - hintQ.normalizedProgress + 1.5) % 1) - 0.5
      );
      assert.ok(progDiff < 1e-6);
    }
  }
});

test('Car controls obey accelerate, brake-to-zero, no stationary spin, symmetric steering, and high-speed slip', () => {
  const spawn = { x: 550, y: 575, heading: 0 };

  // 1. Stationary car cannot pivot in place
  let stationary = createCarState(spawn);
  stationary = stepCarPhysics(stationary, { turnLeft: true }, FIXED_DT);
  assert.equal(stationary.heading, 0);
  assert.equal(stationary.speed, 0);

  // 2. Accelerate increases speed; brake decelerates cleanly down to 0 (no reverse)
  let car = createCarState(spawn);
  for (let i = 0; i < 60; i++) {
    car = stepCarPhysics(car, { accelerate: true }, FIXED_DT);
  }
  assert.ok(car.forwardSpeed > 200, 'Car should accelerate rapidly');

  for (let i = 0; i < 90; i++) {
    car = stepCarPhysics(car, { brake: true }, FIXED_DT);
  }
  assert.equal(car.forwardSpeed, 0, 'Brake should stop car cleanly at 0 without reversing');
  assert.equal(car.speed, 0);

  // 3. Left & Right steering are exact mirror images
  let leftCar = createCarState(spawn);
  let rightCar = createCarState(spawn);
  for (let i = 0; i < 30; i++) {
    leftCar = stepCarPhysics(leftCar, { accelerate: true, turnLeft: true }, FIXED_DT);
    rightCar = stepCarPhysics(rightCar, { accelerate: true, turnRight: true }, FIXED_DT);
  }
  assert.ok(leftCar.heading < -0.1, 'turnLeft should rotate heading counter-clockwise (< 0)');
  assert.ok(rightCar.heading > 0.1, 'turnRight should rotate heading clockwise (> 0)');
  assert.ok(Math.abs(leftCar.heading + rightCar.heading) < 1e-9, 'Steering must be symmetric');

  // 4. High-speed full-lock cornering induces lateral slip / drift
  let fastCar = createCarState(spawn);
  for (let i = 0; i < 150; i++) {
    fastCar = stepCarPhysics(fastCar, { accelerate: true }, FIXED_DT);
  }
  assert.ok(fastCar.forwardSpeed > CAR_CONFIG.maxSpeed * 0.85);
  for (let i = 0; i < 15; i++) {
    fastCar = stepCarPhysics(fastCar, { accelerate: true, turnLeft: true }, FIXED_DT);
  }
  assert.ok(
    Math.abs(fastCar.lateralSpeed) > CAR_CONFIG.skidSlipThreshold,
    `Expected high-speed turn to induce cornering slip, got lateralSpeed=${fastCar.lateralSpeed}`
  );
  assert.equal(fastCar.drifting, true);
});

test('Driving straight without turning crashes into the outer circuit wall (Game Over)', () => {
  for (const trackId of Object.keys(TRACK_PRESETS)) {
    const sim = new RaceSimulation({ trackId, mode: '1-lap' });
    let result;
    for (let step = 0; step < 300; step++) {
      result = sim.step({ accelerate: true });
      if (result.done) break;
    }
    assert.equal(result.done, true, `${trackId}: expected crash when never steering`);
    assert.equal(result.state.status, 'crashed');
    assert.ok(result.state.crashPoint !== null);
    assert.equal(result.state.completedLaps, 0);

    // Stepping after crash is a safe no-op
    const tickAtCrash = result.state.tickCount;
    const afterStep = sim.step({ accelerate: true, turnLeft: true });
    assert.equal(afterStep.state.tickCount, tickAtCrash);
    assert.equal(afterStep.state.status, 'crashed');
  }
});

test('All 3 circuits can be solved cleanly via discrete controls, and simulation is 100% deterministic', () => {
  // Simple closed-loop feedback driver using only observation features to verify solvability
  const chooseControls = (obs) => {
    // Steer toward centerline (`trackOffsetNormalized > 0` means right of centerline -> steer left)
    const desiredHeadingErr = -obs.trackOffsetNormalized * 0.22;
    const steerErr = obs.headingErrorNormalized * Math.PI - desiredHeadingErr;
    const turnLeft = steerErr > 0.035;
    const turnRight = steerErr < -0.035;

    // Look ahead using forward raycast distance (`rayDistancesNormalized[4]` is 0 deg straight ahead)
    const forwardClearance = obs.rayDistancesNormalized[4];
    const targetSpeedNorm = forwardClearance < 0.42 ? 0.52 : 0.78;
    const accelerate = obs.speedNormalized < targetSpeedNorm;
    const brake = obs.speedNormalized > targetSpeedNorm + 0.1;

    return { accelerate, brake, turnLeft, turnRight };
  };

  for (const trackId of Object.keys(TRACK_PRESETS)) {
    const simA = new RaceSimulation({ trackId, mode: '1-lap', computeSensors: true });
    const simB = new RaceSimulation({ trackId, mode: '1-lap', computeSensors: true });

    let resA;
    let resB;
    for (let tick = 0; tick < 1500; tick++) {
      const obs = simA.getObservation();
      const ctrl = chooseControls(obs);
      resA = simA.step(ctrl);
      resB = simB.step(ctrl);
      if (resA.done) break;
    }

    assert.equal(
      resA.state.status,
      'finished',
      `Expected clean 1-lap solve on ${trackId}, got status=${resA.state.status} at progress=${resA.state.totalProgress.toFixed(3)}`
    );
    assert.equal(resA.state.completedLaps, 1);
    assert.ok(resA.state.solveTimeMs > 2000 && resA.state.solveTimeMs < 25000);

    // Bit-for-bit determinism verification
    assert.equal(resA.state.solveTimeMs, resB.state.solveTimeMs);
    assert.equal(resA.state.car.x, resB.state.car.x);
    assert.equal(resA.state.car.y, resB.state.car.y);
    assert.deepEqual(
      resA.observation.rayDistancesNormalized,
      resB.observation.rayDistancesNormalized
    );
  }
});

test('Anti-cheat progress tracking prevents reverse start-line crossing from counting a lap', () => {
  const sim = new RaceSimulation({ trackId: 'circle', mode: '1-lap', computeSensors: false });

  // Advance forward slightly past start line
  for (let i = 0; i < 20; i++) {
    sim.step({ accelerate: true });
  }
  assert.ok(sim.totalProgress > 0 && sim.totalProgress < 0.05);

  // Flip heading backward inside the wide circular road and drive across the start/finish line in reverse direction
  sim.car.heading = wrapAngle(sim.car.heading + Math.PI);
  sim.car.vx = 0;
  sim.car.vy = 0;
  for (let i = 0; i < 45; i++) {
    sim.step({ accelerate: true });
  }
  assert.ok(sim.totalProgress < 0, 'Driving backward across start line must yield negative progress');
  assert.equal(sim.completedLaps, 0);

  // Flip forward again and cross start/finish line forward — still ~0 net laps, NOT 1 lap!
  sim.car.heading = wrapAngle(sim.car.heading + Math.PI);
  sim.car.vx = 0;
  sim.car.vy = 0;
  for (let i = 0; i < 45; i++) {
    sim.step({ accelerate: true });
  }
  assert.equal(sim.completedLaps, 0, 'Start-line oscillation must never grant a lap');
  assert.notEqual(sim.status, 'finished');
});

test('Headless simulation throughput supports fast AI training (>10,000 steps/sec with sensors)', () => {
  const sim = new RaceSimulation({ trackId: 'circuit', mode: 'endless', computeSensors: true });
  const steps = 2000;
  const startNs = process.hrtime.bigint();

  for (let i = 0; i < steps; i++) {
    const res = sim.step({ accelerate: true, turnLeft: i % 3 === 0 });
    if (res.done) sim.reset();
  }

  const elapsedSec = Number(process.hrtime.bigint() - startNs) / 1e9;
  const stepsPerSec = steps / elapsedSec;
  assert.ok(
    stepsPerSec > 10000,
    `Expected >10,000 headless steps/sec with raycast sensors, got ${Math.round(stepsPerSec)} steps/sec`
  );
});
