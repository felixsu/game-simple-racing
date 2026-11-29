/**
 * Physics-informed 23-dimensional AI observation extractor.
 * Combines ego kinematics (speed, v^2 kinetic load, lateral slip, yaw rate),
 * cross-track offset & radial curb velocity, heading alignment, 9 wall-proximity rays,
 * and 6 multi-horizon track tangent lookaheads so policies can see through S-bends
 * and execute precise Out-In-Out braking and apex clipping.
 */

import { CAR_CONFIG, wrapAngle } from '../car.js';
import { SENSOR_ANGLES, SENSOR_MAX_RANGE, castCarSensorDistances } from '../sensors.js';

export const LOOKAHEAD_DISTANCES = Object.freeze([45, 95, 160, 240, 340, 460]);
export const RAY_COUNT = SENSOR_ANGLES.length; // 9
export const OBSERVATION_DIM = 8 + RAY_COUNT + LOOKAHEAD_DISTANCES.length; // 23

export const FEATURE_METADATA = Object.freeze([
  { index: 0, code: 'v_fwd', group: 'Kinematics', range: '[0, 1]', formula: 'v_fwd / 400', description: 'Forward speed (0 to 240 km/h)' },
  { index: 1, code: 'v_fwd²', group: 'Kinematics', range: '[0, 1]', formula: '(v_fwd / 400)²', description: 'Quadratic kinetic energy (braking & v²/R load)' },
  { index: 2, code: 'v_lat', group: 'Kinematics', range: '[-1, 1]', formula: 'clamp(v_lat / 100)', description: 'Sideways tire slip / drift velocity' },
  { index: 3, code: 'yaw_rate', group: 'Kinematics', range: '[-1, 1]', formula: 'clamp(ω / 3.15)', description: 'Angular steering rotation rate' },
  { index: 4, code: 'offset', group: 'Curb Alignment', range: '[-1, 1]', formula: 'clamp(d_center / halfW)', description: 'Cross-track offset (-1 inner, +1 outer curb)' },
  { index: 5, code: 'v_radial', group: 'Curb Alignment', range: '[-1, 1]', formula: 'clamp(v_perp / 200)', description: 'Approach speed toward outer (+) or inner (-) curb' },
  { index: 6, code: 'sin(θ_e)', group: 'Curb Alignment', range: '[-1, 1]', formula: 'sin(θ_car - θ_track)', description: 'Signed heading angle error vs. centerline' },
  { index: 7, code: 'cos(θ_e)', group: 'Curb Alignment', range: '[-1, 1]', formula: 'cos(θ_car - θ_track)', description: 'Forward alignment (+1 aligned, -1 reversed)' },
  { index: 8, code: 'ray_-90°', group: 'Wall Rays', range: '[0, 1]', formula: '1 - d(-90°)/320', description: 'Left 90° wall proximity (0 clear, 1 hit)' },
  { index: 9, code: 'ray_-60°', group: 'Wall Rays', range: '[0, 1]', formula: '1 - d(-60°)/320', description: 'Front-left 60° wall proximity' },
  { index: 10, code: 'ray_-40°', group: 'Wall Rays', range: '[0, 1]', formula: '1 - d(-40°)/320', description: 'Front-left 40° wall proximity' },
  { index: 11, code: 'ray_-20°', group: 'Wall Rays', range: '[0, 1]', formula: '1 - d(-20°)/320', description: 'Front-left 20° wall proximity' },
  { index: 12, code: 'ray_0°', group: 'Wall Rays', range: '[0, 1]', formula: '1 - d(0°)/320', description: 'Straight-ahead wall proximity' },
  { index: 13, code: 'ray_+20°', group: 'Wall Rays', range: '[0, 1]', formula: '1 - d(+20°)/320', description: 'Front-right 20° wall proximity' },
  { index: 14, code: 'ray_+40°', group: 'Wall Rays', range: '[0, 1]', formula: '1 - d(+40°)/320', description: 'Front-right 40° wall proximity' },
  { index: 15, code: 'ray_+60°', group: 'Wall Rays', range: '[0, 1]', formula: '1 - d(+60°)/320', description: 'Front-right 60° wall proximity' },
  { index: 16, code: 'ray_+90°', group: 'Wall Rays', range: '[0, 1]', formula: '1 - d(+90°)/320', description: 'Right 90° wall proximity' },
  { index: 17, code: 'look_45', group: 'Lookahead', range: '[-1, 1]', formula: 'Δθ(+45px) / (π/2)', description: 'Track turn +45px ahead (- left, + right)' },
  { index: 18, code: 'look_95', group: 'Lookahead', range: '[-1, 1]', formula: 'Δθ(+95px) / (π/2)', description: 'Near-apex turn +95px ahead' },
  { index: 19, code: 'look_160', group: 'Lookahead', range: '[-1, 1]', formula: 'Δθ(+160px) / (π/2)', description: 'Corner-entry turn +160px ahead' },
  { index: 20, code: 'look_240', group: 'Lookahead', range: '[-1, 1]', formula: 'Δθ(+240px) / (π/2)', description: 'Mid S-bend turn +240px ahead' },
  { index: 21, code: 'look_340', group: 'Lookahead', range: '[-1, 1]', formula: 'Δθ(+340px) / (π/2)', description: 'Braking-zone turn +340px ahead' },
  { index: 22, code: 'look_460', group: 'Lookahead', range: '[-1, 1]', formula: 'Δθ(+460px) / (π/2)', description: 'Far-horizon turn +460px ahead' },
]);

const sharedRayScratch = new Float64Array(RAY_COUNT);

function clampUnit(value) {
  if (value < -1) return -1;
  if (value > 1) return 1;
  return value;
}

/**
 * Populates a 23-element `Float64Array` observation vector from a `RaceSimulation` instance.
 */
export function extractPolicyFeatures(sim, out = new Float64Array(OBSERVATION_DIM)) {
  const car = sim.car;
  const track = sim.track;

  const fwdNorm = car.forwardSpeed / CAR_CONFIG.maxSpeed;
  out[0] = fwdNorm;
  out[1] = fwdNorm * fwdNorm; // Quadratic energy term matching braking & v^2/R cornering physics
  out[2] = clampUnit(car.lateralSpeed / 100);
  out[3] = clampUnit(car.angularVelocity / CAR_CONFIG.maxSteerRate);
  out[4] = clampUnit(sim.signedTrackOffset / track.halfWidth);

  // Right-hand track normal points toward outer curb: (nx, ny) = (-ty, tx)
  const nx = -sim.trackTangentY;
  const ny = sim.trackTangentX;
  const radialVel = car.vx * nx + car.vy * ny;
  out[5] = clampUnit(radialVel / 200);

  const trackHeading = Math.atan2(sim.trackTangentY, sim.trackTangentX);
  const headingErr = wrapAngle(car.heading - trackHeading);
  out[6] = Math.sin(headingErr);
  out[7] = Math.cos(headingErr);

  // 9 wall proximity features: 0.0 when open (>= maxRange), rising to 1.0 right at lethal curb
  if (sim.sensors && sim.sensors.normalizedDistances) {
    const dists = sim.sensors.normalizedDistances;
    for (let r = 0; r < RAY_COUNT; r++) {
      out[8 + r] = 1 - dists[r];
    }
  } else {
    castCarSensorDistances(track, car, SENSOR_MAX_RANGE, sharedRayScratch);
    for (let r = 0; r < RAY_COUNT; r++) {
      out[8 + r] = 1 - sharedRayScratch[r];
    }
  }

  // 6 multi-horizon relative track tangent angles ahead along the circuit centerline
  const N = track.segmentCount;
  const segPerPx = N / track.totalLength;
  const baseIdx = sim.nearestSegmentIndex;
  const tangents = track.tangents;
  const invHalfPi = 1 / (Math.PI * 0.5);

  for (let k = 0; k < LOOKAHEAD_DISTANCES.length; k++) {
    const segOffset = Math.round(LOOKAHEAD_DISTANCES[k] * segPerPx);
    const t = tangents[(baseIdx + segOffset) % N];
    const futureHeading = Math.atan2(t.y, t.x);
    const relAngle = wrapAngle(futureHeading - car.heading);
    out[17 + k] = clampUnit(relAngle * invHalfPi);
  }

  return out;
}
