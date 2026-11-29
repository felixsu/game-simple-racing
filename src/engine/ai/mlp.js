/**
 * Deterministic zero-allocation Multi-Layer Perceptron policy (`23 -> 16 -> 8 -> 2`)
 * mapping normalized racing observations to discrete car controls.
 */

import { OBSERVATION_DIM } from './features.js';

export const LAYER_SIZES = Object.freeze([OBSERVATION_DIM, 16, 8, 2]);

export const PARAMETER_COUNT = (() => {
  let total = 0;
  for (let l = 0; l < LAYER_SIZES.length - 1; l++) {
    total += LAYER_SIZES[l] * LAYER_SIZES[l + 1] + LAYER_SIZES[l + 1];
  }
  return total; // 538 parameters
})();

// Output bias indices in the flat interleaved [weights..., bias] per-neuron layout:
// Output neuron 0 (`rawLong`): 8 weights + 1 bias -> bias is at PARAMETER_COUNT - (LAYER_SIZES[2] + 1) - 1 (528)
// Output neuron 1 (`rawSteer`): 8 weights + 1 bias -> bias is at PARAMETER_COUNT - 1 (537)
export const LONGITUDINAL_BIAS_INDEX = PARAMETER_COUNT - (LAYER_SIZES[2] + 1) - 1;
export const STEER_BIAS_INDEX = PARAMETER_COUNT - 1;

const hiddenScratch1 = new Float64Array(LAYER_SIZES[1]);
const hiddenScratch2 = new Float64Array(LAYER_SIZES[2]);
const outputScratch = new Float64Array(LAYER_SIZES[3]);

/**
 * Creates a fresh untrained mean parameter vector.
 * All weights start at 0 except a modest forward throttle bias (+0.45) so Iteration 1
 * candidates launch off the grid instead of sitting motionless at tick 0.
 */
export function createInitialMeanWeights() {
  const weights = new Float64Array(PARAMETER_COUNT);
  weights[LONGITUDINAL_BIAS_INDEX] = 0.13;
  weights[STEER_BIAS_INDEX] = 0.0;
  return weights;
}

/**
 * Evaluates the MLP forward pass into `out` (`[rawLong, rawSteer]` in `(-1, 1)`).
 */
export function forwardPolicy(weights, features, out = outputScratch) {
  const n0 = LAYER_SIZES[0]; // 23
  const n1 = LAYER_SIZES[1]; // 16
  const n2 = LAYER_SIZES[2]; // 8
  const n3 = LAYER_SIZES[3]; // 2

  let offset = 0;

  // Layer 0 -> 1
  for (let j = 0; j < n1; j++) {
    let sum = 0;
    for (let i = 0; i < n0; i++) {
      sum += weights[offset + i] * features[i];
    }
    offset += n0;
    sum += weights[offset++]; // bias
    hiddenScratch1[j] = Math.tanh(sum);
  }

  // Layer 1 -> 2
  for (let j = 0; j < n2; j++) {
    let sum = 0;
    for (let i = 0; i < n1; i++) {
      sum += weights[offset + i] * hiddenScratch1[i];
    }
    offset += n1;
    sum += weights[offset++]; // bias
    hiddenScratch2[j] = Math.tanh(sum);
  }

  // Layer 2 -> 3 (output)
  for (let j = 0; j < n3; j++) {
    let sum = 0;
    for (let i = 0; i < n2; i++) {
      sum += weights[offset + i] * hiddenScratch2[i];
    }
    offset += n2;
    sum += weights[offset++]; // bias
    out[j] = Math.tanh(sum);
  }

  return out;
}

/**
 * Computes discrete car controls `{ accelerate, brake, turnLeft, turnRight }` from policy weights.
 */
export function selectControls(weights, features) {
  const raw = forwardPolicy(weights, features, outputScratch);
  const rawLong = raw[0];
  const rawSteer = raw[1];

  return {
    accelerate: rawLong > 0.1,
    brake: rawLong < -0.2,
    turnLeft: rawSteer < -0.12,
    turnRight: rawSteer > 0.12,
    rawLong,
    rawSteer,
  };
}

/**
 * Full transparent forward-pass trace returning every neuron's weighted sum `z`,
 * `tanh(z)` activation, incoming weight slice, and bias for the Live Brain Inspector UI.
 */
export function inspectPolicyForward(weights, features) {
  const n0 = LAYER_SIZES[0]; // 23
  const n1 = LAYER_SIZES[1]; // 16
  const n2 = LAYER_SIZES[2]; // 8
  const n3 = LAYER_SIZES[3]; // 2

  let offset = 0;

  const h1Z = new Float64Array(n1);
  const h1A = new Float64Array(n1);
  const h1B = new Float64Array(n1);
  const h1W = new Array(n1);

  for (let j = 0; j < n1; j++) {
    const rowW = weights.slice(offset, offset + n0);
    let sum = 0;
    for (let i = 0; i < n0; i++) {
      sum += rowW[i] * features[i];
    }
    offset += n0;
    const b = weights[offset++];
    const z = sum + b;
    h1W[j] = rowW;
    h1B[j] = b;
    h1Z[j] = z;
    h1A[j] = Math.tanh(z);
  }

  const h2Z = new Float64Array(n2);
  const h2A = new Float64Array(n2);
  const h2B = new Float64Array(n2);
  const h2W = new Array(n2);

  for (let j = 0; j < n2; j++) {
    const rowW = weights.slice(offset, offset + n1);
    let sum = 0;
    for (let i = 0; i < n1; i++) {
      sum += rowW[i] * h1A[i];
    }
    offset += n1;
    const b = weights[offset++];
    const z = sum + b;
    h2W[j] = rowW;
    h2B[j] = b;
    h2Z[j] = z;
    h2A[j] = Math.tanh(z);
  }

  const outZ = new Float64Array(n3);
  const outA = new Float64Array(n3);
  const outB = new Float64Array(n3);
  const outW = new Array(n3);

  for (let j = 0; j < n3; j++) {
    const rowW = weights.slice(offset, offset + n2);
    let sum = 0;
    for (let i = 0; i < n2; i++) {
      sum += rowW[i] * h2A[i];
    }
    offset += n2;
    const b = weights[offset++];
    const z = sum + b;
    outW[j] = rowW;
    outB[j] = b;
    outZ[j] = z;
    outA[j] = Math.tanh(z);
  }

  const rawLong = outA[0];
  const rawSteer = outA[1];

  return {
    features: Float64Array.from(features),
    hidden1: { z: h1Z, a: h1A, biases: h1B, weights: h1W },
    hidden2: { z: h2Z, a: h2A, biases: h2B, weights: h2W },
    output: { z: outZ, a: outA, biases: outB, weights: outW },
    controls: {
      accelerate: rawLong > 0.1,
      brake: rawLong < -0.2,
      turnLeft: rawSteer < -0.12,
      turnRight: rawSteer > 0.12,
      rawLong,
      rawSteer,
    },
  };
}

/**
 * Converts a `Float64Array` weight vector into a compact rounded plain JS number array for JSON/Worker transfer.
 */
export function serializeWeights(weights) {
  const arr = new Array(PARAMETER_COUNT);
  for (let i = 0; i < PARAMETER_COUNT; i++) {
    arr[i] = Number(weights[i].toFixed(6));
  }
  return arr;
}

/**
 * Validates and converts an untrusted/serialized array into a `Float64Array(PARAMETER_COUNT)`.
 */
export function deserializeWeights(input) {
  if (!Array.isArray(input) && !(input instanceof Float64Array)) {
    throw new TypeError('Invalid weights container');
  }
  if (input.length !== PARAMETER_COUNT) {
    throw new RangeError(`Expected ${PARAMETER_COUNT} weights, received ${input.length}`);
  }
  const out = new Float64Array(PARAMETER_COUNT);
  for (let i = 0; i < PARAMETER_COUNT; i++) {
    const val = Number(input[i]);
    if (!Number.isFinite(val) || Math.abs(val) > 1e4) {
      throw new RangeError(`Invalid weight value at index ${i}`);
    }
    out[i] = val;
  }
  return out;
}
