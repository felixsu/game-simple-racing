/**
 * 2D Raycast distance sensors against inner & outer circuit boundaries.
 * Provides normalized [0..1] wall-distance observations for future AI agents
 * and optional visual sensor debugging in the browser HUD.
 */

export const SENSOR_ANGLES = Object.freeze([
  -Math.PI / 2, // -90 deg (Left)
  -Math.PI / 3, // -60 deg
  -(2 * Math.PI) / 9, // -40 deg
  -Math.PI / 9, // -20 deg
  0, // 0 deg (Straight ahead)
  Math.PI / 9, // +20 deg
  (2 * Math.PI) / 9, // +40 deg
  Math.PI / 3, // +60 deg
  Math.PI / 2, // +90 deg (Right)
]);

export const SENSOR_MAX_RANGE = 320;

/**
 * Casts all 9 rays from `(car.x, car.y)` relative to `car.heading` against track walls.
 */
export function castCarSensors(track, car, maxRange = SENSOR_MAX_RANGE) {
  const ox = car.x;
  const oy = car.y;
  const wallCount = track.segmentCount * 2;
  const wX1 = track.wallX1;
  const wY1 = track.wallY1;
  const wX2 = track.wallX2;
  const wY2 = track.wallY2;

  const rayCount = SENSOR_ANGLES.length;
  const rays = new Array(rayCount);
  const normalizedDistances = new Array(rayCount);

  for (let r = 0; r < rayCount; r++) {
    const worldAngle = car.heading + SENSOR_ANGLES[r];
    const dx = Math.cos(worldAngle);
    const dy = Math.sin(worldAngle);

    let minT = maxRange;

    // Bounding box of the ray segment for fast rejection
    const endX = ox + dx * maxRange;
    const endY = oy + dy * maxRange;
    const rayMinX = ox < endX ? ox : endX;
    const rayMaxX = ox > endX ? ox : endX;
    const rayMinY = oy < endY ? oy : endY;
    const rayMaxY = oy > endY ? oy : endY;

    for (let i = 0; i < wallCount; i++) {
      const x1 = wX1[i];
      const x2 = wX2[i];
      if ((x1 < rayMinX && x2 < rayMinX) || (x1 > rayMaxX && x2 > rayMaxX)) {
        continue;
      }
      const y1 = wY1[i];
      const y2 = wY2[i];
      if ((y1 < rayMinY && y2 < rayMinY) || (y1 > rayMaxY && y2 > rayMaxY)) {
        continue;
      }

      const sx = x2 - x1;
      const sy = y2 - y1;
      const denom = dx * sy - dy * sx;
      if (denom > -1e-9 && denom < 1e-9) continue;

      const qpx = x1 - ox;
      const qpy = y1 - oy;
      const t = (qpx * sy - qpy * sx) / denom;
      if (t >= 0 && t < minT) {
        const u = (qpx * dy - qpy * dx) / denom;
        if (u >= 0 && u <= 1) {
          minT = t;
        }
      }
    }

    const norm = minT / maxRange;
    normalizedDistances[r] = norm;
    rays[r] = {
      relativeAngle: SENSOR_ANGLES[r],
      worldAngle,
      distance: minT,
      normalized: norm,
      hitX: ox + dx * minT,
      hitY: oy + dy * minT,
    };
  }

  return {
    maxRange,
    rays,
    normalizedDistances,
  };
}

/**
 * Fast zero-object-allocation variant of `castCarSensors` for headless AI rollouts.
 * Writes normalized [0..1] wall distances into `out` matching `castCarSensors(...).normalizedDistances`.
 */
export function castCarSensorDistances(
  track,
  car,
  maxRange = SENSOR_MAX_RANGE,
  out = new Float64Array(SENSOR_ANGLES.length)
) {
  const ox = car.x;
  const oy = car.y;
  const wallCount = track.segmentCount * 2;
  const wX1 = track.wallX1;
  const wY1 = track.wallY1;
  const wX2 = track.wallX2;
  const wY2 = track.wallY2;
  const rayCount = SENSOR_ANGLES.length;

  for (let r = 0; r < rayCount; r++) {
    const worldAngle = car.heading + SENSOR_ANGLES[r];
    const dx = Math.cos(worldAngle);
    const dy = Math.sin(worldAngle);

    let minT = maxRange;

    const endX = ox + dx * maxRange;
    const endY = oy + dy * maxRange;
    const rayMinX = ox < endX ? ox : endX;
    const rayMaxX = ox > endX ? ox : endX;
    const rayMinY = oy < endY ? oy : endY;
    const rayMaxY = oy > endY ? oy : endY;

    for (let i = 0; i < wallCount; i++) {
      const x1 = wX1[i];
      const x2 = wX2[i];
      if ((x1 < rayMinX && x2 < rayMinX) || (x1 > rayMaxX && x2 > rayMaxX)) {
        continue;
      }
      const y1 = wY1[i];
      const y2 = wY2[i];
      if ((y1 < rayMinY && y2 < rayMinY) || (y1 > rayMaxY && y2 > rayMaxY)) {
        continue;
      }

      const sx = x2 - x1;
      const sy = y2 - y1;
      const denom = dx * sy - dy * sx;
      if (denom > -1e-9 && denom < 1e-9) continue;

      const qpx = x1 - ox;
      const qpy = y1 - oy;
      const t = (qpx * sy - qpy * sx) / denom;
      if (t >= 0 && t < minT) {
        const u = (qpx * dy - qpy * dx) / denom;
        if (u >= 0 && u <= 1) {
          minT = t;
        }
      }
    }

    out[r] = minT / maxRange;
  }

  return out;
}
