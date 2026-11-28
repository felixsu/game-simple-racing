/**
 * Deterministic 2D top-view car physics (arcade-grip + realistic cornering slip)
 * and 8-point perimeter hitbox calculation.
 */

export const CAR_CONFIG = Object.freeze({
  length: 34,
  width: 18,
  halfLength: 17,
  halfWidth: 9,
  maxSpeed: 400, // px/s (~240 km/h display scale)
  acceleration: 330, // px/s^2
  brakeDecel: 590, // px/s^2 (decelerates forward motion to 0, no reverse)
  rollingDecel: 42, // px/s^2 natural coasting slowdown
  aeroDrag: 0.34, // proportional drag coefficient (1/s)
  maxSteerRate: 3.15, // rad/s peak steering rate
  minFullSteerSpeed: 55, // px/s needed to reach full steering authority
  highSpeedSteerTaper: 0.28, // slight steering reduction at v_max
  lateralGripAccel: 615, // px/s^2 lateral tire grip cap (exceeding causes cornering drift!)
  slipSpeedScrub: 0.32, // longitudinal speed scrubbed per unit lateral slip
  skidSlipThreshold: 38, // px/s lateral slip speed at which tires leave skid marks
});

/**
 * Normalizes an angle in radians into [-PI, PI).
 */
export function wrapAngle(angle) {
  let a = (angle + Math.PI) % (Math.PI * 2);
  if (a < 0) a += Math.PI * 2;
  return a - Math.PI;
}

/**
 * Creates a fresh car state positioned on the track spawn point.
 */
export function createCarState(spawn) {
  return {
    x: spawn.x,
    y: spawn.y,
    heading: spawn.heading,
    vx: 0,
    vy: 0,
    speed: 0,
    forwardSpeed: 0,
    lateralSpeed: 0,
    angularVelocity: 0,
    steerInput: 0,
    throttling: false,
    braking: false,
    drifting: false,
  };
}

/**
 * Advances car physics by one fixed timestep `dt` (seconds) and returns a new car state.
 */
export function stepCarPhysics(car, controls = {}, dt) {
  const accelPressed = Boolean(controls.accelerate);
  const brakePressed = Boolean(controls.brake);
  const leftPressed = Boolean(controls.turnLeft);
  const rightPressed = Boolean(controls.turnRight);

  const steerInput = (rightPressed ? 1 : 0) - (leftPressed ? 1 : 0);

  // Decompose current world velocity along current body axes
  const cosH = Math.cos(car.heading);
  const sinH = Math.sin(car.heading);
  let vFwd = car.vx * cosH + car.vy * sinH;
  let vLat = -car.vx * sinH + car.vy * cosH;

  // Longitudinal dynamics (forward only; braking stops cleanly at 0)
  if (accelPressed) {
    vFwd += CAR_CONFIG.acceleration * dt;
  }
  if (brakePressed && vFwd > 0) {
    vFwd = Math.max(0, vFwd - CAR_CONFIG.brakeDecel * dt);
  }

  // Rolling friction + aerodynamic drag
  vFwd -= vFwd * CAR_CONFIG.aeroDrag * dt;
  if (!accelPressed && vFwd > 0) {
    vFwd = Math.max(0, vFwd - CAR_CONFIG.rollingDecel * dt);
  }
  vFwd = Math.max(0, Math.min(CAR_CONFIG.maxSpeed, vFwd));

  // Speed-dependent steering authority (no spinning in place at speed = 0)
  const currentSpeed = Math.hypot(vFwd, vLat);
  const lowSpeedFactor = Math.min(1, currentSpeed / CAR_CONFIG.minFullSteerSpeed);
  const highSpeedFactor = 1 - CAR_CONFIG.highSpeedSteerTaper * Math.min(1, vFwd / CAR_CONFIG.maxSpeed);
  const angularVelocity =
    steerInput * CAR_CONFIG.maxSteerRate * lowSpeedFactor * highSpeedFactor;

  const nextHeading = wrapAngle(car.heading + angularVelocity * dt);

  // Reconstruct world velocity prior to new-frame tire lateral impulse,
  // then project onto the rotated body frame so turning naturally induces centrifugal lateral load
  const preVx = cosH * vFwd - sinH * vLat;
  const preVy = sinH * vFwd + cosH * vLat;

  const cosNext = Math.cos(nextHeading);
  const sinNext = Math.sin(nextHeading);
  let nextFwd = Math.max(0, preVx * cosNext + preVy * sinNext);
  let nextLat = -preVx * sinNext + preVy * cosNext;

  // Bounded lateral tire grip impulse: smooth cornering grips cleanly,
  // while overspeeding into a tight corner exceeds maxLatDelta and drifts wide!
  const maxLatDelta = CAR_CONFIG.lateralGripAccel * dt;
  if (Math.abs(nextLat) <= maxLatDelta) {
    nextLat = 0;
  } else {
    nextLat -= Math.sign(nextLat) * maxLatDelta;
  }

  // Sliding sideways scrubs a small amount of forward speed (rewards clean slow-in/fast-out lines)
  if (Math.abs(nextLat) > 1) {
    nextFwd = Math.max(0, nextFwd - Math.abs(nextLat) * CAR_CONFIG.slipSpeedScrub * dt);
  }

  const nextVx = cosNext * nextFwd - sinNext * nextLat;
  const nextVy = sinNext * nextFwd + cosNext * nextLat;
  const nextX = car.x + nextVx * dt;
  const nextY = car.y + nextVy * dt;
  const nextSpeed = Math.hypot(nextVx, nextVy);

  return {
    x: nextX,
    y: nextY,
    heading: nextHeading,
    vx: nextVx,
    vy: nextVy,
    speed: nextSpeed,
    forwardSpeed: nextFwd,
    lateralSpeed: nextLat,
    angularVelocity,
    steerInput,
    throttling: accelPressed,
    braking: brakePressed,
    drifting: Math.abs(nextLat) >= CAR_CONFIG.skidSlipThreshold && nextSpeed > 80,
  };
}

/**
 * Returns 8 perimeter points on the car's oriented bounding box in world coordinates:
 * 4 corners + 4 edge midpoints (prevents inner-curb chord sagitta pass-through).
 */
export function getCarPerimeterPoints(car) {
  const cosH = Math.cos(car.heading);
  const sinH = Math.sin(car.heading);
  const hl = CAR_CONFIG.halfLength;
  const hw = CAR_CONFIG.halfWidth;

  const fx = cosH * hl;
  const fy = sinH * hl;
  const rx = -sinH * hw;
  const ry = cosH * hw;

  const cx = car.x;
  const cy = car.y;

  return [
    { x: cx + fx + rx, y: cy + fy + ry }, // Front-Right corner
    { x: cx + fx - rx, y: cy + fy - ry }, // Front-Left corner
    { x: cx - fx + rx, y: cy - fy + ry }, // Rear-Right corner
    { x: cx - fx - rx, y: cy - fy - ry }, // Rear-Left corner
    { x: cx + fx, y: cy + fy }, // Front nose midpoint
    { x: cx - fx, y: cy - fy }, // Rear tail midpoint
    { x: cx + rx, y: cy + ry }, // Right flank midpoint
    { x: cx - rx, y: cy - ry }, // Left flank midpoint
  ];
}
