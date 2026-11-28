/**
 * Closed-loop 2D racing circuit geometry, presets, and spatial queries.
 * Pure ES Module — zero DOM dependencies so Node.js AI runners and browsers share identical math.
 */

export const WORLD_WIDTH = 1100;
export const WORLD_HEIGHT = 720;
const DEFAULT_SEGMENTS = 320;

/**
 * Track preset definitions inside the 1100x720 world coordinate space.
 * Counter-clockwise screen layout starting on the bottom straight facing East (heading = 0):
 * - Driver's LEFT is inward (-y on bottom straight)
 * - Driver's RIGHT is outward (+y on bottom straight)
 */
export const TRACK_PRESETS = Object.freeze({
  circuit: {
    id: 'circuit',
    name: 'Grand Prix Circuit',
    description: 'Varied left & right corners, fast sweeper, infield S-bend, and tight hairpin.',
    halfWidth: 48,
    kind: 'spline',
    // Closed control loop ordered counter-clockwise starting near bottom Start/Finish straight
    controlPoints: [
      { x: 550, y: 585 }, // Start/Finish on flat bottom straight
      { x: 760, y: 585 }, // Fast straight into Turn 1 braking zone
      { x: 930, y: 515 }, // Turn 1 entry (sweeping left)
      { x: 965, y: 355 }, // Eastern apex
      { x: 905, y: 195 }, // Turn 2 exit
      { x: 790, y: 130 }, // North-East wide crest
      { x: 675, y: 168 }, // Infield S-bend entry
      { x: 550, y: 220 }, // Infield right-hand apex
      { x: 425, y: 168 }, // Infield S-bend exit
      { x: 310, y: 130 }, // North-West wide crest
      { x: 185, y: 195 }, // Western turn entry
      { x: 140, y: 355 }, // Western sweeper apex
      { x: 195, y: 515 }, // Final corner entry
      { x: 355, y: 585 }, // Bottom straight launch
    ],
  },
  circle: {
    id: 'circle',
    name: 'Circular Ring',
    description: 'Pure concentric circular circuit for clean baseline control and pace.',
    halfWidth: 52,
    kind: 'circle',
    cx: 550,
    cy: 360,
    radius: 245,
  },
  oval: {
    id: 'oval',
    name: 'Speedway Oval',
    description: 'High-speed twin straights connected by sweeping 180-degree turns.',
    halfWidth: 50,
    kind: 'oval',
    cx: 550,
    cy: 360,
    straightHalf: 215,
    turnRadius: 215,
  },
});

const trackCache = new Map();

/**
 * Evaluates a centripetal Catmull-Rom point between p1 and p2 for t in [0, 1].
 */
function catmullRomPoint(p0, p1, p2, p3, t) {
  const alpha = 0.5;
  const distAlpha = (a, b) => Math.max(1e-4, Math.pow(Math.hypot(b.x - a.x, b.y - a.y), alpha));

  const t0 = 0;
  const t1 = t0 + distAlpha(p0, p1);
  const t2 = t1 + distAlpha(p1, p2);
  const t3 = t2 + distAlpha(p2, p3);

  const u = t1 + (t2 - t1) * t;

  const lerpPt = (a, b, ta, tb, val) => {
    const w = (val - ta) / (tb - ta);
    return {
      x: a.x + (b.x - a.x) * w,
      y: a.y + (b.y - a.y) * w,
    };
  };

  const A1 = lerpPt(p0, p1, t0, t1, u);
  const A2 = lerpPt(p1, p2, t1, t2, u);
  const A3 = lerpPt(p2, p3, t2, t3, u);

  const B1 = lerpPt(A1, A2, t0, t2, u);
  const B2 = lerpPt(A2, A3, t1, t3, u);

  return lerpPt(B1, B2, t1, t2, u);
}

/**
 * Generates dense raw closed-loop points prior to uniform arc-length resampling.
 */
function generateRawCurve(preset) {
  const raw = [];
  if (preset.kind === 'circle') {
    const samples = 2048;
    for (let i = 0; i < samples; i++) {
      // Start at bottom (cx, cy + R) moving East (+x, counter-clockwise in screen space => angle pi/2 decreasing)
      const angle = Math.PI / 2 - (i / samples) * Math.PI * 2;
      raw.push({
        x: preset.cx + Math.cos(angle) * preset.radius,
        y: preset.cy + Math.sin(angle) * preset.radius,
      });
    }
    return raw;
  }

  if (preset.kind === 'oval') {
    const S = preset.straightHalf;
    const R = preset.turnRadius;
    const cx = preset.cx;
    const cy = preset.cy;
    const arcLen = Math.PI * R;
    const straightLen = 2 * S;
    const totalLen = 2 * straightLen + 2 * arcLen;
    const samples = 2400;

    // Parameterize starting at middle of bottom straight (cx, cy + R) heading East (+x)
    for (let i = 0; i < samples; i++) {
      const s = (i / samples) * totalLen;
      if (s < S) {
        // Second half of bottom straight: cx -> cx + S
        raw.push({ x: cx + s, y: cy + R });
      } else if (s < S + arcLen) {
        // Right semicircle: angle pi/2 -> -pi/2 around (cx + S, cy)
        const u = (s - S) / arcLen;
        const angle = Math.PI / 2 - u * Math.PI;
        raw.push({
          x: cx + S + Math.cos(angle) * R,
          y: cy + Math.sin(angle) * R,
        });
      } else if (s < S + arcLen + straightLen) {
        // Top straight: cx + S -> cx - S at y = cy - R
        const d = s - (S + arcLen);
        raw.push({ x: cx + S - d, y: cy - R });
      } else if (s < S + 2 * arcLen + straightLen) {
        // Left semicircle: angle -pi/2 -> -3*pi/2 around (cx - S, cy)
        const u = (s - (S + arcLen + straightLen)) / arcLen;
        const angle = -Math.PI / 2 - u * Math.PI;
        raw.push({
          x: cx - S + Math.cos(angle) * R,
          y: cy + Math.sin(angle) * R,
        });
      } else {
        // First half of bottom straight: cx - S -> cx at y = cy + R
        const d = s - (S + 2 * arcLen + straightLen);
        raw.push({ x: cx - S + d, y: cy + R });
      }
    }
    return raw;
  }

  // Closed Catmull-Rom spline
  const pts = preset.controlPoints;
  const n = pts.length;
  const subSteps = 200;
  for (let i = 0; i < n; i++) {
    const p0 = pts[(i - 1 + n) % n];
    const p1 = pts[i];
    const p2 = pts[(i + 1) % n];
    const p3 = pts[(i + 2) % n];
    for (let s = 0; s < subSteps; s++) {
      raw.push(catmullRomPoint(p0, p1, p2, p3, s / subSteps));
    }
  }
  return raw;
}

/**
 * Resamples a closed loop of points into `count` uniform arc-length spaced points.
 */
function resampleClosedLoop(rawPoints, count) {
  const m = rawPoints.length;
  const cumLen = new Float64Array(m + 1);
  cumLen[0] = 0;
  for (let i = 0; i < m; i++) {
    const a = rawPoints[i];
    const b = rawPoints[(i + 1) % m];
    cumLen[i + 1] = cumLen[i] + Math.hypot(b.x - a.x, b.y - a.y);
  }
  const totalLength = cumLen[m];
  const resampled = new Array(count);

  let rawIdx = 0;
  for (let k = 0; k < count; k++) {
    const targetS = (k / count) * totalLength;
    while (rawIdx < m - 1 && cumLen[rawIdx + 1] < targetS) {
      rawIdx++;
    }
    const segStart = cumLen[rawIdx];
    const segLen = cumLen[rawIdx + 1] - segStart;
    const t = segLen > 1e-9 ? (targetS - segStart) / segLen : 0;
    const a = rawPoints[rawIdx];
    const b = rawPoints[(rawIdx + 1) % m];
    resampled[k] = {
      x: a.x + (b.x - a.x) * t,
      y: a.y + (b.y - a.y) * t,
    };
  }

  return { points: resampled, totalLength };
}

/**
 * Builds (or retrieves cached) precomputed track geometry for fast collision, progress, and rendering.
 */
export function createTrack(trackId = 'circuit') {
  const preset = TRACK_PRESETS[trackId] || TRACK_PRESETS.circuit;
  if (trackCache.has(preset.id)) {
    return trackCache.get(preset.id);
  }

  const N = DEFAULT_SEGMENTS;
  const raw = generateRawCurve(preset);
  const { points: centerline, totalLength } = resampleClosedLoop(raw, N);
  const halfWidth = preset.halfWidth;

  const tangents = new Array(N);
  const normals = new Array(N); // Right-hand normal (points to outer wall for CCW screen loop)
  const outerWall = new Array(N);
  const innerWall = new Array(N);

  // Flat typed arrays for fast nearest-segment and raycast queries
  const centerX = new Float64Array(N);
  const centerY = new Float64Array(N);
  const segDX = new Float64Array(N);
  const segDY = new Float64Array(N);
  const segLenSq = new Float64Array(N);

  // Wall segments: first N are inner wall, next N are outer wall (2*N segments total)
  const wallX1 = new Float64Array(2 * N);
  const wallY1 = new Float64Array(2 * N);
  const wallX2 = new Float64Array(2 * N);
  const wallY2 = new Float64Array(2 * N);

  for (let i = 0; i < N; i++) {
    const prev = centerline[(i - 1 + N) % N];
    const curr = centerline[i];
    const next = centerline[(i + 1) % N];

    centerX[i] = curr.x;
    centerY[i] = curr.y;

    const dx = next.x - prev.x;
    const dy = next.y - prev.y;
    const len = Math.hypot(dx, dy) || 1;
    const tx = dx / len;
    const ty = dy / len;
    // Right-hand normal in screen coordinates (+x right, +y down): (-ty, tx)
    const nx = -ty;
    const ny = tx;

    tangents[i] = { x: tx, y: ty };
    normals[i] = { x: nx, y: ny };
    outerWall[i] = { x: curr.x + nx * halfWidth, y: curr.y + ny * halfWidth };
    innerWall[i] = { x: curr.x - nx * halfWidth, y: curr.y - ny * halfWidth };

    const sdx = next.x - curr.x;
    const sdy = next.y - curr.y;
    segDX[i] = sdx;
    segDY[i] = sdy;
    segLenSq[i] = sdx * sdx + sdy * sdy;
  }

  for (let i = 0; i < N; i++) {
    const nextIdx = (i + 1) % N;
    wallX1[i] = innerWall[i].x;
    wallY1[i] = innerWall[i].y;
    wallX2[i] = innerWall[nextIdx].x;
    wallY2[i] = innerWall[nextIdx].y;

    wallX1[N + i] = outerWall[i].x;
    wallY1[N + i] = outerWall[i].y;
    wallX2[N + i] = outerWall[nextIdx].x;
    wallY2[N + i] = outerWall[nextIdx].y;
  }

  const startTangent = tangents[0];
  const spawn = {
    x: centerline[0].x,
    y: centerline[0].y,
    heading: Math.atan2(startTangent.y, startTangent.x),
  };

  const track = Object.freeze({
    id: preset.id,
    name: preset.name,
    description: preset.description,
    halfWidth,
    segmentCount: N,
    totalLength,
    worldWidth: WORLD_WIDTH,
    worldHeight: WORLD_HEIGHT,
    spawn: Object.freeze(spawn),
    centerline,
    tangents,
    normals,
    innerWall,
    outerWall,
    centerX,
    centerY,
    segDX,
    segDY,
    segLenSq,
    wallX1,
    wallY1,
    wallX2,
    wallY2,
  });

  trackCache.set(preset.id, track);
  return track;
}

/**
 * Projects world point (x, y) onto the closed track centerline.
 * Uses an optional local search window around `hintIndex` when close to the track,
 * automatically falling back to an exact full-loop scan if needed.
 */
export function queryTrackPoint(track, x, y, hintIndex = null) {
  const N = track.segmentCount;
  const cX = track.centerX;
  const cY = track.centerY;
  const sDX = track.segDX;
  const sDY = track.segDY;
  const sLenSq = track.segLenSq;

  let bestIdx = 0;
  let bestT = 0;
  let bestDistSq = Infinity;

  const evalSegment = (i) => {
    const px = x - cX[i];
    const py = y - cY[i];
    const dx = sDX[i];
    const dy = sDY[i];
    const lenSq = sLenSq[i];
    let t = lenSq > 1e-12 ? (px * dx + py * dy) / lenSq : 0;
    if (t < 0) t = 0;
    else if (t > 1) t = 1;
    const rx = px - dx * t;
    const ry = py - dy * t;
    const dSq = rx * rx + ry * ry;
    if (dSq < bestDistSq) {
      bestDistSq = dSq;
      bestIdx = i;
      bestT = t;
    }
  };

  const maxHintAcceptSq = (track.halfWidth * 1.15) ** 2;
  if (Number.isInteger(hintIndex) && hintIndex >= 0 && hintIndex < N) {
    const windowRadius = 20;
    for (let offset = -windowRadius; offset <= windowRadius; offset++) {
      evalSegment((hintIndex + offset + N) % N);
    }
    if (bestDistSq > maxHintAcceptSq) {
      bestDistSq = Infinity;
      for (let i = 0; i < N; i++) {
        evalSegment(i);
      }
    }
  } else {
    for (let i = 0; i < N; i++) {
      evalSegment(i);
    }
  }

  const distance = Math.sqrt(bestDistSq);
  const segLen = Math.sqrt(sLenSq[bestIdx]) || 1;
  const tx = sDX[bestIdx] / segLen;
  const ty = sDY[bestIdx] / segLen;
  const nx = -ty;
  const ny = tx;

  const projX = cX[bestIdx] + sDX[bestIdx] * bestT;
  const projY = cY[bestIdx] + sDY[bestIdx] * bestT;
  const signedOffset = (x - projX) * nx + (y - projY) * ny;
  const normalizedProgress = ((bestIdx + bestT) / N) % 1;

  return {
    distance,
    signedOffset,
    normalizedProgress,
    segmentIndex: bestIdx,
    tangentX: tx,
    tangentY: ty,
  };
}
