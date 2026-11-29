/**
 * Headless CLI AI Trainer for `game-simple-racing`.
 * Prints real-time iteration-by-iteration progress (completion %, solve/lap time, delta, solved rate, speed).
 *
 * Usage:
 *   npm run train -- --track circuit --mode 1-lap --iterations 30 --pop 48
 */

import { SeparableCmaTrainer } from '../src/engine/ai/trainer.js';
import { RACE_MODES } from '../src/engine/simulation.js';
import { TRACK_PRESETS } from '../src/engine/tracks.js';

function parseSafeArgs(argv) {
  let track = 'circuit';
  let mode = '1-lap';
  let iterations = 25;
  let populationSize = 48;
  let seed = 20261128;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--track' && next && Object.hasOwn(TRACK_PRESETS, next)) {
      track = next;
      i++;
    } else if (arg === '--mode' && next && Object.hasOwn(RACE_MODES, next)) {
      mode = next;
      i++;
    } else if (arg === '--iterations' && next) {
      const parsed = Number.parseInt(next, 10);
      if (Number.isInteger(parsed) && parsed >= 1 && parsed <= 500) {
        iterations = parsed;
      }
      i++;
    } else if (arg === '--pop' && next) {
      const parsed = Number.parseInt(next, 10);
      if (Number.isInteger(parsed) && parsed >= 12 && parsed <= 160) {
        populationSize = parsed;
      }
      i++;
    } else if (arg === '--seed' && next) {
      const parsed = Number.parseInt(next, 10);
      if (Number.isInteger(parsed)) {
        seed = parsed >>> 0;
      }
      i++;
    }
  }

  return { track, mode, iterations, populationSize, seed };
}

function fmtSec(ms) {
  if (ms === null || ms === undefined) return '      -- ';
  return `${(ms / 1000).toFixed(3).padStart(7, ' ')}s`;
}

function fmtDelta(summary) {
  if (summary.iteration === 1) return '   baseline';
  if (summary.deltaTimeMs !== null) {
    if (Math.abs(summary.deltaTimeMs) < 0.5) return '     0.000s';
    const sign = summary.deltaTimeMs > 0 ? '+' : '';
    return `${sign}${(summary.deltaTimeMs / 1000).toFixed(3)}s`.padStart(11, ' ');
  }
  if (summary.solved && summary.firstSolvedIteration === summary.iteration) {
    return ' FIRST SOLVE';
  }
  if (summary.deltaProgressPct !== null) {
    const sign = summary.deltaProgressPct >= 0 ? '+' : '';
    return `${sign}${summary.deltaProgressPct.toFixed(1)}%`.padStart(11, ' ');
  }
  return '         --';
}

const opts = parseSafeArgs(process.argv.slice(2));
const preset = TRACK_PRESETS[opts.track];
const modeCfg = RACE_MODES[opts.mode];

process.stdout.write(
  `\n=== Circuit Velocity AI Trainer (Elitist Separable CMA-ES) ===\n` +
    `Track: ${preset.name} (${opts.track}) | Mode: ${modeCfg.name} | Pop: ${opts.populationSize} | Seed: ${opts.seed}\n\n` +
    `Iter | Status      | Progress | Best Time | Improvement | Solved  | Avg Speed | Sigma\n` +
    `-----+-------------+----------+-----------+-------------+---------+-----------+-------\n`
);

const trainer = new SeparableCmaTrainer({
  trackId: opts.track,
  mode: opts.mode,
  populationSize: opts.populationSize,
  seed: opts.seed,
});

const startNs = process.hrtime.bigint();

for (let g = 1; g <= opts.iterations; g++) {
  const summary = trainer.runIteration();
  const statusTag = summary.solved
    ? summary.isNewRecord
      ? 'SOLVED ★   '
      : 'SOLVED     '
    : summary.bestOutcome.toUpperCase().padEnd(11, ' ');

  const progStr = `${summary.bestProgressPct.toFixed(1)}%`.padStart(8, ' ');
  const timeStr = fmtSec(summary.bestTimeMs);
  const deltaStr = fmtDelta(summary);
  const solvedStr = `${String(summary.solvedCount).padStart(2, ' ')}/${summary.populationSize}`.padStart(7, ' ');
  const speedStr = `${summary.avgSpeedKmh.toFixed(1)} km/h`.padStart(9, ' ');
  const sigmaStr = summary.sigma.toFixed(3).padStart(6, ' ');

  process.stdout.write(
    `${String(summary.iteration).padStart(4, ' ')} | ${statusTag} | ${progStr} | ${timeStr} | ${deltaStr} | ${solvedStr} | ${speedStr} | ${sigmaStr}\n`
  );
}

const totalSec = Number(process.hrtime.bigint() - startNs) / 1e9;
const last = trainer.history[trainer.history.length - 1];

process.stdout.write(`-----+-------------+----------+-----------+-------------+---------+-----------+-------\n`);
if (last && last.allTimeBestTimeMs !== null) {
  const gainFromFirstSolve =
    last.firstSolvedTimeMs !== null
      ? ((last.firstSolvedTimeMs - last.allTimeBestTimeMs) / 1000).toFixed(3)
      : '0.000';
  process.stdout.write(
    `Completed ${opts.iterations} iterations in ${totalSec.toFixed(2)}s — ` +
      `First solved at Iter #${last.firstSolvedIteration} (${(last.firstSolvedTimeMs / 1000).toFixed(3)}s) -> ` +
      `Champion: ${(last.allTimeBestTimeMs / 1000).toFixed(3)}s (-${gainFromFirstSolve}s faster!)\n\n`
  );
} else {
  process.stdout.write(
    `Completed ${opts.iterations} iterations in ${totalSec.toFixed(2)}s — Best progress: ${last ? last.bestProgressPct : 0}%\n\n`
  );
}
