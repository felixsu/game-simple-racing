# Circuit Velocity — Autonomous Racing AI & Neuroevolution Lab

A zero-dependency 2D top-view circuit racing engine and interactive **Neuroevolution AI Lab** built with vanilla JavaScript ES modules (shared identically between browser `<canvas>`, Web Workers, and headless Node.js).

Starting from an **untrained neural network (`Iteration #0`)** that drives straight into the first wall, the AI evolves its own braking zones, Out-In-Out racing lines, S-bend transitions, and 60 Hz tire-slip modulation to complete every circuit as fast as physically possible—using the **exact same deterministic physics and discrete boolean pedals (`W`, `A`, `S`, `D`)** as a human player.

---

## Quick Start

Requires **Node.js >= 20** (zero `npm install` packages required—pure Node.js built-ins and browser ES modules):

```bash
# 1. Start the local web app (Manual Drive + AI Training Lab + How It Works Inspector)
npm start
# -> Open http://127.0.0.1:3000

# 2. Run headless iterative AI training in the terminal
npm run train -- --track circuit --mode 1-lap --iterations 25
npm run train -- --track oval --mode 1-lap --iterations 20
npm run train -- --track circle --mode 1-lap --iterations 20

# 3. Run the deterministic physics, AI convergence, and server security test suite
npm test
```

---

## Project Structure

```txt
game-simple-racing/
├── README.md                    ← architecture, neural policy math & Separable CMA-ES guide
├── package.json                 ← zero external dependencies (Node.js >= 20 ES modules)
├── server.js                    ← hardened 127.0.0.1 HTTP server with per-request CSP nonces
├── scripts/
│   └── train-ai.js              ← headless CLI trainer printing live per-iteration tables
├── src/
│   └── engine/                  ← pure deterministic math shared by Node.js, Worker & Browser
│       ├── car.js               ← 60 Hz car physics, tire lateral grip cap & 8-pt hitbox
│       ├── tracks.js            ← Catmull-Rom spline / oval / circle geometry & projections
│       ├── sensors.js           ← 9-ray laser wall distance casting
│       ├── simulation.js        ← episodic environment (`reset`, `step`, sub-frame lap timing)
│       └── ai/
│           ├── features.js      ← 23-dimensional physics-informed observation extractor
│           ├── mlp.js           ← 23 → 16 → 8 → 2 tanh MLP policy (538 parameters)
│           └── trainer.js       ← Elitist Separable CMA-ES + live 48-car swarm stepper
├── public/                      ← browser UI (aligned with `machine-learning-examples` theme)
│   ├── index.html               ← sticky top tablist: Manual Drive | AI Training Lab | How It Works
│   ├── styles.css               ← warm-paper light & warm-charcoal dark design tokens
│   └── js/
│       ├── main.js              ← 60 Hz loop, live swarm / replay / theme orchestration
│       ├── renderer.js          ← procedural asphalt/curbs, 48-car ghost swarm & racing line
│       ├── ai-worker.js         ← Web Worker for non-blocking Turbo background generations
│       ├── ai-chart.js          ← theme-aware convergence chart (click any dot to replay)
│       ├── ai-theory.js         ← live 23 → 16 → 8 → 2 network diagram & neuron math inspector
│       └── input.js             ← keyboard (WASD / Arrows) & touch control pads
└── tests/
    ├── engine.test.js           ← track curvature, physics, anti-cheat & >10k steps/s checks
    ├── ai.test.js               ← sensor parity, live-vs-headless parity & convergence tests
    └── server.test.js           ← CSP nonces, Worker policy & path-traversal defenses
```

---

## Why Racing Needs Neuroevolution (Instead of Backpropagation)

In classic supervised neural networks, every training example comes with an immediate ground-truth label `target`, so backpropagation can compute `error = output - target` and differentiate backward through smooth layers.

Autonomous time-trial racing breaks supervised backpropagation in three ways:

1. **No per-frame ground-truth button labels:** At tick `147` (approaching a tight S-bend at `240 km/h`), nobody knows the "correct" boolean pedal combination. Pressing **Brake** *reduces* speed right now, yet saves `0.5 seconds` 60 frames later by preventing an understeer crash and setting up an early-throttle apex exit.
2. **Discontinuous physics & discrete actions:** The car is controlled by 4 boolean switches (`accelerate`, `brake`, `turnLeft`, `turnRight`), and touching the inner or outer curb with any of the car's 8 perimeter hitbox points triggers an instant `crashed` terminal state. The gradient with respect to weights is `0` almost everywhere and an infinite cliff at the wall.
3. **Pure terminal objective:** What we actually care about is a single episode-level number after `400–800` sequential `1/60s` physics ticks: **did the car complete 100% of the target laps, and how many milliseconds did it take?**

To optimize lap time directly without gradients or reward-shaping hacks, this project pairs a **physics-informed Multi-Layer Perceptron (MLP)** with **Elitist Separable CMA-ES** (Covariance Matrix Adaptation Evolution Strategy).

```mermaid
flowchart LR
    Sim["60 Hz Physics Engine<br/>(car.js + tracks.js)"] -->|"State + 9 Wall Rays<br/>+ 6 Lookaheads"| Feat["23D Observation<br/>(features.js)"]
    Feat -->|"x[0..22] in [-1, +1]"| MLP["MLP Policy: 23 → 16 → 8 → 2<br/>538 Weights (mlp.js)"]
    MLP -->|"Deadzone Decoding<br/>{accel, brake, left, right}"| Sim
    Sim -->|"Episode Outcome:<br/>Progress % & Solve ms"| CMA["Elitist Separable CMA-ES<br/>48 Cars / Iteration (trainer.js)"]
    CMA -->|"Evolve Mean μ, Step σ<br/>& Sensitivity d"| MLP
```

---

## 1. Input Representation: The 23 Normalized Features (`features.js`)

To drive at the physical tire grip limit (`maxSpeed = 400 px/s` / `240 km/h`, lateral tire grip cap `lateralGripAccel = 615 px/s²`), a policy needs more than raw wall distances. Every `1/60s` tick, `extractPolicyFeatures(sim)` extracts **23 bounded numbers** in `[-1, +1]`:

### Group A — Ego Kinematics & Curb Alignment (`x[0..7]`)

| Index | Feature | Formula | Range | Why the AI Needs It |
|---:|---|---|:---:|---|
| `x[0]` | `v_fwd` | $v_{\text{fwd}} / 400$ | `[0, 1]` | Current forward speed (`0` to `240 km/h`). |
| `x[1]` | `v_fwd²` | $(v_{\text{fwd}} / 400)^2$ | `[0, 1]` | **Physics energy term:** both braking distance ($v^2 / 2a$) and centrifugal load ($v^2 / R$) scale quadratically with $v^2$, allowing a single hidden neuron to compute exact braking thresholds linearly. |
| `x[2]` | `v_lat` | $\operatorname{clamp}(v_{\text{lat}} / 100, -1, 1)$ | `[-1, 1]` | Sideways tire slip velocity—lets the network feel cornering drift before losing control or scrubbing speed. |
| `x[3]` | `yaw_rate` | $\operatorname{clamp}(\omega / 3.15, -1, 1)$ | `[-1, 1]` | Current angular steering rate. |
| `x[4]` | `offset` | $\operatorname{clamp}(d_{\text{center}} / w_{\text{half}}, -1, 1)$ | `[-1, 1]` | Cross-track position (`-1` = inner curb, `0` = centerline, `+1` = outer curb) for Out-In-Out positioning. |
| `x[5]` | `v_radial` | $\operatorname{clamp}((v_x n_x + v_y n_y) / 200, -1, 1)$ | `[-1, 1]` | Rate of approach toward outer (`+`) or inner (`-`) wall (acts as derivative damping near curbs). |
| `x[6]` | `sin(θ_e)` | $\sin(\theta_{\text{car}} - \theta_{\text{track}})$ | `[-1, 1]` | Smooth signed heading error relative to current track direction. |
| `x[7]` | `cos(θ_e)` | $\cos(\theta_{\text{car}} - \theta_{\text{track}})$ | `[-1, 1]` | Forward alignment (`+1` aligned forward, `-1` facing backward). |

### Group B — 9 Laser Wall-Proximity Rays (`x[8..16]`)

Nine rays are cast relative to the car's heading at `-90°, -60°, -40°, -20°, 0°, +20°, +40°, +60°, +90°` up to `SENSOR_MAX_RANGE = 320 px` against all inner and outer wall segments:

$$
x[8 + r] = 1 - \frac{\text{distance}_r}{320} \in [0, 1]
$$

Encoding **proximity (`1 - d/320`)** instead of raw distance means wide-open road evaluates to **`0.0`** (contributing `w * 0 = 0` so open rays stay silent on straights), rising smoothly toward **`1.0`** right before curb contact.

### Group C — 6 Multi-Horizon Centerline Curvature Lookaheads (`x[17..22]`)

Wall rays only see up to the **first wall ahead**. In an S-bend (a left turn immediately followed by a right turn), the wall of the first turn occludes rays from seeing the second apex behind it.

To let the car "look through" corners like a human racing driver, `features.js` samples upcoming track tangent headings at **6 physical lookahead distances** $\Delta s \in \{45, 95, 160, 240, 340, 460\}\text{ px}$ ahead along the circuit:

$$
x[17 + k] = \operatorname{clamp}\!\left(\frac{\operatorname{wrapAngle}(\theta_{\text{track}}(s + \Delta s_k) - \theta_{\text{car}})}{\pi / 2},\; -1,\; 1\right)
$$

Negative values indicate an upcoming **left** turn; positive values indicate an upcoming **right** turn. At `400 px/s`, `460 px` looks `1.15 seconds` down the track—giving ample warning to move wide and threshold-brake before hairpins.

---

## 2. Policy Architecture & Output Decoding (`mlp.js`)

The policy is a compact, zero-allocation feedforward **Multi-Layer Perceptron (`23 → 16 → 8 → 2`)** using zero-centered `tanh` activations across **538 learnable parameters**:

- **Layer 1 (`23 → 16`):** $23 \times 16 + 16 = 384$ parameters (combines speed, slip, rays, and lookaheads into spatial/kinematic corner detectors)
- **Layer 2 (`16 → 8`):** $16 \times 8 + 8 = 136$ parameters (coordinates entry braking, apex clipping, and exit throttle)
- **Output Layer (`8 → 2`):** $8 \times 2 + 2 = 18$ parameters (`538` total)

$$
\begin{aligned}
\mathbf{h}^{(1)} &= \tanh\!\left(\mathbf{W}^{(1)} \mathbf{x} + \mathbf{b}^{(1)}\right) \in (-1, 1)^{16} \\
\mathbf{h}^{(2)} &= \tanh\!\left(\mathbf{W}^{(2)} \mathbf{h}^{(1)} + \mathbf{b}^{(2)}\right) \in (-1, 1)^{8} \\
\begin{bmatrix} u_{\text{long}} \\ u_{\text{steer}} \end{bmatrix} &= \tanh\!\left(\mathbf{W}^{(3)} \mathbf{h}^{(2)} + \mathbf{b}^{(3)}\right) \in (-1, 1)^{2}
\end{aligned}
$$

### Deadzone Mapping to Discrete Pedals

Instead of 4 independent binary outputs (which waste search capacity pressing `Accelerate + Brake` or `Left + Right` simultaneously), the two continuous signed outputs map cleanly onto the game's 4 boolean controls via deadzones:

| Axis Output | Deadzone / Threshold Rule | Discrete Control Sent to Physics |
|---|---|---|
| $u_{\text{long}} > +0.10$ | Positive drive | `accelerate: true, brake: false` |
| $-0.20 \le u_{\text{long}} \le +0.10$ | Trail / coast deadzone | `accelerate: false, brake: false` |
| $u_{\text{long}} < -0.20$ | Threshold braking | `accelerate: false, brake: true` |
| $u_{\text{steer}} < -0.12$ | Counter-clockwise turn | `turnLeft: true, turnRight: false` |
| $-0.12 \le u_{\text{steer}} \le +0.12$ | Straight-ahead deadzone | `turnLeft: false, turnRight: false` |
| $u_{\text{steer}} > +0.12$ | Clockwise turn | `turnLeft: false, turnRight: true` |

**Two key engineering details in this parameterization:**
1. **Launch-Ready Untrained Initialization (`b_long = +0.13`):** At Iteration `#0`, all `538` weights start at `0.0` *except* the longitudinal output bias `b_long = +0.13`, giving $u_{\text{long}} = \tanh(0.13) = +0.129 > +0.10$. Every candidate in Iteration `#1` launches briskly off the starting line instead of sitting parked at `speed = 0`, yet sits only `0.029` above the coasting threshold so early mutations immediately discover lifting and braking!
2. **Emergent 60 Hz Duty-Cycle Traction Control:** At `240 km/h`, holding full steering lock induces lateral acceleration `907 px/s² > 615 px/s²` (the tire grip cap), causing sideways drift that scrubs forward speed (`slipSpeedScrub = 0.32`). Because `x[2]` (`v_lat`) feeds back into the MLP every `1/60s`, evolved policies hover right on the `±0.12` steering threshold on fast sweepers—pulsing steering ON for 2 ticks and straight for 1 tick to hold maximum cornering speed with zero slip scrub.

---

## 3. Training Method: Elitist Separable CMA-ES (`trainer.js`)

The model is trained with **Separable Covariance Matrix Adaptation Evolution Strategy (sep-CMA-ES)** (Ros & Hansen, 2008), customized with **multi-scale elitism**, **antithetic sampling**, and **two-tier lexicographic ranking**.

Rather than maintaining a single weight vector, the trainer maintains a multivariate Gaussian distribution over $\mathbb{R}^{538}$:
- $\boldsymbol{\mu} \in \mathbb{R}^{538}$: the **mean policy** ("center brain" of the search cloud)
- $\sigma \in \mathbb{R}_{+}$: the **global exploration step-size**
- $\mathbf{d} \in \mathbb{R}_{+}^{538}$: **per-parameter diagonal sensitivities** (learning which specific weights need wide exploration vs. tight millisecond precision)
- $\mathbf{p}_\sigma, \mathbf{p}_c \in \mathbb{R}^{538}$: **conjugate evolution paths** tracking cumulative step momentum across consecutive iterations

### The Whole Training Iteration in 8 Steps

```txt
1. Sample 48 candidate weight vectors around (μ, σ, d):
     - Slot 0: unmutated Champion θ* (guarantees best lap time never regresses)
     - Slot 1: noiseless mean μ
     - Slots 2..13: multi-scale local refinements θ* ± (s · σ · d ⊙ ε), s ∈ {0.18, 0.35, 0.60}
     - Slots 14..47: antithetic mirrored pairs μ + (σ · d ⊙ ε) and μ − (σ · d ⊙ ε)
2. Roll out all 48 cars through deterministic 60 Hz simulation (early-stopping stalled/reversing cars).
3. Rank all 48 candidates lexicographically:
     - Tier 2 (Solved 100%): strictly lower sub-frame finish time `solveTimeMs` wins.
     - Tier 1 (Unsolved): higher forward `maxProgress + 0.008 * avgSpeedNorm` wins.
4. Update Champion θ* if Ranked[0] beats θ*.
5. Select parent pool μ_active: if solvedCount > 0, keep ONLY solved candidates so crashed cars never dilute μ!
6. Shift mean via log-rank weights w_i ∝ ln(μ_active + 0.5) − ln(i + 1):
     μ_new = sum_{i=0..μ_active-1} w_i * Ranked[i].weights
7. Update evolution paths p_σ, p_c and diagonal sensitivities d[0..537].
8. Adapt step-size σ: expand up to 0.38 pre-solve to escape corner traps; cool (0.21 -> 0.05) post-solve to polish apexes.
```

### Why Lexicographic Ranking Beats Weighted-Sum RL Rewards

In step-by-step Reinforcement Learning, combining survival, speed, and progress into a single reward formula `R = a * speed + b * progress - c * crash` notoriously creates local optima (for instance, agents learning to brake to a crawl right before a difficult hairpin so they don't lose the crash penalty).

Because CMA-ES is **rank-based** (only the relative ordering `1st, 2nd, ..., 48th` enters the log-rank weights $w_i$), `compareEvaluations(A, B)` enforces pure racing rules with zero arbitrary reward tuning:
1. **Completion dominates everything:** Any car finishing `100%` of the lap *always* outranks a car crashing at `99.9%`.
2. **Pure stopwatch optimization once solved:** Whether Iteration `#12` shaves `400 ms` off a sloppy turn or Iteration `#22` shaves `18 ms` by clipping 2 pixels closer to an apex curb, the fastest trajectories always receive the exact same top log-rank weights $w_0, w_1, \dots$—preventing vanishing gradients as lap times approach the physical limit!

---

## Reproducible Per-Iteration Benchmark

Running `npm run train -- --track circuit --mode 1-lap --iterations 25 --seed 20261128` produces the exact deterministic progression below in **~6.4 seconds** on a single CPU core (for comparison, the hand-crafted centerline heuristic driver in `tests/engine.test.js` completes Grand Prix Circuit in **`8.650s`**):

| Iter | Status | Track Progress | Best Time | Improvement | Solved Pop | Avg Speed | Step $\sigma$ | What the AI Learned |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `1` | `CRASHED` | `17.2%` | `--` | baseline | `0 / 48` | `138.6 km/h` | `0.280` | Launches straight into Turn 1 outer barrier |
| `3` | `CRASHED` | `40.9%` | `--` | `+22.4%` | `0 / 48` | `184.5 km/h` | `0.321` | Sweeps left around Turn 1 & Eastern apex |
| `7` | `CRASHED` | `47.6%` | `--` | `+4.8%` | `0 / 48` | `140.0 km/h` | `0.380` | Begins braking for North-East crest |
| `10` | `CRASHED` | `50.3%` | `--` | `+0.7%` | `0 / 48` | `170.1 km/h` | `0.380` | Reaches right-hand apex of blind Infield S-bend |
| `11` | **`SOLVED ★`** | **`100.0%`** | **`7.085s`** | **`FIRST SOLVE`** | `1 / 48` | `192.7 km/h` | `0.192` | **Breaks through S-bend & completes full lap!** |
| `12` | **`SOLVED ★`** | `100.0%` | **`6.934s`** | `-0.150s` | `7 / 48` | `197.1 km/h` | `0.174` | Solved-only pool pulls population onto clean line |
| `16` | **`SOLVED ★`** | `100.0%` | **`6.755s`** | `-0.169s` | `9 / 48` | `193.2 km/h` | `0.106` | Earlier braking + tighter Western sweeper apex |
| `18` | **`SOLVED ★`** | `100.0%` | **`6.587s`** | `-0.107s` | `19 / 48` | `194.7 km/h` | `0.090` | Out-In-Out S-bend transition with minimal slip |
| `19` | **`SOLVED ★`** | `100.0%` | **`6.431s`** | `-0.156s` | `17 / 48` | `197.2 km/h` | `0.087` | Full-throttle exit onto bottom finish straight |
| `22` | **`SOLVED ★`** | `100.0%` | **`6.293s`** | `-0.120s` | `25 / 48` | **`198.6 km/h`** | `0.070` | **27% faster than heuristic baseline (`8.650s`)** |

Across all three built-in circuits (`seed = 20261128`):
- **Grand Prix Circuit (`circuit`)**: `Iter #1` Crash (`17.2%`) → `Iter #11` First Solve (`7.085s`) → **`6.293s` Champion** (`198.6 km/h` avg speed from standing start)
- **Speedway Oval (`oval`)**: `Iter #1` Crash (`15.0%`) → `Iter #6` First Solve (`6.504s`) → **`6.306s` Champion** (`201.4 km/h` avg speed)
- **Circular Ring (`circle`)**: `Iter #1` Crash (`22.9%`) → `Iter #2` First Solve (`4.576s`) → **`4.314s` Champion** (`38 / 48` population solved)

---

## Interactive Web App Views (`http://127.0.0.1:3000`)

The sticky top navigation bar provides three integrated views (with `◐ Auto / ☀ Light / ☾ Dark` theme support):

1. **Manual Drive (`/?tab=manual`)**: Drive any circuit (`Grand Prix Circuit`, `Circular Ring`, `Speedway Oval`) across `1-Lap Time Trial`, `3-Lap Race`, or `Endless Best-Lap` using `WASD` / Arrow keys, toggle live `9`-ray laser sensors (`V`), and set personal records.
2. **AI Training Lab (`/?tab=ai`)**:
   - Watch all **48 population cars** race simultaneously in **`4x Live Swarm`** or **`1x Real-Time Swarm`**, or switch mid-run to **`Turbo (Worker Accelerated)`** to evolve generations rapidly off the main thread.
   - View the **pedal-colored optimal racing line** directly on the asphalt (**green** = accelerating, **amber** = coasting, **red** = braking zone) alongside a dashed trace of the previous record's line.
   - Click any dot on the **Per-Iteration Convergence Chart** or any **`Watch`** button in the **Iteration History** table to replay and compare Iteration `#1`, intermediate solves, and the Champion side-by-side.
3. **How It Works (`/?tab=theory`)**:
   - **Live Forward-Pass Brain Inspector:** Synchronized mini-circuit preview paired with live `x[0..22]` input bars, an interactive `23 → 16 → 8 → 2` weight-stencil diagram (click any hidden or output neuron to see its live `z = Σ(wᵢ × inᵢ) + b` and `tanh(z)` breakdown), and real-time output deadzone gauges—plus a **Freeze Frame** toggle and **Quick-Train 15 Iters** button.
   - **Curriculum Guide:** Connects the architecture directly to Perceptrons (`1958`), Multi-Layer Backpropagation (`1986`), and Matrix Weight Stencils (`1989`), followed by the complete mathematical walkthrough of Separable CMA-ES.
