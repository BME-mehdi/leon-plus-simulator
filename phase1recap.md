# Recap: LEON PLUS Anesthesia Simulator — Reactive Physics-Based Patient Model

This document describes the current state of the simulator after the replacement of
the dataset-driven patient by a mathematically derived, bidirectionally coupled
patient–ventilator model. It supersedes the Phase 1 description.

---

## 1. What changed and why

**Before.** The patient's breathing "effort" was replayed from the MIMIC PERform
dataset: the chest-impedance signal was smoothed, z-scored, multiplied by 5 and
clipped to [−10, 0] cmH₂O, then injected into the lung model at every step
(`set_external_effort`). The ECG/PPG/resp traces were also displayed in a separate
"Patient Monitor" window. The impedance signal is not a muscle pressure, so the
injected effort had no physical meaning. Several defects in the engine were also
found:

| Defect | Consequence |
|---|---|
| Lung volume used `(Paw − Palv − Pmus)/R` but the circuit mass balance used a separate airway branch **without** Pmus | Patient effort created gas from nothing (sealed circuit: lung inflated to 1920 mL) |
| Exhaled gas went into the bellows, but the ventilator inspired room air from a separate source | Circle never closed: FiO₂ had no effect, bellows pressure crept up to the APL (end-expiratory pressure ≈ 29 cmH₂O after 3 min) |
| CO₂ absorber depleted from y-piece P_CO₂, not from the CO₂ flowing through it | Canister exhausted in ≈ 25 min |
| Derivative clipping (±0.01/s), 12 % caps, artificial leak, `pressure_safe` clamps | Failures hidden (etCO₂ sat at the 12 % ceiling) |
| PCV/PSV used the PID *output* (Kp = 0.05) as the absolute pressure target | PCV delivered ≈ 40 mL |
| PEEP shifted the lung's zero point | PEEP never raised end-expiratory volume |

**Now.** The dataset and its viewer are removed. All respiratory signals are state
variables of one coupled ODE system. Patient effort, when enabled, is an explicit,
documented *excitation input* to that system, never a replayed or drawn response.

---

## 2. Architecture

The software runs in two strictly separated modes.

**Mode A — dynamic anesthesia simulation** (`components.py`, `leon_control.py`,
`leon_plant.py`, `leon_gui.py`, Julia mirror `physics.jl`/`components.jl`).
The ventilator firmware, the circle circuit and the patient lung evolve together;
the state at t + Δt depends only on the state, the commands and the equations.

**Mode B — mathematical response laboratory** (`respiratory_lab.py`).
The isolated or linearised lung is excited with steps, pulses, sines, multisines,
sweeps or arbitrary functions, and the numerical solution is compared with
analytical / exact-LTI predictions. Superposition and transfer functions are used
**only** here, never inside the nonlinear Mode A engine.

| Layer | File | Content |
|---|---|---|
| Constants and units | `constants.py`, `utils.py` | Physical constants, metabolic rates, SI ↔ clinical conversions |
| Building blocks | `physics.py` | Gas mixtures, gas nodes, expiratory limb, relief valves, CO₂ absorber, `rk4_step` |
| Patient mechanics | `lung.py` | `LungMechanics` (equation of motion), `MuscleEffort` (prescribed Pmus) |
| Plant | `components.py` | Mixer, vaporizer, circle circuit, patient, coupled ODE plant |
| Firmware | `leon_control.py` | VCV / PCV / PSV / SIMV state machines, alarms, safety interlock, plant adapters |
| Mode A runners | `leon_plant.py` (headless + plots), `leon_gui.py` (LEON PLUS GUI) | |
| Mode B | `respiratory_lab.py` | Excitations, locations, analytical references, Bode, identification |
| Schematic | `circuit_schematic.py` | Live 2D circuit view (particles, valves, inspector) |
| Julia engine | `physics.jl`, `components.jl`, `julia_server.jl`, `zmq_plant_client.py` | Same equations, reachable over ZMQ |
| Tests | `test_components.py`, `test_respiratory.py`, `test_schematic.py`, `test_julia_parity.py` | |

---

## 3. Conventions

- Pressures are **gauge** (relative to P_atm = 101 325 Pa) unless called "absolute".
- **V** is the lung volume **above the relaxation volume** (FRC at Paw = 0, Pmus = 0).
  V̇ > 0 is inspiration.
- **Pmus ≥ 0 is inspiratory** muscle effort (it adds to Paw).
- Internal units are SI (Pa, m³, m³/s, mol, K). Clinical units (cmH₂O, mL, L/min,
  cmH₂O·s/L, mL/cmH₂O) appear only at interfaces.
- Ventilator settings `pressure_control_cmh2o` and `pressure_support_cmh2o` are **above PEEP**.

---

## 4. Governing equations

### 4.1 Respiratory mechanics (`lung.py`)

Equation of motion of the single-compartment respiratory system:

$$P_{aw}(t) + P_{mus}(t) = R_{rs}\,\dot V(t) + P_{el}(V), \qquad P_{el}(V) = E_1 V + E_2 V^2$$

$$\dot V = \frac{P_{aw} + P_{mus} - P_{el}(V)}{R_{rs}}, \qquad P_{alv} = P_{el}(V) - P_{mus}$$

With E₂ = 0 the model is the linear RC lung, E₁ = E_rs = 1/C_rs. Defining
ΔV = V − V_EE with P_el(V_EE) = PEEP gives the usual clinical form

$$P_{aw} + P_{mus} = R_{rs}\,\Delta\dot V + E_{rs}\,\Delta V + PEEP,$$

so PEEP raises the end-expiratory lung volume by C·PEEP. For E₂ > 0 the local
(linearised) elastance at an operating volume V₀ is E(V₀) = E₁ + 2E₂V₀.
Parameter ranges are validated: R ∈ [0.5, 100] cmH₂O·s/L, C ∈ [5, 200] mL/cmH₂O,
E₂ ∈ [0, 100] cmH₂O/L².

**Prescribed muscle effort** (`MuscleEffort`), period T = 60/rate:

$$P_{mus}(t) = P_{max}\sin^2\!\left(\pi\,\frac{t'}{T_i}\right) \text{ for } t' = (t - t_0) \bmod T < T_i, \quad 0 \text{ otherwise.}$$

This is an *input*, not a response. Flow, volume and airway pressure come from
solving the coupled system with this input. The patient state is "active" during
T_i and "relaxed" otherwise.

### 4.2 Gas compartments (`physics.py`)

- Rigid node: P = nRT/V.
- Compliant node (y-piece/tubing, bellows): V = V_rest + C(P − P_ref) together with
  PV = nRT gives C·P² + (V_rest − C·P_ref)·P − nRT = 0, solved for P.
- Expiratory limb (check valve + PEEP valve referenced to atmosphere + R):
  Q = max(0, P_yp − max(P_bel, P_atm + PEEP)) / (R_exp · k_obstruction).
- Relief valve (bellows spill, negative-pressure relief):
  Q = max(0, P_from − P_to − P_crack) / R. This is continuous; there is no on/off switching inside the ODE.

### 4.3 Coupled plant (`components.py`)

**State vector** (24 values): moles of each of the 6 species in the y-piece and in
the bellows; V; the 6 alveolar mole fractions; inspiratory valve opening u;
absorbed CO₂; and three diagnostic integrals (cumulative inflow, outflow, net flow
into the lung) used for conservation checks.

**Circuit topology (closed circle):**

```
FGF (mixer + vaporizer) ─────────────────────┐
                                             ▼
bellows ─► CO₂ absorber ─► [driver / insp valve] ─► y-piece ◄─► patient lung
   ▲                                          │    └─[leak]─► atmosphere
   └────────── [exp limb: check + PEEP + R] ◄─┘
bellows ─[spill valve, 2 cmH₂O]─► scavenger     atmosphere ─[NPRV, 1 cmH₂O]─► bellows
```

**Patient–circuit coupling (continuity).** The airway flow is evaluated **once** per
right-hand-side call:

$$Q_{lung} = \frac{P_{yp} - P_{atm} + P_{mus} - P_{el}(V)}{R_{rs}}, \qquad \dot V = Q_{lung}, \qquad \dot n_{lung} = \frac{P_{yp}\,Q_{lung}}{R\,T_{yp}}$$

and ṅ_lung leaves the y-piece balance. Gas leaving the circuit is exactly the gas
entering the lung, so pressure and flow are not imposed independently.

**Ventilator driver.** It draws gas from the bellows through the absorber. Its opening u
follows the command through a first-order lag (τ_valve = 20 ms, configurable):

- flow mode (VCV): Q_drv = u · Q_cmd (ideal flow source)
- pressure mode (PCV/PSV): Q_drv = u · max(0, P_cmd − P_yp) / R_insp, with R_insp = 2 cmH₂O·s/L

**Species balances** use upwind transport, so each flow carries the composition of its upstream node:

$$\dot{\mathbf n}_{yp} = \dot n_{FGF}\mathbf F_{FGF} + \dot n_{flush}\mathbf e_{O_2} + \dot{\mathbf n}_{drv,in} - \dot n_{exp}\mathbf F_{yp} - \dot n_{lung}\,\mathbf F_{\uparrow} - \dot n_{leak}\,\mathbf F_{\uparrow}$$

$$\dot{\mathbf n}_{bel} = \dot n_{exp}\mathbf F_{yp} - \dot{\mathbf n}_{drv,out} - \dot n_{spill}\mathbf F_{bel} + \dot n_{NPRV}\mathbf F_{air}$$

**CO₂ absorber.** It removes η = η_fresh·(1 − absorbed/capacity) of the CO₂ flowing through it, with η_fresh = 0.99 and capacity = 6.69 mol. The absorbed amount is integrated as a state.

**Alveolar composition**, with N_alv = (P_atm + P_alv)(FRC + V)/(R·T_body):

$$\dot{\mathbf F}_{alv} = \frac{\max(\dot n_{lung},0)(\mathbf F_{yp} - \mathbf F_{alv}) + \dot V_{CO_2}(\mathbf e_{CO_2} - \mathbf F_{alv}) - \dot V_{O_2}^{eff}(\mathbf e_{O_2} - \mathbf F_{alv})}{N_{alv}}$$

The parameters are V̇CO₂ = 200 mL/min, V̇O₂ = 250 mL/min (RQ 0.8), and
V̇O₂^eff = V̇O₂·(1 − e^(−F_O₂/0.01)). The last factor means O₂ uptake stops when no O₂ is left; there are no blood O₂ stores.

**Conservation invariant.** Σn_yp + Σn_bel + absorbed + net-into-lung − inflow + outflow = constant.
It is a linear invariant, so RK4 preserves it to round-off. `mass_balance_residual()` reports it.

### 4.4 Ventilator firmware (`leon_control.py`)

All modes are explicit state machines on top of `BreathController` (phase timer and
pressure trigger). The trigger condition is Paw < PEEP + sensitivity (−2 cmH₂O) during expiration,
after a 0.5 s lockout.

| Mode | Inspiration starts | Inspiratory command | Inspiration ends |
|---|---|---|---|
| VCV | timer (period − Ti) or trigger (assist) | flow = set flow; pressure emerges | after Ti |
| PCV | timer or trigger | pressure target = PEEP + ΔP; flow/volume emerge | after Ti |
| PSV | patient trigger only | pressure target = PEEP + PS | flow < 25 % of peak (back-up: Ti ≥ 3 s) |
| SIMV | one mandatory PCV breath per window (synchronised to a trigger in the last 25 %) | PCV / PSV | PCV rule / PSV rule |

On a mode switch the firmware always passes through an expiration
(driver off, expiratory valve open). Apnea is detected when no inspiratory
flow above 2 L/min occurs for 30 s.

---

## 5. Numerical integration

- **Method:** classical RK4 (`physics.rk4_step`), shared by Mode A and Mode B.
  `euler` and any `scipy.integrate.solve_ivp` method (e.g. `Radau`, `LSODA`) can be
  selected. In Julia, `:rk4` and `:euler` are available.
- **Default step:** 2.5 ms. The fastest physical time constants are the tubing compliance
  with the inspiratory or expiratory resistance (τ ≈ 4–10 ms). At 5 ms these transients
  are under-resolved right after a valve switch: the error reaches 0.65 cmH₂O at the
  switch and is 1e-3 cmH₂O elsewhere. At 2.5 ms the error is 0.017 cmH₂O everywhere.
- **Controller coupling:** firmware commands are held constant over each step
  (zero-order hold, ΔT = dt).
- **No silent clipping.** After each step the state is checked. Negative gas content,
  alveolar fractions outside [0, 1], non-finite values or an opening outside [0, 1]
  raise `SimulationError` with a hint to reduce dt. The GUI stops and displays it.
- **Performance:** ≈ 0.26 ms CPU per 2.5 ms step in Python, firmware and recording included
  (40 s simulated in 4.1 s), i.e. ≈ 10× faster than real time. Through ZMQ the Julia engine
  takes 0.82 ms per step because the round trip dominates. It is real-time capable but not faster
  than the in-process Python engine.
- **Limitation:** explicit RK4 is not suited to arbitrarily stiff extensions
  (e.g. much smaller tubing compliance). Use `method='Radau'` in that case.

---

## 6. Mode B — response laboratory (`respiratory_lab.py`)

**Excitation locations** (not interchangeable):

| Location | Model | Order |
|---|---|---|
| `airway_pressure` | ideal Paw source, Paw = P₀ + u | 1 |
| `muscle_pressure` | Paw held at P₀, Pmus = u | 1 |
| `circuit_inflow` | flow source u into tubing compliance C_c + lung | 2 (V/u contains a pure integrator) |
| `pressure_command` | driver P₀ + u through valve resistance R_v into C_c + lung | 2 |

The two first-order locations share the same mathematics for a single compartment,
but they differ physically: ΔPaw = 0 for the muscle input.

**Linear model and analytical references.** Deviations around the equilibrium V₀ with P_el(V₀) = P₀:

$$R\,\Delta\dot V + E\,\Delta V = \Delta P, \qquad G_V(s) = \frac{1}{Rs + E} = \frac{C}{\tau s + 1}, \qquad G_Q(s) = \frac{s}{Rs+E}, \qquad \tau = RC$$

| Response | Closed form |
|---|---|
| Step (initial condition ΔV₀) | ΔV(t) = ΔV₀e^(−t/τ) + (ΔP/E)(1 − e^(−t/τ)), Q(t) = (ΔP − EΔV₀)/R · e^(−t/τ) |
| Impulse | h_V(t) = e^(−t/τ)/R |
| Sine ΔP = A·sin ωt from equilibrium | ΔV = A\|G\|sin(ωt + φ) − A\|G\|sin φ · e^(−t/τ), with \|G\| = 1/√(E² + ω²R²) and φ = −atan(ωRC). The first term is the steady state, the second the transient. |
| Second-order locations | exact LTI response via the matrix exponential (`scipy.signal.lsim`): zero-order hold for steps and pulses, linear interpolation for smooth inputs |

**Other tools:**
- Numerical frequency response: sine simulation, transient discarded (10 τ), least-squares
  fit of amplitude and phase over integer periods.
- Identification: least squares on Paw + Pmus = R·Q + E₁V (+ E₂V²) + P₀.

CLI: `python respiratory_lab.py {step,pulse,impulse,sine,multisine,sweep,bode,identify,all} [--location ... --R --C --E2 --amp --dt --save]`.
Figures are written to `lab_figures/`. Each shows the input against the response, the
numerical result against the analytical one, the residual, and the parameters and
initial conditions.

---

## 6b. Live circuit schematic (`circuit_schematic.py`, GUI tab "Schematic")

A 2D "transparent reality" view of the whole machine, inspired by the Virtual Anesthesia
Machine (gas made visible), the Simscape Medical Ventilator schematic (inspect pressure/flow at
each junction) and the BioGears anesthesia-machine component set. It is a **visualisation of
model states**: every animated element is driven by `AnesthesiaMachinePlant.circuit_snapshot()`.
That snapshot comes from `_branch_flows()`, the same function the ODE right-hand side uses, so the
picture cannot disagree with the solver. `test_schematic.py` checks that the snapshot reproduces
the `ode_rhs` node balances to round-off.

| Drawn element | Driven by |
|---|---|
| Pipeline / cylinders (4 bar) | static: reference only, **not simulated** |
| Flowmeter bobbins, hypoxic-guard link | mixer O₂/N₂O/Air flows; guard lights when the interlock raised O₂ |
| Vaporizer dial, fresh-gas hose | vaporizer setpoint; FGF flow and composition (agent included) |
| O₂ flush button / bypass | flush state (50 L/min O₂) |
| Bellows / bag height, drive label | bellows volume; drive mode (flow / pressure / off) and valve opening |
| Soda lime colour, η label | absorber removal fraction (white = fresh → violet = exhausted) |
| Insp. / exp. unidirectional valve discs | lift ∝ driver / expiratory-limb flow |
| PEEP valve, spill/APL lid, neg.-pressure relief | settings + their branch flows |
| Lungs (size, tint), diaphragm label | V; alveolar CO₂; Pmus |
| Leak symbol | shown only when a leak is set |

- **Gas particles:** coloured dots travel along each branch at a speed ∝ the simulated flow
  (40 L/min = one path length per second). Their species is drawn from the composition the model
  says the branch carries. Particles stay parked in a tube when its flow stops.
  - Colours: O₂ white, N₂ grey, N₂O blue, CO₂ orange, sevoflurane yellow.
  - CO₂ particles disappear in the soda lime with probability equal to its removal fraction.
  - Dots inside the bellows, Y-piece and lungs are re-coloured towards each node's current composition.
- **Colour coding:** tubes are tinted by the pressure of the node they belong to (0 → 40 cmH₂O,
  blue → red, with a colour bar). Each branch carries a live L/min label.
- **Inspector:** hover any part for its pressure, volume, composition, flow and governing equation.
  Click it to pin those values in the panel, which keeps updating live.
- The view is computed only while the tab is visible. Report figure: `schematic_vcv_inspiration.png`.

## 7. Verification results

All figures were measured with `python -m unittest test_components test_respiratory test_schematic test_julia_parity`
(75 tests, all passing). They use R = 5 cmH₂O·s/L, C = 50 mL/cmH₂O (τ = 0.25 s), P₀ = 5 cmH₂O.

| Test | What is compared | Measured |
|---|---|---|
| A — step | RK4 (dt = 1 ms) vs closed form; release with non-zero initial condition | max error 7.9e-13 · C·ΔP |
| B — impulse | finite pulses (area A, width w) vs A·h(t) | error = theoretical e^(−w/τ)[(τ/w)(e^(w/τ)−1) − 1] within 0.1 %; 0.50 % at w = τ/100, 0.05 % at τ/1000; integrator vs exact pulse response ≤ 1e-8 |
| C — harmonic | 0.1–5 Hz steady state vs G(jω) | gain error ≤ 1.5e-8, phase ≤ 2e-4° (`airway_pressure`); ≤ 1.1e-7, 1.3e-6° (`circuit_inflow`, output Q) |
| D — superposition | y(u₁+u₂) − y(u₁) − y(u₂), linear lung | 2.4e-14 relative |
| E — sensitivity | ΔV∞ = C·ΔP, τ = RC, Q(0⁺) = ΔP/R for 4 (R, C) pairs; coupled PCV VT vs C·ΔP(1 − e^(−Ti/((R+R_insp)C))); peak Paw vs R | all within tolerance; VT within 5 %; ΔPpeak = ΔR·Q within 0.5 cmH₂O |
| F — convergence | RK4 error ratio when dt is halved; Euler ratio; RK4 vs Radau; full plant at 5 / 2.5 / 1.25 ms vs 0.3125 ms | RK4 16.5 and 16.3 (theory 16); Euler ≈ 2; Radau agreement < 1e-6; plant ratios 20–37 |
| G — coupling | per-call identity ṅ_lung ≡ P·V̇/(RT); sealed circuit with effort; total mass balance with leak; closed-circle regressions | exact; sealed: Paw goes negative, lung gains < 20 mL, balance 1e-12; residual ≈ 5e-13 mol after 180 s; FiO₂ 0.8 → FAO₂ 0.69 (vs 0.21 at FiO₂ 0.3); bellows ≤ 1.5 cmH₂O; PEEP 5.3 cmH₂O; EELV 267 mL (C·PEEP = 250); absorber η 0.988 after 3 min |
| H — nonlinear (E₂ = 20 cmH₂O/L²) | quasi-static P–V curve; superposition (must fail); small-signal vs linearised G; identification of E₂ | equation residual < 1e-9 Pa; superposition error > 1 % as expected; linearisation error 4.4e-3 / 2.7e-4 / 1.7e-5 for amplitudes 4 / 1 / 0.25 cmH₂O (∝ amplitude², as theory predicts); R, C, E₂ recovered |
| Modes | VCV VT; PCV plateau; PSV with and without effort; SIMV mix; mode switching mid-breath | VT 450–505 mL for 500 mL set; plateau within 1 cmH₂O; PSV follows effort and raises the apnea alarm when there is none; SIMV gives about 6 mandatory breaths per 30 s plus PSV breaths; switching stays bounded |
| Julia parity | same firmware driving the Python and Julia plants, 10 s VCV/PCV/PSV | max relative difference < 1e-6 |

**Scope of these results.** They verify that the code solves the stated equations
(implementation correctness, numerical accuracy, conservation, consistency).
They do **not** show that the equations reproduce real human lungs. That requires
independent physiological or experimental validation, for example comparison with
test-lung measurements or published patient data, which has not been done.

---

## 8. Running

```bash
python leon_plant.py --mode PCV --R 10 --C 30 --effort 4      # Mode A, headless + plots
python leon_gui.py                                     # Mode A, LEON PLUS GUI (patient & gas controls added)
python respiratory_lab.py all --save                          # Mode B, all experiments
python -m unittest test_components test_respiratory -v        # verification suite (~80 s)
python -m unittest test_julia_parity -v                       # starts julia_server.jl itself (~45 s)
```

---

## 9. Limitations and recommendations

- **Single compartment.** There is no regional heterogeneity, recruitment/derecruitment,
  chest-wall/lung split or different inspiratory and expiratory resistances. `LungMechanics` is the
  extension point: subclass it, override `elastic_pressure` / `local_elastance` / `flow`,
  and add a local linearisation for Mode B.
- **Linear resistance.** Rohrer (flow-dependent) resistance is not implemented. It would make
  the flow equation implicit.
- **No blood gas stores.** CO₂ and O₂ exchange only with the alveolar gas. During apnea
  PACO₂ rises far faster than in a real patient (blood buffering is missing). O₂ uptake is
  availability-limited only to keep the model physical (see `ponytail:` comment in `components.py`).
- **Volatile agent.** It is tracked but not taken up by blood or tissue, so alveolar agent tends towards the inspired value.
- **Isothermal nodes.** There is no BTPS/humidity correction. Volume ↔ mole conversion uses
  y-piece conditions, and the lung is treated as incompressible for the mechanics.
- **Muscle effort** is a prescribed sin² profile. There is no respiratory-drive feedback from CO₂.
- **Sevoflurane saturation pressure:** 26.7 kPa at 20 °C is used. Literature values are
  about 21 kPa (≈ 157 mmHg). The previous Julia port used 20.875 kPa. This needs checking against the
  source used for the report before any agent-concentration result is quoted.
- **Device parameters** (tubing compliance 2 mL/cmH₂O, R_insp 2 cmH₂O·s/L, spill
  2 cmH₂O, valve lag 20 ms) are plausible engineering values, not LEON PLUS data sheet values.
- **Recommended next steps:**
  - validate against a physical test lung (known R, C) on the real LEON PLUS;
  - add a two-compartment model;
  - add blood-gas compartments;
  - add a CO₂-driven respiratory drive for spontaneous breathing.
