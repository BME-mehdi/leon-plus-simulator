# LEON PLUS Anesthesia Workstation Simulator

Internship project (stage, 2026). It is a physics-based simulator of an anesthesia workstation,
inspired by the Löwenstein LEON PLUS. The ventilator firmware, the circle breathing circuit and
the patient's lungs are solved together as one coupled system of ODEs. Every value on screen is
computed from those equations; nothing is replayed from recorded data.

> **Status:** training and research simulator. The implementation is verified against
> analytical solutions and conservation laws (75 automated tests). It has **not** been
> validated against real patients or test-lung measurements and is not medical-device software.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Optional Julia engine: install Julia ≥ 1.10, then `julia -e 'using Pkg; Pkg.add(["ZMQ", "JSON"])'`.

## Run

| What | Command |
|---|---|
| LEON PLUS front panel (live GUI, all modes, schematic tab) | `python leon_gui.py` |
| Headless run with waveform + loop plots (Mode A) | `python leon_plant.py --mode PCV --R 10 --C 30 --effort 4` |
| Mathematical response lab: step, impulse, sine, Bode… (Mode B) | `python respiratory_lab.py all --save` |
| Test suite (~2 min) | `python -m unittest test_components test_respiratory test_schematic` |
| Python ↔ Julia parity (starts the Julia server itself) | `python -m unittest test_julia_parity` |

**GUI overview:**
- **Ventilation modes:** VCV, PCV, S-PCV, PSV, SIMV, MAN/SPONT, HLM, MON.
- **Tabs:**
  - *Curves:* pressure, flow and volume waveforms
  - *Schematic:* live circuit with gas particles, valves and a hover/click inspector
  - *Trend Curves* and *Trend Tab*
  - *Alarm log*, with alarm reset
  - *Option:* trigger sensitivity, apnea time, alarm limit, APL, sevoflurane, N₂O, O₂ flush
- **Bottom row:** patient resistance, compliance and breathing effort, FiO₂ and fresh-gas flow.

## Files

| File | Role |
|---|---|
| `constants.py`, `utils.py` | physical constants, unit conversions |
| `physics.py` | gas mixtures, gas nodes, valves, CO₂ absorber, RK4 step |
| `lung.py` | patient mechanics `Paw + Pmus = R·V̇ + Pel(V)` and the prescribed muscle effort |
| `components.py` | mixer, vaporizer, circle circuit, patient, the coupled plant (`AnesthesiaMachinePlant`) |
| `leon_control.py` | ventilator firmware: modes, triggers, alarms, monitoring values |
| `leon_gui.py` | interactive LEON PLUS front panel |
| `circuit_schematic.py` | live 2D circuit schematic (GUI tab) |
| `leon_plant.py` | headless simulation runner + plots |
| `respiratory_lab.py` | Mode B: excitations, transfer functions, Bode, identification |
| `physics.jl`, `components.jl`, `julia_server.jl`, `zmq_plant_client.py` | the same engine in Julia, reachable over ZMQ |
| `test_*.py` | verification suite (unittest) |
| `lab_figures/`, `leon_plant_simulation.png`, `schematic_vcv_inspiration.png` | generated figures |
| `phase1recap.md` | technical documentation: equations, conventions, numerics, verification results, limitations |
| `rapport/` | internship report (LaTeX, French) |

## Documentation

`phase1recap.md` is the technical reference. It covers:
- every governing equation and sign convention
- how the patient and the circuit are coupled
- the integrator and its limits
- the measured verification results
- the known limitations

The internship report is `rapport/main.tex`.
