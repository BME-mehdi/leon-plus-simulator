"""
leon_plant.py
=============
MODE A — headless run of the coupled anesthesia simulation:
ventilator firmware (leon_control) + circle circuit + patient lung, all states
evolving together from the plant ODEs.  Produces waveform and loop plots.

Usage:
    python leon_plant.py [--mode PCV] [--duration 60] [--R 5] [--C 50] [--E2 0]
                         [--effort 0] [--effort-rate 15] [--peep 5] [--fio2 0.4]
                         [--fgf 2] [--leak 0] [--dt 0.0025] [--method rk4]
                         [--save leon_plant_simulation.png] [--no-show]
"""
from __future__ import annotations

import argparse
import time
from typing import Dict, List

import numpy as np

from components import AnesthesiaMachinePlant
from leon_control import AnesthesiaControlSystem, PlantActuatorInterface, PlantSensorInterface

RECORDED = ('time_s', 'Paw_cmh2o', 'flow_lpm', 'lung_vol_ml', 'Pmus_cmh2o', 'etco2_mmhg',
            'fao2', 'fio2_inspired', 'Pbellows_cmh2o', 'insp_active')


def run_simulation(mode: str = 'PCV', duration_s: float = 60.0, dt: float = 0.0025,
                   method: str = 'rk4', R: float = 5.0, C: float = 50.0, E2: float = 0.0,
                   effort_cmh2o: float = 0.0, effort_rate_bpm: float = 15.0,
                   peep: float = 5.0, fio2: float = 0.40, fgf_lpm: float = 2.0,
                   leak_lpm: float = 0.0, settings: Dict | None = None):
    """Run firmware + plant; returns (plant, controller, trace dict of numpy arrays)."""
    plant = AnesthesiaMachinePlant()
    plant.patient.set_mechanics(R, C, E2)
    if effort_cmh2o > 0:
        plant.patient.enable_spontaneous_breathing(True, effort_rate_bpm, effort_cmh2o)
    plant.set_fgf_settings(fgf_lpm, fio2)
    plant.circuit.set_leak(leak_lpm)

    ctrl = AnesthesiaControlSystem(PlantSensorInterface(plant), PlantActuatorInterface(plant))
    ctrl.settings.mode = mode
    ctrl.settings.peep_cmh2o = peep
    for k, v in (settings or {}).items():
        setattr(ctrl.settings, k, v)

    trace: Dict[str, List[float]] = {k: [] for k in RECORDED}
    trace['alarms'] = []
    for _ in range(int(round(duration_s / dt))):
        alarms = ctrl.step(dt)          # firmware reads sensors, writes actuators (ZOH over dt)
        plant.step(dt, method=method)   # physics advances the coupled ODE system
        s = plant.get_states()
        for k in RECORDED:
            trace[k].append(s[k])
        trace['alarms'].append(alarms)
    out = {k: np.array(v) for k, v in trace.items() if k != 'alarms'}
    out['alarms'] = trace['alarms']
    return plant, ctrl, out


def plot_results(tr, ctrl, title: str, save: str | None = None, show: bool = True) -> None:
    import matplotlib
    if not show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    st = ctrl.settings
    t = tr['time_s']
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle(f"Mode A — coupled simulation: {title}", fontweight='bold')
    gs = fig.add_gridspec(4, 3)

    def shade(ax):
        ax.fill_between(t, 0, 1, where=tr['insp_active'] > 0.5, transform=ax.get_xaxis_transform(),
                        color='C0', alpha=0.07, lw=0, label='insp. valve open (controller)')

    ax = fig.add_subplot(gs[0, :2])
    ax.plot(t, tr['Paw_cmh2o'], 'C0', lw=1.2, label='Paw (physical state)')
    ax.axhline(st.peep_cmh2o, color='k', ls='--', lw=0.8, label='PEEP setpoint')
    if st.mode in ('PCV', 'SIMV'):
        ax.axhline(st.peep_cmh2o + st.pressure_control_cmh2o, color='C3', ls='--', lw=0.8, label='PCV target (setpoint)')
    if st.mode in ('PSV', 'SIMV'):
        ax.axhline(st.peep_cmh2o + st.pressure_support_cmh2o, color='C1', ls='--', lw=0.8, label='PSV target (setpoint)')
    shade(ax); ax.set_ylabel('Paw (cmH₂O)'); ax.legend(fontsize=7, loc='upper right')

    ax = fig.add_subplot(gs[1, :2], sharex=ax)
    ax.plot(t, tr['flow_lpm'], 'C2', lw=1.2, label='airway flow (physical state)')
    if st.mode == 'VCV':
        ax.axhline(st.inspiratory_flow_lpm, color='C3', ls='--', lw=0.8, label='VCV flow setpoint')
    ax.axhline(0, color='k', lw=0.5); shade(ax); ax.set_ylabel('flow (L/min)'); ax.legend(fontsize=7, loc='upper right')

    ax = fig.add_subplot(gs[2, :2], sharex=ax)
    ax.plot(t, tr['lung_vol_ml'], 'C1', lw=1.2, label='V above relaxation volume')
    ax.set_ylabel('V (mL)'); shade(ax); ax.legend(fontsize=7, loc='upper right')
    if np.any(tr['Pmus_cmh2o'] > 0):
        ax2 = ax.twinx()
        ax2.plot(t, tr['Pmus_cmh2o'], 'C4:', lw=1.0, label='Pmus (prescribed input)')
        ax2.set_ylabel('Pmus (cmH₂O)', color='C4'); ax2.legend(fontsize=7, loc='upper left')

    ax = fig.add_subplot(gs[3, :2], sharex=ax)
    ax.plot(t, tr['etco2_mmhg'], 'C3', lw=1.2, label='alveolar CO₂ (mmHg)')
    ax.set_ylabel('PACO₂ (mmHg)'); ax.set_xlabel('time (s)'); ax.legend(fontsize=7, loc='upper left')
    ax2 = ax.twinx()
    ax2.plot(t, tr['fao2'], 'C0', lw=1.0, label='FAO₂')
    ax2.plot(t, tr['fio2_inspired'], 'C0--', lw=0.8, label='FiO₂ at y-piece')
    ax2.set_ylabel('O₂ fraction'); ax2.legend(fontsize=7, loc='upper right')

    last = t >= t[-1] - max(10.0, 2 * 60.0 / st.respiratory_rate_bpm)
    ax = fig.add_subplot(gs[0:2, 2])
    ax.plot(tr['Paw_cmh2o'][last], tr['lung_vol_ml'][last], 'C0', lw=1.0)
    ax.set_xlabel('Paw (cmH₂O)'); ax.set_ylabel('V (mL)'); ax.set_title('pressure–volume loop (last breaths)', fontsize=9)
    ax.grid(alpha=0.3)
    ax = fig.add_subplot(gs[2:4, 2])
    ax.plot(tr['lung_vol_ml'][last], tr['flow_lpm'][last], 'C2', lw=1.0)
    ax.axhline(0, color='k', lw=0.5)
    ax.set_xlabel('V (mL)'); ax.set_ylabel('flow (L/min)'); ax.set_title('flow–volume loop (last breaths)', fontsize=9)
    ax.grid(alpha=0.3)

    for a in fig.axes:
        a.grid(alpha=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if save:
        fig.savefig(save, dpi=130)
        print("Plot saved →", save)
    if show:
        plt.show()


def main() -> None:
    ap = argparse.ArgumentParser(description="Mode A: coupled ventilator–circuit–lung simulation")
    ap.add_argument('--mode', choices=('VCV', 'PCV', 'PSV', 'SIMV'), default='PCV')
    ap.add_argument('--duration', type=float, default=60.0)
    ap.add_argument('--R', type=float, default=5.0, help='cmH2O·s/L')
    ap.add_argument('--C', type=float, default=50.0, help='mL/cmH2O')
    ap.add_argument('--E2', type=float, default=0.0, help='cmH2O/L²')
    ap.add_argument('--effort', type=float, default=0.0, help='peak Pmus, cmH2O (0 = passive)')
    ap.add_argument('--effort-rate', type=float, default=15.0, help='spontaneous rate, /min')
    ap.add_argument('--peep', type=float, default=5.0)
    ap.add_argument('--fio2', type=float, default=0.40)
    ap.add_argument('--fgf', type=float, default=2.0, help='fresh gas flow, L/min')
    ap.add_argument('--leak', type=float, default=0.0, help='leak flow at 20 cmH2O, L/min')
    ap.add_argument('--dt', type=float, default=0.0025, help='s; 2.5 ms resolves the ~10 ms valve transients')
    ap.add_argument('--method', default='rk4')
    ap.add_argument('--save', default='leon_plant_simulation.png')
    ap.add_argument('--no-show', action='store_true')
    a = ap.parse_args()

    t0 = time.perf_counter()
    plant, ctrl, tr = run_simulation(a.mode, a.duration, a.dt, a.method, a.R, a.C, a.E2,
                                     a.effort, a.effort_rate, a.peep, a.fio2, a.fgf, a.leak)
    print(f"{a.duration:.0f} s simulated in {time.perf_counter() - t0:.1f} s; "
          f"gas mass-balance residual {plant.mass_balance_residual():.2e} mol; "
          f"final alarms: {tr['alarms'][-1] or 'none'}")
    title = (f"{a.mode}, R={a.R:g} cmH₂O·s/L, C={a.C:g} mL/cmH₂O"
             + (f", effort {a.effort:g} cmH₂O @ {a.effort_rate:g}/min" if a.effort > 0 else ", passive patient"))
    plot_results(tr, ctrl, title, a.save, not a.no_show)


if __name__ == '__main__':
    main()
