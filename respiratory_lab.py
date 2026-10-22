"""
respiratory_lab.py
==================
MODE B — mathematical response laboratory for the respiratory model.

Excites the ISOLATED lung (optionally with an idealised circuit compliance) with
controlled inputs and compares the numerical solution of the model equations
with analytical / exact-LTI references.  It never runs the full anesthesia
plant (Mode A): superposition, transfer functions and Bode plots are only valid
for the linear model or for small signals around an equilibrium.

Usage:
    python respiratory_lab.py {step,pulse,impulse,sine,multisine,sweep,bode,identify,all}
           [--R 5] [--C 50] [--E2 0] [--location airway_pressure] [--P0 5]
           [--amp 2] [--freq 0.5] [--dt 0.001] [--save] [--outdir lab_figures] [--no-show]

Units at the interface: R cmH₂O·s/L, C mL/cmH₂O, E2 cmH₂O/L², pressures cmH₂O,
flows L/s, volumes mL.  Internally SI.

Linear model (deviations around the equilibrium V0 with Pel(V0) = P0, E = dPel/dV at V0):
    R·dΔV/dt + E·ΔV = ΔPaw + ΔPmus
    G_V(s) = ΔV/ΔP = 1/(R s + E) = C/(τ s + 1),   G_Q(s) = s/(R s + E),   τ = R/E
Verification here shows the code solves these equations correctly; it says
nothing about how well they describe a real patient (that needs physiological data).
"""
from __future__ import annotations

import argparse
import math
import os
from typing import Callable, Dict, Optional, Sequence

import numpy as np
from scipy import signal
from scipy.integrate import solve_ivp

from lung import LungMechanics
from physics import rk4_step
from utils import cc

Excitation = Callable[[float], float]

# ---------------------------------------------------------------------------
# Excitations  u(t)  (SI units of the chosen location: Pa or m³/s)
# ---------------------------------------------------------------------------

def step(amp: float, t0: float = 0.0) -> Excitation:
    return lambda t: amp if t >= t0 else 0.0


def pulse(area: float, width: float, t0: float = 0.0) -> Excitation:
    """
    Rectangular pulse of given area (amplitude·s) and width, active on [t0, t0+width).
    For fixed-step integration put the edges on the grid (width = k·dt) — otherwise
    the area seen by the integrator is off by up to one step.
    """
    h = area / width
    return lambda t: h if t0 <= t < t0 + width else 0.0


def impulse_approx(area: float, width: float, t0: float = 0.0) -> Excitation:
    """Finite-width, finite-area approximation of area·δ(t − t0)."""
    return pulse(area, width, t0)


def sine(amp: float, freq: float, phase: float = 0.0) -> Excitation:
    w = 2 * math.pi * freq
    return lambda t: amp * math.sin(w * t + phase)


def multisine(amps: Sequence[float], freqs: Sequence[float],
              phases: Optional[Sequence[float]] = None) -> Excitation:
    phases = phases or [0.0] * len(freqs)
    comps = [sine(a, f, p) for a, f, p in zip(amps, freqs, phases)]
    return lambda t: sum(c(t) for c in comps)


def chirp(amp: float, f0: float, f1: float, T: float) -> Excitation:
    """Logarithmic frequency sweep f0 → f1 over T seconds."""
    k = math.log(f1 / f0) / T
    return lambda t: amp * math.sin(2 * math.pi * f0 * (math.exp(k * t) - 1.0) / k) if t <= T else 0.0


def arbitrary(fn: Excitation) -> Excitation:
    return fn


# ---------------------------------------------------------------------------
# The laboratory model
# ---------------------------------------------------------------------------

LOCATIONS = ('airway_pressure', 'muscle_pressure', 'circuit_inflow', 'pressure_command')


class LungLab:
    """
    Lung + excitation location.  Outputs are deviations from equilibrium:
    y = [ΔV (m³), Q (m³/s, into the lung), ΔPaw (Pa)].

    Locations (NOT interchangeable):
      airway_pressure  — ideal Paw source: Paw = P0 + u                       (1st order)
      muscle_pressure  — Paw held at P0 by an ideal source, Pmus = u          (1st order; same
                         maths as airway_pressure for one compartment, different physics:
                         ΔPaw = 0, the patient drives the flow)
      circuit_inflow   — flow source u into circuit compliance Cc, coupled to the lung (2nd order;
                         V/u has a pure integrator: gas has no exit)
      pressure_command — driver pressure P0 + u through valve resistance Rv into Cc + lung (2nd order)
    """

    def __init__(self, lung: LungMechanics, location: str = 'airway_pressure',
                 P0_cmh2o: float = 5.0, Cc_ml_cmh2o: float = 2.0,
                 Rv_cmh2o_s_l: float = 2.0) -> None:
        if location not in LOCATIONS:
            raise ValueError(f"location must be one of {LOCATIONS}")
        self.lung, self.location = lung, location
        self.P0 = cc.cmh2o_to_pa(P0_cmh2o)
        self.Cc = cc.ml_to_m3(Cc_ml_cmh2o) / cc.cmh2o_to_pa(1.0)
        self.Rv = cc.cmh2o_to_pa(Rv_cmh2o_s_l) / cc.lps_to_m3s(1.0)
        self.V0 = lung.equilibrium_volume(self.P0)
        self.E = lung.local_elastance(self.V0)     # linearised elastance at the operating point
        self.R = lung.R
        self.order = 1 if location in ('airway_pressure', 'muscle_pressure') else 2

    @property
    def tau(self) -> float:
        return self.R / self.E

    # ---- nonlinear model in absolute variables (what the numerical side solves) ----
    def _rhs(self, t: float, x: np.ndarray, u: Excitation) -> np.ndarray:
        L = self.lung
        if self.location == 'airway_pressure':
            return np.array([L.flow(self.P0 + u(t), 0.0, x[0])])
        if self.location == 'muscle_pressure':
            return np.array([L.flow(self.P0, u(t), x[0])])
        Paw, V = x
        Q = L.flow(Paw, 0.0, V)
        Q_in = u(t) if self.location == 'circuit_inflow' else (self.P0 + u(t) - Paw) / self.Rv
        return np.array([(Q_in - Q) / self.Cc, Q])

    def _x0(self) -> np.ndarray:
        return np.array([self.V0]) if self.order == 1 else np.array([self.P0, self.V0])

    def _outputs(self, t: np.ndarray, X: np.ndarray, u: Excitation) -> Dict[str, np.ndarray]:
        L = self.lung
        if self.order == 1:
            V = X[:, 0]
            Paw = self.P0 + (np.array([u(ti) for ti in t]) if self.location == 'airway_pressure' else 0.0)
            Pmus = np.array([u(ti) for ti in t]) if self.location == 'muscle_pressure' else np.zeros_like(t)
            Paw = np.broadcast_to(Paw, t.shape)
        else:
            Paw, V = X[:, 0], X[:, 1]
            Pmus = np.zeros_like(t)
        Q = np.array([L.flow(p, m, v) for p, m, v in zip(Paw, Pmus, V)])
        return {'t': t, 'u': np.array([u(ti) for ti in t]), 'dV': V - self.V0, 'Q': Q,
                'dPaw': Paw - self.P0, 'Paw': Paw, 'Pmus': Pmus, 'V': V}

    def simulate(self, u: Excitation, T: float, dt: float, method: str = 'rk4') -> Dict[str, np.ndarray]:
        """Numerically integrate the (possibly nonlinear) model from equilibrium."""
        n = int(round(T / dt))
        t = np.arange(n + 1) * dt
        f = lambda ti, x: self._rhs(ti, x, u)
        if method in ('rk4', 'euler'):
            X = np.empty((n + 1, self.order))
            X[0] = self._x0()
            for i in range(n):
                # Inputs are right-continuous; inside step i they are evaluated on
                # [t_i, t_{i+1}) so a discontinuity on the grid (pulse edge) is not
                # sampled from the wrong side by the RK4 end-point stage.
                t_hi = t[i + 1] - 1e-9 * dt
                fi = lambda ti, x: self._rhs(min(ti, t_hi), x, u)
                X[i + 1] = (rk4_step(fi, t[i], X[i], dt) if method == 'rk4'
                            else X[i] + dt * fi(t[i], X[i]))
        else:
            sol = solve_ivp(f, (0.0, t[-1]), self._x0(), method=method, t_eval=t,
                            rtol=1e-10, atol=1e-14, max_step=dt)
            X = sol.y.T
        return self._outputs(t, X, u)

    # ---- linear (small-signal) reference ----
    def state_space(self) -> signal.StateSpace:
        """Linearised model, outputs [ΔV, Q, ΔPaw]."""
        R, E, Cc, Rv = self.R, self.E, self.Cc, self.Rv
        if self.order == 1:
            A, B = [[-E / R]], [[1 / R]]
            C = [[1.0], [-E / R], [0.0]]
            D = [[0.0], [1 / R], [1.0 if self.location == 'airway_pressure' else 0.0]]
        else:
            g = 1.0 / Rv if self.location == 'pressure_command' else 0.0
            A = [[-(g + 1 / R) / Cc, E / (R * Cc)], [1 / R, -E / R]]
            B = [[(g if self.location == 'pressure_command' else 1.0) / Cc], [0.0]]
            C = [[0.0, 1.0], [1 / R, -E / R], [1.0, 0.0]]
            D = [[0.0], [0.0], [0.0]]
        return signal.StateSpace(np.array(A), np.array(B), np.array(C), np.array(D))

    def exact_lti(self, u: Excitation, t: np.ndarray, smooth: bool = False) -> Dict[str, np.ndarray]:
        """
        Response of the LINEARISED model via the matrix exponential (scipy.signal.lsim).
        smooth=False: zero-order hold — exact for steps/pulses with edges on the grid.
        smooth=True:  linear interpolation — O(dt²) for smooth inputs (sines, sweeps).
        """
        if smooth:
            uu = np.array([u(ti) for ti in t])
        else:   # value held on [t_k, t_k+1): sample mid-interval (robust to edge round-off)
            tm = np.append(t[:-1] + np.diff(t) / 2, t[-1])
            uu = np.array([u(ti) for ti in tm])
        _, y, _ = signal.lsim(self.state_space(), uu, t, interp=smooth)
        return {'t': t, 'u': uu, 'dV': y[:, 0], 'Q': y[:, 1], 'dPaw': y[:, 2]}

    def transfer(self, freqs: np.ndarray, output: str = 'dV') -> np.ndarray:
        """Complex frequency response G(jω) of the linearised model for the given output."""
        w = 2 * np.pi * np.asarray(freqs)
        k = {'dV': 0, 'Q': 1, 'dPaw': 2}[output]
        ss = self.state_space()
        A, B, C, D = ss.A, ss.B, ss.C, ss.D
        I = np.eye(A.shape[0])
        return np.array([(C[k] @ np.linalg.solve(1j * wi * I - A, B))[0] + D[k, 0] for wi in w])

    # ---- closed-form first-order solutions (airway / muscle pressure locations) ----
    def analytic_step(self, t: np.ndarray, dP: float, dV_init: float = 0.0) -> Dict[str, np.ndarray]:
        """ΔV(t) = ΔV(0)·e^(−t/τ) + (ΔP/E)·(1 − e^(−t/τ));  Q = dΔV/dt."""
        self._need_first_order()
        e = np.exp(-t / self.tau)
        dV = dV_init * e + dP / self.E * (1 - e)
        return {'t': t, 'dV': dV, 'Q': (dP - self.E * dV_init) / self.R * e}

    def impulse_response(self, t: np.ndarray) -> Dict[str, np.ndarray]:
        """h_V(t) = (1/R)·e^(−t/τ) for t ≥ 0 (response of ΔV to a unit-area pressure impulse)."""
        self._need_first_order()
        return {'t': t, 'dV': np.exp(-t / self.tau) / self.R}

    def analytic_sine(self, t: np.ndarray, amp: float, freq: float) -> Dict[str, np.ndarray]:
        """
        Full response to ΔP = amp·sin(ωt) from equilibrium:
            ΔV(t) = amp·|G|·sin(ωt + φ) − amp·|G|·sin(φ)·e^(−t/τ)
        with |G| = 1/√(E² + ω²R²), φ = −atan(ωR/E).  The second term is the transient.
        """
        self._need_first_order()
        w = 2 * np.pi * freq
        G = 1.0 / math.hypot(self.E, w * self.R)
        phi = -math.atan2(w * self.R, self.E)
        steady = amp * G * np.sin(w * t + phi)
        transient = -amp * G * math.sin(phi) * np.exp(-t / self.tau)
        return {'t': t, 'dV': steady + transient, 'steady': steady, 'transient': transient,
                'gain': G, 'phase': phi}

    def _need_first_order(self) -> None:
        if self.order != 1:
            raise ValueError("closed forms are for the first-order locations; use exact_lti()")


# ---------------------------------------------------------------------------
# Numerical frequency response and identification
# ---------------------------------------------------------------------------

def harmonic_fit(t: np.ndarray, y: np.ndarray, freq: float) -> complex:
    """Least-squares amplitude/phase of the component at `freq` (offset removed)."""
    w = 2 * np.pi * freq
    M = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t)])
    a, b, _ = np.linalg.lstsq(M, y, rcond=None)[0]
    return complex(a, b)      # y ≈ |z| sin(ωt + arg z)


def numeric_frequency_response(lab: LungLab, freqs: Sequence[float], amp: float,
                               output: str = 'dV', dt: float = 1e-3,
                               settle_taus: float = 10.0, n_periods: int = 4,
                               method: str = 'rk4') -> np.ndarray:
    """
    Simulate sine excitation at each frequency, discard the transient
    (settle_taus·τ_slowest), fit the steady state over n_periods integer periods.
    Returns the complex gain (output amplitude/phase relative to the input).
    """
    rates = np.abs(np.linalg.eigvals(lab.state_space().A).real)
    rates = rates[rates > 1e-9 * rates.max()]      # a pure integrator (s = 0) never settles; it
    t_settle = settle_taus / rates.min()           # only adds a constant offset, removed by the fit
    out = []
    for f in freqs:
        period = 1.0 / f
        h = min(dt, period / 200.0)
        T = math.ceil(t_settle / period) * period + n_periods * period
        r = lab.simulate(sine(amp, f), T, h, method)
        mask = r['t'] >= T - n_periods * period - 1e-12
        out.append(harmonic_fit(r['t'][mask], r[output][mask], f) / amp)
    return np.array(out)


def identify(Paw: np.ndarray, Pmus: np.ndarray, V: np.ndarray, Q: np.ndarray,
             nonlinear: bool = False) -> Dict[str, float]:
    """Least-squares fit of Paw + Pmus = R·Q + E1·V (+ E2·V²) + P0.  Returns clinical units."""
    cols = [Q, V] + ([V ** 2] if nonlinear else []) + [np.ones_like(V)]
    theta = np.linalg.lstsq(np.column_stack(cols), Paw + Pmus, rcond=None)[0]
    res = {'R_cmh2o_s_l': cc.pa_to_cmh2o(theta[0]) * 1e-3,
           'C_ml_cmh2o': cc.cmh2o_to_pa(1.0) / theta[1] * 1e6,
           'P0_cmh2o': cc.pa_to_cmh2o(theta[-1])}
    if nonlinear:
        res['E2_cmh2o_l2'] = cc.pa_to_cmh2o(theta[2]) * 1e-6
    return res


# ---------------------------------------------------------------------------
# Plotting (CLI)
# ---------------------------------------------------------------------------

def _param_box(ax, lab: LungLab, extra: str = '') -> None:
    L = lab.lung
    txt = (f"location: {lab.location}\nR = {L.R_cmh2o_s_l:g} cmH₂O·s/L\nC = {L.C_ml_cmh2o:g} mL/cmH₂O"
           f"\nE2 = {L.E2_cmh2o_l2:g} cmH₂O/L²\nP0 = {cc.pa_to_cmh2o(lab.P0):g} cmH₂O, V0 = {cc.m3_to_ml(lab.V0):.1f} mL"
           f"\nτ (lin.) = {lab.tau * 1e3:.1f} ms\nIC: equilibrium (ΔV=0)" + extra)
    ax.text(1.02, 1.0, txt, transform=ax.transAxes, va='top', fontsize=8,
            bbox=dict(boxstyle='round', fc='white', ec='0.7'))


def _u_label(lab: LungLab) -> str:
    return 'u (L/s)' if lab.location == 'circuit_inflow' else 'u (cmH₂O)'


def _u_clin(lab: LungLab, u: np.ndarray) -> np.ndarray:
    return u * 1e3 if lab.location == 'circuit_inflow' else cc.pa_to_cmh2o(u)


def _u_si(lab: LungLab, amp: float) -> float:
    return amp * 1e-3 if lab.location == 'circuit_inflow' else cc.cmh2o_to_pa(amp)


def plot_time(title: str, lab: LungLab, num: Dict, ref: Dict, ref_label: str,
              extra_refs: Sequence = (), note: str = ''):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    fig.suptitle(f"Mode B — {title}", fontweight='bold')
    t = num['t']
    ax[0].plot(t, _u_clin(lab, num['u']), 'k', lw=1.2, label='excitation u(t)')
    ax[0].set_ylabel(_u_label(lab))
    ax[1].plot(t, num['dV'] * 1e6, 'C0', lw=1.6, label='numerical (RK4)')
    ax[1].plot(ref['t'], ref['dV'] * 1e6, 'C3--', lw=1.2, label=ref_label)
    for tt, yy, lbl, style in extra_refs:
        ax[1].plot(tt, yy * 1e6, style, lw=1.0, label=lbl)
    ax[1].set_ylabel('ΔV (mL)')
    ax[2].plot(t, num['Q'] * 1e3, 'C2', lw=1.4, label='numerical flow')
    if 'Q' in ref:
        ax[2].plot(ref['t'], ref['Q'] * 1e3, 'C3--', lw=1.0, label=ref_label)
    ax[2].set_ylabel('Q (L/s)')
    res = (num['dV'] - np.interp(t, ref['t'], ref['dV'])) * 1e6
    ax[3].plot(t, res, 'C1', lw=1.0)
    ax[3].set_ylabel('ΔV residual (mL)')
    ax[3].set_xlabel('time (s)')
    for a in ax:
        a.grid(alpha=0.3)
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=8, loc='lower right')
    _param_box(ax[0], lab, f"\nmax |residual| = {np.max(np.abs(res)):.2e} mL" + note)
    fig.tight_layout(rect=(0, 0, 0.8, 0.96))
    return fig


def exp_step(lab, amp, dt, **_):
    T = 6 * lab.tau
    dP = _u_si(lab, amp)
    num = lab.simulate(step(dP), T, dt)
    ref = lab.analytic_step(num['t'], dP) if lab.order == 1 else lab.exact_lti(step(dP), num['t'])
    return plot_time(f"step response (ΔU = {amp:g})", lab, num, ref,
                     'analytical' if lab.order == 1 else 'exact LTI (linearised)')


def exp_pulse(lab, amp, dt, **_):
    width = round(lab.tau / 10 / dt) * dt
    area = _u_si(lab, amp) * width
    T = 6 * lab.tau
    num = lab.simulate(pulse(area, width), T, dt)
    ref = lab.exact_lti(pulse(area, width), num['t'])
    extra = []
    if lab.order == 1:
        extra = [(num['t'], area * lab.impulse_response(num['t'])['dV'], 'area·h(t) (ideal impulse)', 'k:')]
    return plot_time(f"finite pulse (width {width * 1e3:.0f} ms = τ/10)", lab, num, ref,
                     'exact LTI (linearised)', extra)


def exp_impulse(lab, amp, dt, **_):
    import matplotlib.pyplot as plt
    if lab.order != 1:
        raise SystemExit("impulse comparison uses h(t) = e^(−t/τ)/R: choose airway_pressure or muscle_pressure")
    area = _u_si(lab, amp) * lab.tau / 10
    T = 5 * lab.tau
    fig, ax = plt.subplots(2, 1, figsize=(11, 7))
    fig.suptitle("Mode B — impulse approximation: pulses of equal area, shrinking width", fontweight='bold')
    t_ref = np.linspace(0, T, 2000)
    ax[0].plot(t_ref, area * lab.impulse_response(t_ref)['dV'] * 1e6, 'k', lw=2, label='area·h(t), h = e^(−t/τ)/R')
    widths, errs = [], []
    for frac in (2, 5, 20, 100):
        w = max(dt, round(lab.tau / frac / dt) * dt)
        r = lab.simulate(pulse(area, w), T, dt)
        ideal = area * lab.impulse_response(r['t'])['dV']
        m = r['t'] >= w
        widths.append(w); errs.append(np.max(np.abs(r['dV'][m] - ideal[m])) / np.max(ideal))
        ax[0].plot(r['t'], r['dV'] * 1e6, '--', label=f'pulse width τ/{frac}')
    ax[0].set_xlabel('time (s)'); ax[0].set_ylabel('ΔV (mL)'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].loglog(np.array(widths) / lab.tau, errs, 'o-')
    ax[1].set_xlabel('pulse width / τ'); ax[1].set_ylabel('max rel. error vs area·h(t) (t > width)')
    ax[1].grid(alpha=.3, which='both')
    _param_box(ax[0], lab)
    fig.tight_layout(rect=(0, 0, 0.8, 0.95))
    return fig


def exp_sine(lab, amp, dt, freq, **_):
    import matplotlib.pyplot as plt
    P = _u_si(lab, amp)
    T = max(6 * lab.tau, 4 / freq)
    num = lab.simulate(sine(P, freq), T, min(dt, 1 / (200 * freq)))
    if lab.order == 1:
        ref = lab.analytic_sine(num['t'], P, freq)
        extra = [(num['t'], ref['steady'], 'steady state only', 'k:')]
        label = 'analytical (transient + steady)'
    else:
        ref, extra, label = lab.exact_lti(sine(P, freq), num['t'], smooth=True), [], 'exact LTI (linearised)'
    fig = plot_time(f"sinusoidal excitation, f = {freq:g} Hz", lab, num, ref, label, extra)
    fig.axes[1].axvspan(0, min(T, 5 * lab.tau), color='orange', alpha=0.08, label='transient (≈5τ)')
    return fig


def exp_multisine(lab, amp, dt, **_):
    freqs, amps = [0.2, 0.7, 2.3], [amp, amp / 2, amp / 3]
    P = [_u_si(lab, a) for a in amps]
    T = max(8 * lab.tau, 10.0)
    num = lab.simulate(multisine(P, freqs), T, dt)
    parts = [lab.exact_lti(sine(p, f), num['t'], smooth=True) for p, f in zip(P, freqs)]
    ref = {'t': num['t'], 'dV': sum(r['dV'] for r in parts), 'Q': sum(r['Q'] for r in parts)}
    return plot_time("multi-harmonic input (0.2 + 0.7 + 2.3 Hz)", lab, num, ref,
                     'Σ individual LTI responses (superposition)',
                     note='\n(superposition valid only if E2 = 0\n or the amplitude is small)')


def exp_sweep(lab, amp, dt, **_):
    T = 40.0
    u = chirp(_u_si(lab, amp), 0.05, 5.0, T)
    num = lab.simulate(u, T, dt)
    return plot_time("logarithmic frequency sweep 0.05 → 5 Hz", lab, num, lab.exact_lti(u, num['t'], smooth=True),
                     'exact LTI (linearised)')


def exp_bode(lab, amp, dt, output='dV', **_):
    import matplotlib.pyplot as plt
    f_an = np.logspace(-2, 1.3, 300)
    f_num = np.array([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
    G = lab.transfer(f_an, output)
    Gn = numeric_frequency_response(lab, f_num, _u_si(lab, amp), output, dt)
    unit = {'dV': ('mL', 1e6), 'Q': ('L/s', 1e3), 'dPaw': ('cmH₂O', 1 / 98.0665)}[output]
    in_unit = ('L/s', 1e3) if lab.location == 'circuit_inflow' else ('cmH₂O', 1 / 98.0665)
    scale = unit[1] / in_unit[1]
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(f"Mode B — Bode plot of {output}/u  ({lab.location})", fontweight='bold')
    ax[0].loglog(f_an, np.abs(G) * scale, 'C3', label='analytical G(jω)')
    ax[0].loglog(f_num, np.abs(Gn) * scale, 'C0o', label='numerical (sine fit, steady state)')
    ax[0].set_ylabel(f'|G| ({unit[0]}/{in_unit[0]})')
    ax[1].semilogx(f_an, np.degrees(np.angle(G)), 'C3')
    ax[1].semilogx(f_num, np.degrees(np.angle(Gn)), 'C0o')
    ax[1].set_ylabel('phase (deg)'); ax[1].set_xlabel('frequency (Hz)')
    fc = 1 / (2 * np.pi * lab.tau)
    for a in ax:
        a.axvline(fc, color='0.5', ls=':', label=f'1/(2πτ) = {fc:.2f} Hz')
        a.grid(alpha=0.3, which='both')
    ax[0].legend(fontsize=8)
    err_g = np.max(np.abs(np.abs(Gn) / np.abs(lab.transfer(f_num, output)) - 1))
    err_p = np.max(np.abs(np.degrees(np.angle(Gn / lab.transfer(f_num, output)))))
    _param_box(ax[0], lab, f"\nmax gain error {err_g * 100:.3f} %\nmax phase error {err_p:.3f}°")
    fig.tight_layout(rect=(0, 0, 0.8, 0.95))
    return fig


def exp_identify(lab, amp, dt, **_):
    import matplotlib.pyplot as plt
    u = multisine([_u_si(lab, a) for a in (amp, amp / 2, amp / 3)], [0.2, 0.7, 2.3])
    r = lab.simulate(u, 20.0, dt)
    nonlin = lab.lung.E2 > 0
    est = identify(r['Paw'], r['Pmus'], r['V'], r['Q'], nonlinear=nonlin)
    L = lab.lung
    fit = (cc.cmh2o_to_pa(est['R_cmh2o_s_l']) * 1e3 * r['Q']
           + cc.cmh2o_to_pa(1.0) / cc.ml_to_m3(est['C_ml_cmh2o']) * r['V']
           + (cc.cmh2o_to_pa(est.get('E2_cmh2o_l2', 0.0)) * 1e6 * r['V'] ** 2)
           + cc.cmh2o_to_pa(est['P0_cmh2o']))
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    fig.suptitle("Mode B — least-squares identification of R and C from simulated data", fontweight='bold')
    ax[0].plot(r['t'], cc.pa_to_cmh2o(r['Paw'] + r['Pmus']), 'k', label='Paw + Pmus (simulated)')
    ax[0].plot(r['t'], cc.pa_to_cmh2o(fit), 'C3--', label='R̂·Q + Ê·V + P̂0 (fitted)')
    ax[0].set_ylabel('cmH₂O'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[1].plot(r['t'], cc.pa_to_cmh2o(r['Paw'] + r['Pmus'] - fit), 'C1')
    ax[1].set_ylabel('fit residual (cmH₂O)'); ax[1].set_xlabel('time (s)'); ax[1].grid(alpha=.3)
    txt = "\n".join(f"{k}: true {v_true:.4g}  identified {est[k]:.4g}" for k, v_true in
                    (('R_cmh2o_s_l', L.R_cmh2o_s_l), ('C_ml_cmh2o', L.C_ml_cmh2o)))
    _param_box(ax[0], lab, "\n" + txt)
    print("identified:", {k: round(v, 5) for k, v in est.items()})
    fig.tight_layout(rect=(0, 0, 0.75, 0.95))
    return fig


EXPERIMENTS = {'step': exp_step, 'pulse': exp_pulse, 'impulse': exp_impulse, 'sine': exp_sine,
               'multisine': exp_multisine, 'sweep': exp_sweep, 'bode': exp_bode,
               'identify': exp_identify}


def main() -> None:
    ap = argparse.ArgumentParser(description="Mode B: respiratory response laboratory")
    ap.add_argument('experiment', choices=list(EXPERIMENTS) + ['all'])
    ap.add_argument('--R', type=float, default=5.0, help='resistance, cmH2O·s/L')
    ap.add_argument('--C', type=float, default=50.0, help='compliance, mL/cmH2O')
    ap.add_argument('--E2', type=float, default=0.0, help='nonlinear elastance, cmH2O/L²')
    ap.add_argument('--location', choices=LOCATIONS, default='airway_pressure')
    ap.add_argument('--P0', type=float, default=5.0, help='operating pressure (PEEP), cmH2O')
    ap.add_argument('--amp', type=float, default=2.0, help='excitation amplitude (cmH2O, or L/s for circuit_inflow)')
    ap.add_argument('--freq', type=float, default=0.5, help='sine frequency, Hz')
    ap.add_argument('--output', choices=('dV', 'Q', 'dPaw'), default='dV', help='Bode output')
    ap.add_argument('--dt', type=float, default=1e-3, help='integration step, s')
    ap.add_argument('--save', action='store_true')
    ap.add_argument('--outdir', default='lab_figures')
    ap.add_argument('--no-show', action='store_true')
    a = ap.parse_args()

    import matplotlib
    if a.no_show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lab = LungLab(LungMechanics(a.R, a.C, a.E2), a.location, a.P0)
    names = list(EXPERIMENTS) if a.experiment == 'all' else [a.experiment]
    if a.save:
        os.makedirs(a.outdir, exist_ok=True)
    for name in names:
        if name == 'impulse' and lab.order != 1:
            print("skipping impulse: needs a first-order location")
            continue
        fig = EXPERIMENTS[name](lab, amp=a.amp, dt=a.dt, freq=a.freq, output=a.output)
        if a.save:
            path = os.path.join(a.outdir, f"{name}_{a.location}.png")
            fig.savefig(path, dpi=130)
            print("saved", path)
    if not a.no_show:
        plt.show()


if __name__ == '__main__':
    main()
