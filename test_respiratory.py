"""
test_respiratory.py
===================
Theoretical verification suite for the respiratory model (A–H) and the coupled
ventilator–circuit–lung simulation.

Scope: these tests verify that the code solves the stated equations correctly
(against closed-form solutions, exact LTI responses, conservation laws and
convergence theory).  They are NOT a physiological or clinical validation —
nothing here compares the model with measurements from real patients.

Default lung unless stated: R = 5 cmH₂O·s/L, C = 50 mL/cmH₂O → τ = R·C = 0.25 s,
operating point P0 = 5 cmH₂O (V0 = 250 mL above relaxation volume).
Units are SI inside the tests (Pa, m³, m³/s, s).

Run:  python -m unittest test_respiratory -v
"""
from __future__ import annotations

import math
import unittest

import numpy as np

from components import (AnesthesiaMachinePlant, I_LUNG, I_V, I_YP, SimulationError)
from leon_control import compute_monitoring
from leon_plant import run_simulation
from lung import LungMechanics
from respiratory_lab import (LungLab, harmonic_fit, identify, multisine, numeric_frequency_response,
                             pulse, sine, step)
from utils import cc

P = cc.cmh2o_to_pa          # cmH₂O → Pa
ML = cc.ml_to_m3            # mL → m³


def lab(R=5.0, C=50.0, E2=0.0, location='airway_pressure', P0=5.0) -> LungLab:
    return LungLab(LungMechanics(R, C, E2), location, P0)


def rising_edges(x: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.diff(x) > 0.5) + 1


# ---------------------------------------------------------------------------
class TestA_StepResponse(unittest.TestCase):
    """Step in airway pressure vs ΔV(t) = ΔV(0)e^(−t/τ) + (ΔP/E)(1 − e^(−t/τ))."""

    def test_step_matches_closed_form(self):
        # RK4, dt = 1 ms = τ/250: global error O((dt/τ)^4) ≈ 2.6e-10 relative → tol 1e-6·C·ΔP.
        L, dP = lab(), P(5.0)
        r = L.simulate(step(dP), 2.0, 1e-3)
        a = L.analytic_step(r['t'], dP)
        scale = dP / L.E
        self.assertLess(np.max(np.abs(r['dV'] - a['dV'])), 1e-6 * scale)
        self.assertLess(np.max(np.abs(r['Q'][1:] - a['Q'][1:])), 1e-6 * dP / L.R)
        self.assertAlmostEqual(r['dV'][-1] / scale, 1.0 - math.exp(-2.0 / L.tau), places=9)

    def test_release_with_nonzero_initial_condition(self):
        # Load for 0.5 s then release: after t1 the solution must equal the closed form
        # started from the numerically reached ΔV(t1) with ΔP = 0 (explicit IC handling).
        L, dP, t1 = lab(), P(5.0), 0.5
        r = L.simulate(lambda t: dP if t < t1 else 0.0, 2.0, 1e-3)
        i1 = int(round(t1 / 1e-3))
        a = L.analytic_step(r['t'][i1:] - t1, 0.0, dV_init=r['dV'][i1])
        self.assertLess(np.max(np.abs(r['dV'][i1:] - a['dV'])), 1e-6 * dP / L.E)


class TestB_ImpulseApproximation(unittest.TestCase):
    """
    Finite pulse of area A and width w (edges on the grid) vs A·h(t), h = e^(−t/τ)/R.
    For t > w the exact pulse response is A·h(t)·(τ/w)(e^(w/τ) − 1).  The largest
    difference (normalised by max h = A/R) is at t = w:
        e^(−w/τ)·[(τ/w)(e^(w/τ) − 1) − 1] ≈ w/(2τ)   — first order in w.
    """

    def test_error_follows_theory_and_vanishes(self):
        L, A = lab(), P(1.0) * 0.01
        dt = L.tau / 10000
        errs = []
        for k in (1000, 100, 10):                       # w = τ/10, τ/100, τ/1000
            w = k * dt
            r = L.simulate(pulse(A, w), 1.0, dt)
            h = A * L.impulse_response(r['t'])['dV']
            m = r['t'] >= w
            err = np.max(np.abs(r['dV'][m] - h[m])) / h.max()
            theory = math.exp(-w / L.tau) * ((L.tau / w) * math.expm1(w / L.tau) - 1.0)
            self.assertAlmostEqual(err / theory, 1.0, delta=1e-3, msg=f"w = {w}")
            exact = L.exact_lti(pulse(A, w), r['t'])['dV']
            self.assertLess(np.max(np.abs(r['dV'] - exact)) / h.max(), 1e-8)
            errs.append(err)
        self.assertLess(errs[1], 0.01)                  # < 1 % at w = τ/100
        self.assertAlmostEqual(errs[1] / errs[2], 10.0, delta=0.1)   # linear in w as w → 0


class TestC_HarmonicResponse(unittest.TestCase):
    """Steady-state sine response vs G(jω); tolerances 0.5 % gain, 0.5° phase (achieved ≪)."""

    FREQS = [0.1, 0.5, 1.0, 2.0, 5.0]

    def _check(self, L, output, amp):
        Gn = numeric_frequency_response(L, self.FREQS, amp, output, dt=1e-3)
        Ga = L.transfer(self.FREQS, output)
        np.testing.assert_array_less(np.abs(np.abs(Gn) / np.abs(Ga) - 1.0), 0.005)
        np.testing.assert_array_less(np.abs(np.degrees(np.angle(Gn / Ga))), 0.5)
        return Gn, Ga

    def test_airway_pressure_volume(self):
        L = lab()
        Gn, Ga = self._check(L, 'dV', P(1.0))
        w = 2 * np.pi * np.array(self.FREQS)
        np.testing.assert_allclose(np.abs(Ga), 1 / np.hypot(L.E, w * L.R), rtol=1e-12)
        np.testing.assert_allclose(np.angle(Ga), -np.arctan(w * L.R / L.E), atol=1e-12)

    def test_circuit_inflow_flow(self):
        self._check(lab(location='circuit_inflow'), 'Q', 1e-4)

    def test_full_response_transient_plus_steady(self):
        L, amp, f = lab(), P(2.0), 0.5
        r = L.simulate(sine(amp, f), 4.0, 1e-3)
        a = L.analytic_sine(r['t'], amp, f)
        self.assertLess(np.max(np.abs(r['dV'] - a['dV'])), 1e-6 * amp * a['gain'])
        late = r['t'] > 10 * L.tau                      # transient term e^-10 ≈ 4.5e-5
        self.assertLess(np.max(np.abs(r['dV'][late] - a['steady'][late])), 1e-4 * amp * a['gain'])


class TestD_Superposition(unittest.TestCase):
    """LTI lung, zero initial conditions: y(u1 + u2) = y(u1) + y(u2)."""

    def test_superposition_linear_lung(self):
        for loc in ('airway_pressure', 'pressure_command'):
            L = lab(location=loc)
            u1, u2 = pulse(P(3.0) * 0.05, 0.05), sine(P(1.0), 0.7)
            T, dt = 3.0, 1e-3
            y12 = L.simulate(lambda t: u1(t) + u2(t), T, dt)['dV']
            y1, y2 = L.simulate(u1, T, dt)['dV'], L.simulate(u2, T, dt)['dV']
            self.assertLess(np.max(np.abs(y12 - y1 - y2)), 1e-10 * np.max(np.abs(y12)), msg=loc)


class TestE_ParameterSensitivity(unittest.TestCase):

    def test_time_constant_gain_and_initial_flow(self):
        dP = P(5.0)
        for R, C in ((5, 50), (10, 50), (5, 25), (20, 100)):
            L = lab(R, C)
            r = L.simulate(step(dP), 20 * L.tau, L.tau / 500)
            dV_inf = r['dV'][-1]
            self.assertAlmostEqual(dV_inf / (ML(C) / P(1.0) * dP), 1.0, places=6)    # ΔV∞ = C·ΔP
            t63 = np.interp(1 - math.exp(-1), r['dV'] / dV_inf, r['t'])
            self.assertAlmostEqual(t63 / (R * C * 1e-3), 1.0, delta=2e-3)           # τ = R·C
            self.assertAlmostEqual(r['Q'][1] / (dP / L.R) / math.exp(-r['t'][1] / L.tau), 1.0, places=5)

    def test_coupled_plant_vt_scales_with_compliance(self):
        vt = {}
        for C in (25.0, 50.0):
            _, _, tr = run_simulation('PCV', 16.0, C=C)
            last = tr['time_s'] > 10.0
            vt[C] = np.ptp(tr['lung_vol_ml'][last])
        # Coupled first-order estimate: VT = C·ΔP·(1 − e^(−Ti/τ)), τ = (R + R_insp)·C
        for C in vt:
            est = C * 15.0 * (1 - math.exp(-1.0 / ((5.0 + 2.0) * C * 1e-3)))
            self.assertAlmostEqual(vt[C] / est, 1.0, delta=0.05, msg=f"C={C}")

    def test_coupled_plant_peak_pressure_rises_with_resistance(self):
        peaks = [np.max(run_simulation('VCV', 7.0, R=R)[2]['Paw_cmh2o']) for R in (5.0, 15.0)]
        # constant 0.5 L/s flow: extra resistive drop ≈ ΔR·Q = 10·0.5 = 5 cmH₂O
        self.assertAlmostEqual(peaks[1] - peaks[0], 5.0, delta=0.5)


class TestF_NumericalConvergence(unittest.TestCase):

    def _step_error(self, L, dt, method):
        r = L.simulate(step(P(5.0)), 1.0, dt, method)
        return np.max(np.abs(r['dV'] - L.analytic_step(r['t'], P(5.0))['dV']))

    def test_rk4_fourth_order_euler_first_order(self):
        L = lab()
        rk = [self._step_error(L, dt, 'rk4') for dt in (0.02, 0.01, 0.005)]
        eu = [self._step_error(L, dt, 'euler') for dt in (0.02, 0.01, 0.005)]
        for a, b in zip(rk, rk[1:]):
            self.assertTrue(12 < a / b < 20, f"RK4 ratio {a / b}")
        for a, b in zip(eu, eu[1:]):
            self.assertTrue(1.8 < a / b < 2.3, f"Euler ratio {a / b}")

    def test_independent_integrators_agree(self):
        L = lab(E2=20.0)            # nonlinear: no closed form, compare RK4 with Radau
        u = multisine([P(2.0), P(1.0)], [0.3, 1.7])
        a = L.simulate(u, 2.0, 1e-3, 'rk4')['dV']
        b = L.simulate(u, 2.0, 1e-3, 'Radau')['dV']
        self.assertLess(np.max(np.abs(a - b)), 1e-6 * np.max(np.abs(a)))

    def test_coupled_plant_converges_with_dt(self):
        """
        Full plant, fixed valve schedule (switch times on every grid, no controller
        quantisation), compared on a common 5 ms sample grid with a dt = 0.3125 ms
        reference.  Measured: halving dt cuts the error ≥ 16× (RK4); at the default
        dt = 2.5 ms the error is < 0.05 cmH₂O.  At 5 ms the fast expiratory transient
        right after a valve switch (τ ≈ R_exp·C_tubing ≈ 10 ms) is under-resolved.
        """
        def run(dt):
            p = AnesthesiaMachinePlant()
            p.patient.enable_spontaneous_breathing(True, 15.0, 4.0)
            p.set_valve('peep_target_cmh2o', 5.0)
            p.set_valve('insp_pressure_target_cmh2o', 20.0)
            stride, out = int(round(0.005 / dt)), []
            for i in range(int(round(3.0 / dt))):
                on = 0.5 <= i * dt + 1e-12 < 1.5
                p.set_valve('insp_valve_open', on)
                p.set_valve('exp_valve_open', not on)
                p.step(dt)
                if (i + 1) % stride == 0:
                    s = p.get_states()
                    out.append((s['Paw_cmh2o'], s['lung_vol_ml']))
            return np.array(out)
        ref = run(0.0003125)
        errs = [np.max(np.abs(run(dt) - ref), axis=0) for dt in (0.005, 0.0025, 0.00125)]
        self.assertLess(errs[1][0], 0.05)            # cmH₂O at the default dt
        self.assertLess(errs[1][1], 0.05)            # mL
        self.assertGreater(errs[0][0] / errs[1][0], 16.0)
        self.assertGreater(errs[1][0] / errs[2][0], 16.0)


class TestG_CouplingConsistency(unittest.TestCase):

    def test_lung_inflow_equals_circuit_outflow_in_rhs(self):
        p = AnesthesiaMachinePlant()
        p.patient.enable_spontaneous_breathing(True, 12.0, 6.0)
        s = p.state
        s[I_V] = ML(120.0)
        for t in (0.3, 1.0, 3.0):
            ds = p.ode_rhs(t, s)
            P_yp = p.circuit.y_piece.pressure_at(s[I_YP].sum())
            k = P_yp / (8.314 * p.circuit.y_piece.temperature)
            self.assertAlmostEqual(ds[I_LUNG], k * ds[I_V], delta=1e-15 * abs(k * ds[I_V]) + 1e-20)

    def test_sealed_circuit_effort_conserves_gas(self):
        # Regression for the original bug (lung inflated to 1920 mL from nothing).
        p = AnesthesiaMachinePlant(valve_tau_s=0.0)
        p.mixer.set_flows(0.0, 0.0, 0.0)
        p.set_valve('exp_valve_open', 0.0)
        p.set_valve('insp_valve_open', 0.0)
        p.patient.enable_spontaneous_breathing(True, 12.0, 5.0)
        n0 = p.state[I_YP].sum()
        min_paw = 0.0
        for _ in range(1000):                                         # 2 s, effort active 0–1.65 s
            p.step(0.002)
            s = p.state
            self.assertLess(abs((n0 - s[I_YP].sum()) - s[I_LUNG]), 1e-12 * n0)
            self.assertLess(p.get_states()['lung_vol_ml'], 20.0)     # only tubing gas available
            min_paw = min(min_paw, p.get_states()['Paw_cmh2o'])
        self.assertLess(min_paw, -3.0)        # effort against an occluded airway: Paw goes negative
        self.assertLess(abs(p.mass_balance_residual()), 1e-12 * n0)

    def test_total_mass_balance_ventilated_with_leak(self):
        plant, _, _ = run_simulation('PCV', 20.0, effort_cmh2o=3.0, leak_lpm=5.0)
        self.assertLess(abs(plant.mass_balance_residual()), 1e-12)

    def test_closed_circle_regressions(self):
        res = {}
        for fio2 in (0.3, 0.8):
            plant, ctrl, tr = run_simulation('VCV', 180.0, fio2=fio2, fgf_lpm=4.0)
            res[fio2] = tr
        tr = res[0.8]
        last = tr['time_s'] > 170.0
        self.assertGreater(tr['fao2'][-1], 0.5)                                # FiO₂ reaches the alveoli
        self.assertGreater(tr['fao2'][-1] - res[0.3]['fao2'][-1], 0.3)
        self.assertLess(np.max(tr['Pbellows_cmh2o']), 3.0)                    # no bellows pressure creep
        ee = tr['insp_active'][last] < 0.5
        self.assertAlmostEqual(np.min(tr['Paw_cmh2o'][last][ee]), 5.0, delta=0.5)   # PEEP held
        self.assertAlmostEqual(np.min(tr['lung_vol_ml'][last]), 50.0 * 5.0, delta=25.0)  # EELV = C·PEEP
        self.assertGreater(plant.get_states()['co2_absorber_efficiency'], 0.985)
        self.assertTrue(25.0 < tr['etco2_mmhg'][-1] < 50.0)

    def test_peep_raises_end_expiratory_volume(self):
        eelv = []
        for peep in (5.0, 10.0):
            _, _, tr = run_simulation('PCV', 20.0, peep=peep)
            eelv.append(np.min(tr['lung_vol_ml'][tr['time_s'] > 12.0]))
        self.assertAlmostEqual(eelv[1] - eelv[0], 50.0 * 5.0, delta=25.0)

    def test_leak_reduces_delivered_volume(self):
        trs = [run_simulation('VCV', 12.0, leak_lpm=L)[2] for L in (0.0, 20.0)]
        vt = [np.ptp(tr['lung_vol_ml'][tr['time_s'] > 6.0]) for tr in trs]
        self.assertLess(vt[1], vt[0] - 20.0)

    def test_unphysical_state_raises_instead_of_clipping(self):
        p = AnesthesiaMachinePlant()
        p.set_valve('insp_pressure_target_cmh2o', 30.0)
        p.set_valve('insp_valve_open', 1.0)
        with self.assertRaises(SimulationError):
            for _ in range(50):
                p.step(0.5, method='euler')          # absurd step → must fail loudly


class TestH_NonlinearModel(unittest.TestCase):
    """Pel(V) = E1·V + E2·V² with E2 = 20 cmH₂O/L²: verified on its own terms."""

    def test_quasi_static_pv_curve(self):
        L = lab(E2=20.0, P0=0.0)
        ramp = lambda t: P(20.0) * t / 100.0                     # 0 → 20 cmH₂O in 100 s ≫ τ
        r = L.simulate(ramp, 100.0, 5e-3)
        Veq = np.array([L.lung.equilibrium_volume(p) for p in r['Paw']])
        # quasi-static lag: V trails Veq(Paw) by about τ_local·Q ≤ R·C·max|Q|  (≈ 2.5 mL here)
        lag_bound = L.lung.R * L.lung.C * np.max(np.abs(r['Q']))
        self.assertLess(np.max(np.abs(r['V'] - Veq)[r['t'] > 5.0]), lag_bound)
        resid = r['Paw'] - L.lung.R * r['Q'] - np.array([L.lung.elastic_pressure(v) for v in r['V']])
        self.assertLess(np.max(np.abs(resid)), 1e-9)              # equation of motion satisfied

    def test_superposition_is_violated(self):
        L = lab(E2=20.0)
        u1, u2 = step(P(10.0)), step(P(10.0), t0=0.5)
        T, dt = 2.0, 1e-3
        y12 = L.simulate(lambda t: u1(t) + u2(t), T, dt)['dV']
        y1, y2 = L.simulate(u1, T, dt)['dV'], L.simulate(u2, T, dt)['dV']
        self.assertGreater(np.max(np.abs(y12 - y1 - y2)) / np.max(np.abs(y12)), 0.01)

    def test_small_signal_matches_linearisation(self):
        L = lab(E2=20.0, P0=10.0)
        f = 0.5
        Ga = L.transfer([f])[0]                       # uses E = local elastance at V0
        errs = []
        for amp in (4.0, 1.0, 0.25):
            G = numeric_frequency_response(L, [f], P(amp), dt=1e-3)[0]
            errs.append(abs(G / Ga - 1.0))
        self.assertGreater(errs[0] / errs[1], 8.0)    # first-harmonic distortion ∝ amp²
        self.assertGreater(errs[1] / errs[2], 8.0)
        self.assertLess(errs[2], 1e-3)

    def test_identification_recovers_nonlinear_parameters(self):
        L = lab(E2=20.0)
        r = L.simulate(multisine([P(4.0), P(2.0), P(1.0)], [0.2, 0.7, 2.3]), 20.0, 1e-3)
        est = identify(r['Paw'], r['Pmus'], r['V'], r['Q'], nonlinear=True)
        self.assertAlmostEqual(est['R_cmh2o_s_l'], 5.0, places=4)
        self.assertAlmostEqual(est['C_ml_cmh2o'], 50.0, places=3)
        self.assertAlmostEqual(est['E2_cmh2o_l2'], 20.0, places=2)


# ---------------------------------------------------------------------------
class TestVentilationModes(unittest.TestCase):
    """Firmware + plant together (Mode A)."""

    def test_vcv_delivers_set_volume(self):
        _, _, tr = run_simulation('VCV', 16.0)
        vt = np.ptp(tr['lung_vol_ml'][tr['time_s'] > 10.0])
        # set 30 L/min × 1 s = 500 mL, minus gas compressed in the 2 mL/cmH₂O tubing
        self.assertTrue(450.0 < vt <= 505.0, vt)

    def test_pcv_reaches_target_pressure(self):
        _, ctrl, tr = run_simulation('PCV', 16.0)
        target = ctrl.settings.peep_cmh2o + ctrl.settings.pressure_control_cmh2o
        self.assertAlmostEqual(np.max(tr['Paw_cmh2o'][tr['time_s'] > 10.0]), target, delta=1.0)

    def test_psv_without_effort_gives_no_breaths_and_apnea_alarm(self):
        # The circuit starts at 0 cmH₂O (< PEEP − 2), which auto-triggers ONE start-up
        # breath at the end of the 0.5 s lockout; after that there must be none.
        _, _, tr = run_simulation('PSV', 40.0)
        self.assertEqual(len(rising_edges(tr['insp_active'])), 1)
        self.assertEqual(len(rising_edges(tr['insp_active'][tr['time_s'] > 2.0])), 0)
        self.assertIn('Apnea detected', tr['alarms'][-1])

    def test_psv_follows_patient_effort(self):
        _, ctrl, tr = run_simulation('PSV', 40.0, effort_cmh2o=6.0, effort_rate_bpm=15.0)
        late = tr['time_s'] > 10.0
        n = len(rising_edges(tr['insp_active'][late]))
        self.assertIn(n, (7, 8))                     # 30 s at one effort per 4 s
        self.assertEqual(tr['alarms'][-1], [])

    def test_simv_mixes_mandatory_and_spontaneous(self):
        _, ctrl, tr = run_simulation('SIMV', 40.0, effort_cmh2o=6.0, effort_rate_bpm=25.0)
        target = ctrl.settings.peep_cmh2o + ctrl.settings.pressure_control_cmh2o
        late = tr['time_s'] > 10.0
        paw, ins = tr['Paw_cmh2o'][late], tr['insp_active'][late]
        edges = rising_edges(ins)
        n = int(round(0.9 / (tr['time_s'][1] - tr['time_s'][0])))
        peaks = [np.max(paw[i:i + n]) for i in edges]            # within 0.9 s of each breath start
        mandatory = sum(abs(pk - target) < 1.0 for pk in peaks)
        self.assertIn(mandatory, (5, 6, 7))                      # 30 s at 12 /min
        self.assertGreater(len(peaks) - mandatory, 0)            # spontaneous PSV breaths too

    def test_mode_switching_mid_breath_stays_physical(self):
        plant, ctrl, _ = run_simulation('VCV', 6.0)              # ends mid-inspiration
        for mode in ('PCV', 'PSV', 'SIMV', 'MAN/SPONT', 'HLM', 'MON', 'S-PCV', 'VCV'):
            ctrl.settings.mode = mode
            for _ in range(600):
                ctrl.step(0.005)
                plant.step(0.005)
                self.assertLess(plant.get_states()['Paw_cmh2o'], 45.0)
        self.assertTrue(np.isfinite(plant.state).all())



class TestFrontPanelModesAndMonitoring(unittest.TestCase):
    """Modes behind the previously disabled buttons, monitoring values, alarm handling."""

    def test_monitoring_recovers_passive_mechanics(self):
        _, _, tr = run_simulation('VCV', 30.0, R=10.0, C=30.0)
        mon = compute_monitoring(tr['time_s'], tr['Paw_cmh2o'], tr['flow_lpm'], tr['lung_vol_ml'])
        self.assertAlmostEqual(mon['Cstat'], 30.0, delta=0.5)
        self.assertAlmostEqual(mon['Resist'], 10.0, delta=0.2)
        self.assertAlmostEqual(mon['Freq'], 12.0, delta=0.1)
        self.assertAlmostEqual(mon['PEEP'], 5.0, delta=0.5)
        self.assertAlmostEqual(mon['MV'], mon['VTe'] * mon['Freq'] / 1000.0, places=9)

    def test_spcv_follows_patient_pcv_does_not(self):
        n = {}
        for mode in ('PCV', 'S-PCV'):
            _, _, tr = run_simulation(mode, 40.0, effort_cmh2o=6.0, effort_rate_bpm=15.0)
            n[mode] = len(rising_edges(tr['insp_active'][tr['time_s'] > 10.0]))
        self.assertIn(n['PCV'], (6, 7))            # machine rate 12 /min over 30 s
        self.assertGreater(n['S-PCV'], n['PCV'])    # patient rate 15 /min drives S-PCV

    def test_man_spont_patient_breathes_through_circle(self):
        _, _, tr = run_simulation('MAN/SPONT', 40.0, effort_cmh2o=5.0)
        mon = compute_monitoring(tr['time_s'], tr['Paw_cmh2o'], tr['flow_lpm'], tr['lung_vol_ml'])
        self.assertGreater(mon['VTe'], 100.0)
        self.assertAlmostEqual(mon['Freq'], 15.0, delta=0.2)
        self.assertEqual(tr['alarms'][-1], [])

    def test_man_spont_passive_patient_is_apneic(self):
        # Fresh gas slowly pressurises the bag towards the APL setting (static drift of a
        # few mL), but there are no breaths: inspiratory flow never reaches 2 L/min.
        _, _, tr = run_simulation('MAN/SPONT', 40.0)
        self.assertLess(np.max(tr['flow_lpm'][tr['time_s'] > 5.0]), 2.0)
        self.assertIn('Apnea detected', tr['alarms'][-1])

    def test_hlm_static_peep_without_apnea_alarm(self):
        _, ctrl, tr = run_simulation('HLM', 60.0)
        late = tr['time_s'] > 10.0
        self.assertAlmostEqual(np.mean(tr['Paw_cmh2o'][late]), ctrl.settings.peep_cmh2o, delta=0.5)
        self.assertLess(np.ptp(tr['lung_vol_ml'][late]), 5.0)
        self.assertEqual(tr['alarms'][-1], [])

    def test_alarm_reset_and_apnea_timer_restart_on_mode_change(self):
        plant, ctrl, tr = run_simulation('PSV', 40.0)
        self.assertIn('Apnea detected', tr['alarms'][-1])
        ctrl.settings.mode = 'HLM'
        for _ in range(4000):                       # 10 s of bypass
            alarms = ctrl.step(0.0025)
            plant.step(0.0025)
        ctrl.alarm_mgr.reset(ctrl.current_time)
        ctrl.settings.mode = 'VCV'
        alarms = ctrl.step(0.0025)
        self.assertEqual(alarms, [])                # latched alarm acknowledged, timer restarted
        events = [e for _, _, e in ctrl.alarm_mgr.log]
        self.assertEqual(events[:3], ['ON', 'OFF', 'RESET'])

if __name__ == '__main__':
    unittest.main()
