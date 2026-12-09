"""
digital_twin.py
===============
Lung digital twin fed ONLY by what an anesthesia workstation measures.

    machine ──read()──► MachineLink ──► DigitalTwin.update() ──► estimates + predictions

Read-only by design: nothing here sends a command to the machine.

Per breath the twin
  1. fits Rohrer mechanics  Paw = K1·Q + K2·Q|Q| + E·V + P0           (MEASURED)
  2. finds the airway tone τ for which the population-prior tree,
     sized from the patient data typed into the machine, reproduces K1    (INFERRED)
     — the model's airways widen with lung volume, so its pressure drop over the same
     measured (Q, V) samples goes through the same regression as the data (like for like)
  3. runs a bank of agent-uptake models (one per cardiac-output scale)
     driven by the measured inspired agent and flow, and keeps the one
     whose alveolar agent best matches the measured end-tidal agent       (INFERRED)

During development `VirtualLeonLink` plays the machine: it exposes from the
simulator only the signals a real LEON would export, never hidden states.
A real-device adapter implements the same read() (e.g. an ISO/IEEE 11073 SDC client).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.optimize import brentq

from airway_tree import AirwayTree, TreeMechanics, ETT_8MM, TISSUE, TONE_GRID, lung_stretch
from anesthetic import AgentPK, Perfusion
from constants import P_ATM, R_GAS, T_ROOM, T_BODY
from patient_lung import PatientLungModel, RegionalMechanics
from utils import cc

# Policy thresholds (configurable, advisory only — the twin never acts on the machine)
DRIVING_PRESSURE_LIMIT = 15.0   # cmH₂O; common practice. Amato 2015: RR 1.41 per +7 cmH₂O, no cut-off stated
STRAIN_LIMIT = 1.5              # VT/EELV; lower bound of injurious 1.5–2 in healthy pigs (Protti 2011)

LINK_KEYS = ('time_s', 'Paw_cmh2o', 'flow_lpm', 'agent_gas_pct', 'vaporizer_setpoint_pct')


@dataclass
class Demographics:
    """Patient data entered on the workstation at the start of the case."""
    height_cm: float = 175.0
    sex: str = 'M'
    age: float = 40.0
    weight_kg: float = 70.0


class VirtualLeonLink:
    """The simulator seen through a machine's data export: measurable signals only."""

    def __init__(self, plant) -> None:
        self._plant = plant

    def read(self) -> Dict[str, float]:
        s = self._plant.get_states()
        # Airway gas analyzer: inspired gas while flow goes in, expired (alveolar) gas while it comes out.
        # ponytail: ideal analyzer — no dead-space mixing, no sidestream delay (~2–3 s on real machines).
        s['agent_gas_pct'] = s['agent_yp_pct'] if s['flow_lpm'] >= 0 else s['agent_pct']
        return {k: s[k] for k in LINK_KEYS}


class DigitalTwin:
    CO_SCALES = np.geomspace(0.4, 2.5, 15)
    ONSET_LPM = 2.0          # breath onset = upward crossing of +2 L/min (as compute_monitoring)

    def __init__(self, demo: Demographics, ett=ETT_8MM, tissue=TISSUE,
                 lung: Optional[PatientLungModel] = None,
                 frc_l: Optional[float] = None) -> None:
        """lung: patient-specific anatomy from a doctor-confirmed chest X-ray (else population tree)."""
        self.demo = demo
        self.tree = AirwayTree(demo.height_cm, demo.sex, demo.age)
        self.lung = lung
        if lung is None:
            self.frc = self.tree.frc_l * 1e-3 if frc_l is None else float(frc_l)
            self.mech = TreeMechanics(self.tree, ett=ett, tissue=tissue, tone=0.0, frc_l=self.frc * 1e3)
        else:
            self.mech = RegionalMechanics(lung, ett=ett, tissue=tissue, tone=0.0)
            self.frc = lung.frc_l * 1e-3
        self.pks = [AgentPK(Perfusion(demo.weight_kg, s), age=demo.age) for s in self.CO_SCALES]
        # The bank differs only in cardiac output: step all models at once (AgentPK.derivatives, vectorised)
        self._lam = self.pks[0].p.lambda_bg
        self._Q = np.stack([pk.q for pk in self.pks])      # (n, 3) group blood flows
        self._Qc = self._Q.sum(axis=1)
        self._cap = self.pks[0].cap
        n = len(self.CO_SCALES)
        self.F_A = np.zeros(n)
        self.F_t = np.zeros((n, 3))
        self.sse = np.zeros(n)
        self.n_fet = 0
        self._t = None
        self._t_onset = None               # time of the last breath onset
        self._q_prev = 0.0
        self._v = 0.0                      # volume since last breath onset, m³
        self._buf = []                     # (Q, V, Paw) samples of the current breath
        self._F_I = 0.0                    # last inspired agent fraction
        self._F_E = 0.0                    # last expired agent fraction (→ end-tidal at onset)
        self.E = cc.cmh2o_to_pa(1.0) / 50e-6      # prior until the first fit
        self.peep = 0.0
        self.mv = 0.0
        self.est: Dict[str, object] = {}

    # ------------------------------------------------------------------
    def update(self, m: Dict[str, float]) -> None:
        """Feed one sample of machine data."""
        t, q = m['time_s'], cc.lpm_to_m3s(m['flow_lpm'])
        F_y = m['agent_gas_pct'] / 100.0
        if self._t is None:
            self._t = t
            return
        dt = t - self._t
        self._t = t
        onset = q > cc.lpm_to_m3s(self.ONSET_LPM) >= self._q_prev
        if onset:
            self._end_of_breath(self._F_E)
        self._q_prev = q
        self._v += q * dt
        paw = cc.cmh2o_to_pa(m['Paw_cmh2o'])
        self._buf.append((q, self._v, paw))
        if q > 0:
            self._F_I = F_y
        elif q < 0:
            self._F_E = F_y
        self._step_agent(q, F_y, paw, dt)

    def _step_agent(self, q: float, F_y: float, paw: float, dt: float) -> None:
        # ponytail: explicit Euler at the sample rate (tens of ms) — the agent time constants are seconds+
        n_in = max(q, 0.0) * (P_ATM + paw) / (R_GAS * T_ROOM)
        V_A = self.frc + self.peep / self.E + max(self._v, 0.0)
        P_A = P_ATM + paw
        N_A = P_A * V_A / (R_GAS * T_BODY)
        F_A, F_t = self.F_A, self.F_t
        dF_t = self._lam * self._Q * (F_A[:, None] - F_t) / self._cap
        F_v = np.einsum('ij,ij->i', self._Q, F_t) / self._Qc
        up = self._lam * self._Qc * (F_A - F_v) * P_A / (R_GAS * T_BODY)
        F_A += dt * (n_in * (F_y - F_A) - up * (1.0 - F_A)) / N_A
        F_t += dt * dF_t

    def _end_of_breath(self, F_et: float) -> None:
        buf, self._buf, self._v = np.array(self._buf), [], 0.0
        first, T_breath = self._t_onset is None, self._t - (self._t_onset or 0.0)
        self._t_onset = self._t
        if first or len(buf) < 20:          # the samples before the first onset are not a whole breath
            return
        Q, V, P = buf.T
        A = np.column_stack([Q, Q * np.abs(Q), V, np.ones_like(V)])
        (K1, K2, E, P0), *_ = np.linalg.lstsq(A, P, rcond=None)
        resid = float(np.sqrt(np.mean((A @ [K1, K2, E, P0] - P) ** 2)))
        # Pmus unknown: a pressure dip below the end-expiratory level means patient effort → don't trust the fit
        tail = P[-max(5, len(P) // 10):]
        effort = tail.min() < np.median(tail) - cc.cmh2o_to_pa(0.5)
        self.vt = float(np.ptp(V))
        self.mv = self.vt * 60.0 / T_breath
        if E > 0 and K1 > 0 and not effort:
            self.E, self.peep = float(E), float(np.median(tail))
            self.K1, self.K2, self.fit_rms = float(K1), float(K2), resid
            # volume above FRC of each sample: PEEP volume + volume since breath onset
            self.tone = self._solve_tone(K1, Q, self.peep / self.E + V, np.linalg.pinv(A)[0])
        if F_et > 1e-4:
            self.sse += (self.F_A - F_et) ** 2
            self.n_fet += 1
        self._publish(F_et, effort)

    def _model_K1(self, tau: float, Q: np.ndarray, V_rel: np.ndarray, k1_row: np.ndarray) -> float:
        """K1 the breath fit would report if the model at tone tau were the patient."""
        self.mech.set_tone(tau)
        return float(k1_row @ self.mech.resistive_dp(Q, V_rel))

    def _solve_tone(self, K1_meas: float, Q, V_rel, k1_row) -> float:
        f = lambda tau: self._model_K1(tau, Q, V_rel, k1_row) - K1_meas
        lo, hi = TONE_GRID[0], TONE_GRID[-1]
        if f(lo) >= 0:
            tau = lo                        # R at or below the relaxed prior → no measurable tone
        elif f(hi) <= 0:
            tau = hi
        else:
            tau = brentq(f, lo, hi, xtol=1e-4)
        self.mech.set_tone(tau)
        return tau

    def best_co_scale(self) -> float:
        """Minimum-SSE model, refined by a parabola through its neighbours (log scale)."""
        i = int(np.argmin(self.sse))
        if 0 < i < len(self.sse) - 1:
            x = np.log(self.CO_SCALES[i - 1:i + 2])
            a, b, _ = np.polyfit(x, self.sse[i - 1:i + 2], 2)
            if a > 0:
                return float(np.exp(np.clip(-b / (2 * a), x[0], x[2])))
        return float(self.CO_SCALES[i])

    def _publish(self, F_et: float, effort: bool) -> None:
        if not hasattr(self, 'K1'):
            return
        pk = self.pks[0]
        self.est = {
            'measured': {
                'K1_cmh2o_s_l': cc.pa_to_cmh2o(self.K1) * 1e-3,
                'K2_cmh2o_s2_l2': cc.pa_to_cmh2o(self.K2) * 1e-6,
                'C_ml_cmh2o': cc.cmh2o_to_pa(1.0) / self.E * 1e6,
                'fit_rms_cmh2o': cc.pa_to_cmh2o(self.fit_rms),
                'Fet_agent_pct': F_et * 100.0,
                'MAC': pk.mac(F_et),
                'effort_detected': bool(effort),
            },
            'inferred': {
                'airway_tone': self.tone,
                'co_scale': self.best_co_scale() if self.n_fet >= 3 else float('nan'),
                'generation_R_share': self.generation_share(),
            },
        }
        # Safety metrics on every path (population, X-ray, CT); the X-ray path refines EELV by region.
        eelv = self.frc + self.peep / self.E
        if self.lung is not None:
            eelv = self._publish_regional()
        dp = cc.pa_to_cmh2o(self.vt * self.E)
        d = self.demo
        pbw = (50.0 if d.sex == 'M' else 45.5) + 0.91 * (d.height_cm - 152.4)   # ARDSNet predicted body weight
        strain = self.vt / eelv
        alerts = []
        if dp > DRIVING_PRESSURE_LIMIT:
            alerts.append(f"Driving pressure {dp:.0f} > {DRIVING_PRESSURE_LIMIT:.0f} cmH₂O")
        if strain > STRAIN_LIMIT:
            alerts.append(f"Aerated-lung strain {strain:.2f} > {STRAIN_LIMIT}")
        self.est['measured']['driving_pressure_cmh2o'] = dp
        self.est['measured']['vt_ml_per_kg_pbw'] = self.vt * 1e6 / pbw
        self.est['inferred']['strain_global'] = strain
        self.est['inferred']['vt_max_ml'] = min(STRAIN_LIMIT * eelv,
                                                cc.cmh2o_to_pa(DRIVING_PRESSURE_LIMIT) / self.E) * 1e6
        self.est['alerts'] = alerts

    def regional(self, vt_m3: float) -> Dict[str, object]:
        """Quasi-static regional state for tidal volume vt.  With a tracheal tube the regional time
        constants (tens of ms) are far below the global one, so VT distributes ∝ C_k ∝ aerated FRC_k.
        Consequence ("baby lung", Gattinoni): strain is the same in every aerated region and equals
        VT / aerated EELV — the lung is small, not stiff.  What differs by region is how much of the
        tidal volume it receives per unit of lung (cf. an EIT ventilation map)."""
        w = self.mech.w
        C = 1.0 / self.E                                   # measured total compliance, m³/Pa
        eelv = self.lung.frc_aerated_k + C * w * self.peep  # PEEP inflates every region ∝ C_k
        return {'eelv_k': eelv, 'dv_k': vt_m3 * w,
                'ventilation_index_k': w / self.lung.region_fraction,   # 1 = average per unit lung volume
                'strain_global': vt_m3 / eelv.sum(),
                'vt_max_strain': STRAIN_LIMIT * eelv.sum()}

    def _publish_regional(self) -> float:
        """Regional extras; returns the aerated EELV (m³) used for the global strain."""
        reg = self.regional(self.vt)
        self.est['inferred'].update({
            'frc_anaesthetised_l': self.lung.frc_l,
            'aerated_frc_l': float(self.lung.frc_aerated_k.sum() * 1e3),
            'ventilation_index_k': reg['ventilation_index_k'],
            'dv_k_ml': reg['dv_k'] * 1e6,
        })
        return float(reg['eelv_k'].sum())

    def generation_share(self, Q_lps: float = 0.5, lam: float = 1.0) -> np.ndarray:
        """Inferred share of tree pressure drop per generation at Q and tissue stretch λ."""
        dp = self.tree.generation_dp(Q_lps * 1e-3, getattr(self, 'tone', 0.0), lam)
        return dp / dp.sum()

    def stretch(self, inspired_ml: float) -> float:
        """Tissue linear stretch λ from MEASURED volume: PEEP volume (C·PEEP) + volume inspired this breath."""
        return float(lung_stretch(self.frc, self.peep / self.E + max(inspired_ml, 0.0) * 1e-6))

    # ------------------------------------------------------------------ predictions
    def predict_ppeak(self, vt_ml: float, flow_lpm: float, peep_cmh2o: float) -> float:
        """VCV square-wave flow: Ppeak = PEEP + ΔP_res(Q, end-inspiratory volume) + E·Vt."""
        Q, V = cc.lpm_to_m3s(flow_lpm), cc.ml_to_m3(vt_ml)
        dp = float(self.mech.resistive_dp(Q, cc.cmh2o_to_pa(peep_cmh2o) / self.E + V))
        return peep_cmh2o + cc.pa_to_cmh2o(dp + self.E * V)

    def predict_time_to_mac(self, target_mac: float, F_I: Optional[float] = None,
                            horizon_s: float = 1800.0, dt: float = 0.5) -> Optional[float]:
        """Seconds until alveolar agent reaches target MAC, inspired agent held constant.
        ponytail: tidal ventilation replaced by its minute mean; fine on a minutes horizon."""
        i = int(np.argmin(self.sse)) if self.n_fet else int(np.argmin(np.abs(self.CO_SCALES - 1)))
        pk, F_A, F_t = self.pks[i], float(self.F_A[i]), self.F_t[i].copy()
        F_I = self._F_I if F_I is None else F_I
        n_in = self.mv * P_ATM / (R_GAS * T_ROOM)
        N_A = P_ATM * (self.frc + self.peep / self.E) / (R_GAS * T_BODY)
        for k in range(int(horizon_s / dt)):
            if pk.mac(F_A) >= target_mac:
                return k * dt
            dF_t, up = pk.derivatives(F_A, F_t, P_ATM)
            F_A += dt * (n_in * (F_I - F_A) - up * (1.0 - F_A)) / N_A
            F_t += dt * dF_t
        return None
