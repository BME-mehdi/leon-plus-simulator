"""
lung.py
=======
Respiratory-system mechanics of the patient (no gas composition, no circuit).

Conventions (used everywhere in the simulator)
----------------------------------------------
* Pressures are GAUGE, i.e. relative to atmospheric pressure, in Pa.
* V is the lung volume ABOVE THE RELAXATION VOLUME (the FRC reached at
  Paw = 0 and Pmus = 0), in m³.  V̇ = dV/dt > 0 is inspiration.
* Pmus >= 0 is INSPIRATORY muscle effort (it adds to the airway pressure).

Equation of motion (single compartment):

    Paw(t) + Pmus(t) = R·V̇(t) + Pel(V),      Pel(V) = E1·V + E2·V²

With E2 = 0 this is the linear RC model, E1 = E = 1/C.  Writing
ΔV = V − V_EE with Pel(V_EE) = PEEP gives the usual clinical form
Paw + Pmus = R·ΔV̇ + E·ΔV + PEEP, i.e. PEEP raises end-expiratory volume by C·PEEP.

Extension point: subclass LungMechanics and override `elastic_pressure`,
`local_elastance` (and `flow` for a non-ohmic resistance) — the plant and the
response laboratory only use these methods.
"""
from __future__ import annotations

import math
from typing import Optional

from utils import cc


class LungMechanics:
    """Single-compartment respiratory mechanics with optional volume-dependent elastance."""

    R_RANGE = (0.5, 100.0)     # cmH₂O·s/L
    C_RANGE = (5.0, 200.0)     # mL/cmH₂O
    E2_RANGE = (0.0, 100.0)    # cmH₂O/L²  (0 = linear; >0 = stiffening at high volume)

    def __init__(self, R_cmh2o_s_l: float = 5.0, C_ml_cmh2o: float = 50.0,
                 E2_cmh2o_l2: float = 0.0) -> None:
        for name, v, (lo, hi) in (('R', R_cmh2o_s_l, self.R_RANGE),
                                  ('C', C_ml_cmh2o, self.C_RANGE),
                                  ('E2', E2_cmh2o_l2, self.E2_RANGE)):
            if not (lo <= v <= hi):
                raise ValueError(f"{name}={v} outside physiological range [{lo}, {hi}]")
        self.R_cmh2o_s_l = float(R_cmh2o_s_l)
        self.C_ml_cmh2o = float(C_ml_cmh2o)
        self.E2_cmh2o_l2 = float(E2_cmh2o_l2)
        self.R  = cc.cmh2o_to_pa(R_cmh2o_s_l) / cc.lps_to_m3s(1.0)    # Pa·s/m³
        self.E1 = cc.cmh2o_to_pa(1.0) / cc.ml_to_m3(C_ml_cmh2o)       # Pa/m³
        self.E2 = cc.cmh2o_to_pa(E2_cmh2o_l2) / 1.0e-6                # Pa/m⁶ (1 L² = 1e-6 m⁶)

    @property
    def C(self) -> float:
        """Linear (zero-volume) compliance, m³/Pa."""
        return 1.0 / self.E1

    def elastic_pressure(self, V: float) -> float:
        return self.E1 * V + self.E2 * V * V

    def local_elastance(self, V: float) -> float:
        """dPel/dV at V — the elastance of the model linearised around V."""
        return self.E1 + 2.0 * self.E2 * V

    def flow(self, Paw: float, Pmus: float, V: float) -> float:
        """V̇ = (Paw + Pmus − Pel(V)) / R   (m³/s)."""
        return (Paw + Pmus - self.elastic_pressure(V)) / self.R

    def equilibrium_volume(self, P: float) -> float:
        """Volume where Pel(V) = P (static equilibrium at distending pressure P)."""
        if self.E2 == 0.0:
            return P / self.E1
        return (-self.E1 + math.sqrt(self.E1 ** 2 + 4.0 * self.E2 * P)) / (2.0 * self.E2)

    def tau(self, V0: float = 0.0) -> float:
        """Time constant R/E of the (linearised) model at V0, s."""
        return self.R / self.local_elastance(V0)


class MuscleEffort:
    """
    Prescribed inspiratory muscle pressure Pmus(t) — an EXCITATION INPUT, not a response.

    Each cycle of period 60/rate: Pmus = Pmax·sin²(π·t'/Ti) for t' < Ti, else 0
    (smooth onset and release).  The resulting flow, volume and airway pressure
    come from solving the coupled ODEs, never from this profile directly.
    """

    def __init__(self, rate_bpm: float = 12.0, pmax_cmh2o: float = 5.0,
                 ti_s: Optional[float] = None, onset_s: float = 0.0) -> None:
        if not (1.0 <= rate_bpm <= 60.0):
            raise ValueError(f"rate_bpm={rate_bpm} outside [1, 60]")
        if not (0.0 <= pmax_cmh2o <= 30.0):
            raise ValueError(f"pmax_cmh2o={pmax_cmh2o} outside [0, 30]")
        self.period = 60.0 / rate_bpm
        self.ti = 0.33 * self.period if ti_s is None else float(ti_s)
        if not (0.0 < self.ti < self.period):
            raise ValueError(f"ti_s={self.ti} must lie in (0, {self.period})")
        self.rate_bpm = float(rate_bpm)
        self.pmax_cmh2o = float(pmax_cmh2o)
        self.pmax = cc.cmh2o_to_pa(pmax_cmh2o)
        self.onset = float(onset_s)

    def _t_cycle(self, t: float) -> Optional[float]:
        return None if t < self.onset else (t - self.onset) % self.period

    def pressure(self, t: float) -> float:
        tc = self._t_cycle(t)
        if tc is None or tc >= self.ti:
            return 0.0
        return self.pmax * math.sin(math.pi * tc / self.ti) ** 2

    def phase(self, t: float) -> str:
        """Patient respiratory state: 'active' (inspiratory effort) or 'relaxed'."""
        tc = self._t_cycle(t)
        return 'active' if tc is not None and tc < self.ti else 'relaxed'
