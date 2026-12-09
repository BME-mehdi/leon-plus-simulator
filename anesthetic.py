"""
anesthetic.py
=============
Volatile-agent pharmacokinetics (uptake into blood and tissues) and
pharmacodynamics on airway smooth muscle (bronchodilation).

PK: classic perfusion-limited compartments (Eger 1974; Mapleson 1973).
Arterial blood equilibrates with alveolar gas.  State = agent tension of each
tissue group, expressed as the equivalent alveolar mole fraction F_i:
    λ_t/g·V_i · dF_i/dt = λ_b/g·Q_i·(F_A − F_i)
    F_v = Σ Q_i F_i / Q_c
    uptake (mol/s) = λ_b/g · Q_c · (F_A − F_v) · P_A / (R·T_body)

PD: tone(t) = tone0 · (1 − Emax·m^γ / (EC50^γ + m^γ)),  m = arterial agent in MAC.
ponytail: Emax/EC50/γ are a plausible sigmoid, roughly matching the ~15 % fall in
respiratory resistance at 1.1 MAC sevoflurane (Rooke 1997); fit them to data
before trusting absolute numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from constants import R_GAS, T_BODY

GROUPS = ('VRG', 'muscle', 'fat')


@dataclass
class AgentParams:
    """Sevoflurane defaults."""
    lambda_bg: float = 0.65
    lambda_tb: dict = field(default_factory=lambda: {'VRG': 1.7, 'muscle': 3.1, 'fat': 48.0})
    mac40_pct: float = 2.05          # MAC at age 40 (vol %)
    emax: float = 0.8
    ec50_mac: float = 0.8
    gamma: float = 2.0


@dataclass
class Perfusion:
    """Cardiac output and tissue groups for a patient (Eger's 70 kg adult, scaled by weight)."""
    weight_kg: float = 70.0
    co_scale: float = 1.0            # multiplier on the allometric cardiac output

    @property
    def co_m3s(self) -> float:
        return 5.0e-3 / 60.0 * (self.weight_kg / 70.0) ** 0.75 * self.co_scale

    def groups(self):
        """(flow fraction, volume m³) per group."""
        w = self.weight_kg / 70.0
        return {'VRG': (0.75, 6e-3 * w), 'muscle': (0.18, 33e-3 * w), 'fat': (0.055, 14.5e-3 * w)}


class AgentPK:
    """Uptake model; pure functions of (F_A, tissue fractions) so the plant and the twin share it."""

    def __init__(self, perfusion: Perfusion = None, params: AgentParams = None, age: float = 40.0) -> None:
        self.perf = perfusion or Perfusion()
        self.p = params or AgentParams()
        # Mapleson 1996 age correction of MAC
        self.mac_pct = self.p.mac40_pct * 10 ** (-0.00269 * (age - 40.0))
        self._recompute()

    def _recompute(self) -> None:
        qc = self.perf.co_m3s
        g = self.perf.groups()
        self.q = np.array([g[k][0] * qc for k in GROUPS])
        self.cap = np.array([self.p.lambda_bg * self.p.lambda_tb[k] * g[k][1] for k in GROUPS])

    def set_co_scale(self, s: float) -> None:
        self.perf.co_scale = float(s)
        self._recompute()

    def venous(self, F_t: np.ndarray) -> float:
        return float(self.q @ F_t / self.q.sum())

    def derivatives(self, F_A: float, F_t: np.ndarray, P_A_abs: float):
        """(dF_t/dt, uptake mol/s).  Uptake is removed from the alveolar agent."""
        dF = self.p.lambda_bg * self.q * (F_A - F_t) / self.cap
        uptake = self.p.lambda_bg * self.q.sum() * (F_A - self.venous(F_t)) * P_A_abs / (R_GAS * T_BODY)
        return dF, uptake

    def mac(self, F_A: float) -> float:
        return F_A * 100.0 / self.mac_pct

    def tone(self, tone0: float, F_A: float) -> float:
        m = max(self.mac(F_A), 0.0)
        p = self.p
        return tone0 * (1.0 - p.emax * m ** p.gamma / (p.ec50_mac ** p.gamma + m ** p.gamma))
