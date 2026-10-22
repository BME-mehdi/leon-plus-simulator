"""
physics.py
==========
Core physics engine simulating ideal gas laws, compliant compartments, and flow dynamics.
Usage: `from physics import GasNode, GasMixture, ExpiratoryLimbBranch, ReliefValve, CO2Absorber, rk4_step`
Contains the low-level lumped-parameter models that are used to build up larger clinical components.
"""
from __future__ import annotations
import copy
import math
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from constants import *
from utils import cc, ClinicalConverter

# 1.  Integrator (shared by the plant and the response laboratory)
# ---------------------------------------------------------------------------

def rk4_step(f: Callable[[float, np.ndarray], np.ndarray], t: float,
             y: np.ndarray, dt: float) -> np.ndarray:
    """One classical 4th-order Runge-Kutta step of y' = f(t, y)."""
    k1 = f(t, y)
    k2 = f(t + dt / 2, y + dt / 2 * k1)
    k3 = f(t + dt / 2, y + dt / 2 * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


# 2.  GasMixture
# ---------------------------------------------------------------------------

COMPONENTS: Tuple[str, ...] = ('O2', 'N2', 'N2O', 'CO2', 'agent', 'He')


class GasMixture:
    """
    Molar composition of a gas mixture.

    Attributes
    ----------
    fractions : Dict[str, float]
        Mole fractions (sum = 1.0). Keys from COMPONENTS.
    total_moles : float
        Total moles of gas in the associated compartment.
    """

    def __init__(
        self,
        fractions: Optional[Dict[str, float]] = None,
        total_moles: float = 0.0,
    ) -> None:
        f: Dict[str, float] = {c: 0.0 for c in COMPONENTS}
        if fractions is not None:
            for k, v in fractions.items():
                if k in f:
                    f[k] = float(v)
            s = sum(f.values())
            if abs(s - 1.0) > 1e-9:
                f['N2'] = max(0.0, f['N2'] + (1.0 - s))
        else:
            f['O2'] = 0.21
            f['N2'] = 0.79
        self.fractions: Dict[str, float] = f
        self.total_moles: float = float(total_moles)

    def normalise(self) -> None:
        s = sum(self.fractions.values())
        if s > 1e-12:
            for k in self.fractions:
                self.fractions[k] /= s
        else:
            self.fractions = {c: 0.0 for c in COMPONENTS}
            self.fractions['O2'] = 0.21
            self.fractions['N2'] = 0.79

    def get_partial_pressure(self, component: str, total_pressure: float) -> float:
        """Dalton's law: P_i = f_i · P_total"""
        return self.fractions.get(component, 0.0) * total_pressure

    def add_flow(self, other: 'GasMixture', n_added: float) -> None:
        """Mix n_added moles of *other* into this mixture (in-place)."""
        if n_added <= 0.0:
            return
        n0  = self.total_moles
        n1  = n0 + n_added
        if n1 < 1e-30:
            return
        for c in COMPONENTS:
            self.fractions[c] = (
                self.fractions.get(c, 0.0) * n0
                + other.fractions.get(c, 0.0) * n_added
            ) / n1
        self.total_moles = n1
        self.normalise()

    def remove_flow(self, n_removed: float) -> None:
        """Remove n_removed moles (composition unchanged)."""
        self.total_moles = max(0.0, self.total_moles - n_removed)

    def clone(self) -> 'GasMixture':
        return copy.deepcopy(self)

    @classmethod
    def pure(cls, component: str, total_moles: float = 1.0) -> 'GasMixture':
        f = {c: 0.0 for c in COMPONENTS}
        f[component] = 1.0
        return cls(f, total_moles)

    @classmethod
    def air(cls, total_moles: float = 1.0) -> 'GasMixture':
        return cls({'O2': 0.21, 'N2': 0.79}, total_moles)

    def __repr__(self) -> str:
        parts = ", ".join(
            f"{k}={v*100:.2f}%" for k, v in self.fractions.items() if v > 1e-5
        )
        return f"GasMixture({parts}, n={self.total_moles:.4g} mol)"


# ---------------------------------------------------------------------------
# 3.  GasNode
# ---------------------------------------------------------------------------

class GasNode:
    """
    Lumped-parameter gas compartment (ideal gas law).

    Modes:
      * Fixed-volume  (compliance=None):  P = nRT/V
      * Compliant     (compliance given): V = V_rest + C*(P - P_ref)
            Quadratic solved for P given n.
      * Source        (is_source=True):   fixed pressure, infinite reservoir.
    """

    def __init__(
        self,
        name: str,
        volume: float,
        mixture: Optional[GasMixture] = None,
        compliance: Optional[float] = None,
        temperature: float = T_ROOM,
        p_ref: float = P_ATM,
        is_source: bool = False,
        source_pressure: float = P_ATM,
        volume_rest: Optional[float] = None,
    ) -> None:
        self.name = name
        self.volume = float(volume)
        self.volume_rest = float(volume_rest if volume_rest is not None else volume)
        self.mixture = mixture if mixture is not None else GasMixture.air()
        self.compliance = compliance
        self.temperature = float(temperature)
        self.p_ref = float(p_ref)
        self.is_source = is_source
        self.source_pressure = float(source_pressure)
        if not self.is_source:
            self.mixture.total_moles = (p_ref * self.volume) / (R_GAS * self.temperature)

    @property
    def pressure(self) -> float:
        return self.pressure_at(self.mixture.total_moles)

    def pressure_at(self, n: float) -> float:
        """Absolute pressure (Pa) this node would have holding n moles."""
        if self.is_source:
            return self.source_pressure
        T = self.temperature
        if self.compliance is None:
            V = max(self.volume, 1e-12)
            return n * R_GAS * T / V
        else:
            C, Vr = self.compliance, self.volume_rest
            nRT = n * R_GAS * T
            a, b, c = C, Vr - C * self.p_ref, -nRT
            disc = b*b - 4.0*a*c       # >= b² for n >= 0
            return (-b + math.sqrt(disc)) / (2.0 * a)

    def set_volume_from_pressure(self, P: float) -> None:
        if self.compliance is None:
            raise ValueError(f"Node '{self.name}' is not compliant.")
        self.volume = max(0.0, self.volume_rest + self.compliance * (P - self.p_ref))

    def __repr__(self) -> str:
        return (f"GasNode('{self.name}', "
                f"P={cc.pa_to_cmh2o(self.pressure - P_ATM):.1f} cmH₂O gauge, "
                f"V={cc.m3_to_ml(self.volume):.1f} mL)")


# ---------------------------------------------------------------------------
# 4.  Branch (abstract)
# ---------------------------------------------------------------------------

class Branch(ABC):
    """Connector between two GasNodes. Positive flow = from → to."""

    def __init__(self, name: str, node_from: GasNode, node_to: GasNode) -> None:
        self.name = name
        self.node_from = node_from
        self.node_to = node_to

    @abstractmethod
    def get_flow(self) -> Tuple[float, GasMixture]:
        """Returns (q_m³/s, mixture). Positive = from→to."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}('{self.name}')"


# ---------------------------------------------------------------------------
# 5.  Concrete Branches
# ---------------------------------------------------------------------------

class ExpiratoryLimbBranch(Branch):
    """
    Expiratory limb: check valve + PEEP valve + resistance.

    The PEEP valve is referenced to atmosphere: gas leaves the y-piece only when
    P_from exceeds both the downstream pressure and P_atm + PEEP:
        Q = max(0, P_from − max(P_to, P_atm + PEEP)) / (R · obstruction)
    """

    DEFAULT_R: float = 5.0 * 98.0665 / 1.0e-3   # 5 cmH₂O·s/L in SI

    def __init__(self, name: str, node_from: GasNode, node_to: GasNode,
                 resistance: Optional[float] = None,
                 peep_cmh2o: float = 0.0) -> None:
        super().__init__(name, node_from, node_to)
        self.resistance    = resistance if resistance is not None else self.DEFAULT_R
        self.peep_cmh2o    = float(peep_cmh2o)
        self.is_open: bool = True
        self.obstruction: float = 1.0      # multiplier on R (1 = clear limb)

    def q(self, P_from: float, P_to: float) -> float:
        """Volumetric flow (m³/s) for the given absolute pressures."""
        if not self.is_open:
            return 0.0
        threshold = max(P_to, P_ATM + cc.cmh2o_to_pa(self.peep_cmh2o))
        return max(0.0, P_from - threshold) / (self.resistance * self.obstruction)

    def get_flow(self) -> Tuple[float, GasMixture]:
        return self.q(self.node_from.pressure, self.node_to.pressure), self.node_from.mixture


class ReliefValve(Branch):
    """
    Spring-loaded one-way relief valve: opens when the pressure difference
    across it exceeds the cracking pressure.
        Q = max(0, P_from − P_to − P_crack) / R
    Continuous in pressure (no on/off switching inside the ODE).
    """

    def __init__(self, name: str, node_from: GasNode, node_to: GasNode,
                 crack_cmh2o: float, resistance: float) -> None:
        super().__init__(name, node_from, node_to)
        self.crack_cmh2o = float(crack_cmh2o)
        self.resistance  = float(resistance)

    def q(self, P_from: float, P_to: float) -> float:
        return max(0.0, P_from - P_to - cc.cmh2o_to_pa(self.crack_cmh2o)) / self.resistance

    def get_flow(self) -> Tuple[float, GasMixture]:
        return self.q(self.node_from.pressure, self.node_to.pressure), self.node_from.mixture


class CO2Absorber:
    """
    Soda-lime canister on the inspiratory side of the circle.

    Removes a fraction of the CO₂ that actually flows through it:
        removed (mol/s) = η(absorbed) · ṅ_CO2,in,   η = η_fresh · (1 − absorbed/capacity)
    `absorbed` (mol) is integrated as an ODE state by the plant.
    """

    def __init__(self, capacity_mol: float = CO2_CAPACITY_MOLES, eta_fresh: float = 0.99) -> None:
        self.capacity_mol = float(capacity_mol)
        self.eta_fresh = float(eta_fresh)
        self.absorbed_moles: float = 0.0

    def removal_fraction(self, absorbed: Optional[float] = None) -> float:
        a = self.absorbed_moles if absorbed is None else absorbed
        return self.eta_fresh * max(0.0, 1.0 - a / self.capacity_mol)

    @property
    def efficiency(self) -> float:
        return self.removal_fraction()


# ---------------------------------------------------------------------------
