"""
components.py
=============
High-level clinical components of the anesthesia ventilator.
Usage: `from components import BreathingCircuit, PatientLung, Vaporizer, AnesthesiaMachinePlant`
Assembles the raw physics nodes into functional medical devices (mixers, vaporizers, patient lungs, and the complete plant).
"""
from __future__ import annotations
import math
from typing import Dict, Optional
import numpy as np
from scipy.integrate import solve_ivp

from constants import *
from utils import cc
from physics import *
from lung import LungMechanics, MuscleEffort
from anesthetic import AgentPK

# 6.  GasSupply
# ---------------------------------------------------------------------------

class GasSupply:
    """High-pressure gas supply (4 bar). Flows themselves are set by ElectronicGasMixer."""

    SUPPLY_PRESSURE: float = 4.0e5   # Pa


# ---------------------------------------------------------------------------
# 7.  ElectronicGasMixer  (flow-source model)
# ---------------------------------------------------------------------------

class ElectronicGasMixer:
    """
    Electronically controlled proportional gas mixer.

    Modelled as a *controlled molar flow source*:
        - User sets target flows (L/min) for O₂, Air, N₂O.
        - The mixer calculates the resulting molar flows and mixture.
        - These molar flows are added as a boundary condition to the circuit.

    O₂/N₂O interlock:
        FiO₂ = (Q_O2 + 0.21·Q_Air) / (Q_O2 + Q_N2O + Q_Air)
        If FiO₂ < 21%, O₂ flow is auto-increased to:
            Q_O2_min = 0.21·Q_N2O / 0.79
    """

    def __init__(self, supply: GasSupply) -> None:
        self.supply = supply
        self._q_o2_mol_s:  float = 0.0
        self._q_air_mol_s: float = 0.0
        self._q_n2o_mol_s: float = 0.0
        # Effective mixture delivered by the mixer
        self._mixture: GasMixture = GasMixture.air()
        self.set_flows(0.0, 0.0, 2.0)  # default: 2 L/min air

    def set_flows(
        self,
        target_o2_flow_lpm: float,
        target_n2o_flow_lpm: float,
        target_air_flow_lpm: float,
    ) -> None:
        """
        Set target fresh-gas flows (L/min) with O₂/N₂O interlock.
        """
        q_o2_lpm  = max(0.0, target_o2_flow_lpm)
        q_n2o_lpm = max(0.0, target_n2o_flow_lpm)
        q_air_lpm = max(0.0, target_air_flow_lpm)

        # O₂/N₂O interlock (hypoxic guard)
        q_total = q_o2_lpm + q_n2o_lpm + q_air_lpm
        self.interlock_active = False
        if q_total > 1e-12:
            fio2 = (q_o2_lpm + 0.21 * q_air_lpm) / q_total
            if fio2 < 0.21:
                q_o2_lpm = 0.21 * q_n2o_lpm / 0.79
                self.interlock_active = True

        # Convert to molar flows at standard conditions (ATPS: P_ATM, T_ROOM)
        # (using STP for the gas composition accounting, atm/room T for mol/s)
        def lpm_to_mol_s(lpm: float) -> float:
            return lpm / 60_000.0 * P_ATM / (R_GAS * T_ROOM)

        self._q_o2_mol_s  = lpm_to_mol_s(q_o2_lpm)
        self._q_n2o_mol_s = lpm_to_mol_s(q_n2o_lpm)
        self._q_air_mol_s = lpm_to_mol_s(q_air_lpm)

        # Build effective output mixture
        n_total = self._q_o2_mol_s + self._q_n2o_mol_s + self._q_air_mol_s
        if n_total > 1e-12:
            f_o2  = (self._q_o2_mol_s
                     + 0.21 * self._q_air_mol_s) / n_total
            f_n2  = 0.79 * self._q_air_mol_s / n_total
            f_n2o = self._q_n2o_mol_s / n_total
            self._mixture = GasMixture(
                {'O2': f_o2, 'N2': f_n2, 'N2O': f_n2o},
                total_moles=0.0
            )
        else:
            self._mixture = GasMixture.air()

    @property
    def fio2(self) -> float:
        """Delivered FiO₂."""
        return self._mixture.fractions.get('O2', 0.21)

    @property
    def total_fgf_mol_s(self) -> float:
        """Total fresh gas flow (mol/s)."""
        return self._q_o2_mol_s + self._q_n2o_mol_s + self._q_air_mol_s

    @property
    def flows_lpm(self) -> Dict[str, float]:
        """Actual O₂ / N₂O / Air flows after the interlock (L/min, room conditions) — rotameter readings."""
        k = R_GAS * T_ROOM / P_ATM * 60_000.0
        return {'O2': self._q_o2_mol_s * k, 'N2O': self._q_n2o_mol_s * k, 'Air': self._q_air_mol_s * k}

    @property
    def output_mixture(self) -> GasMixture:
        return self._mixture


# ---------------------------------------------------------------------------
# 8.  Vaporizer
# ---------------------------------------------------------------------------

class Vaporizer:
    """
    Sevoflurane vaporizer – modifies the mixer output mixture.

    The vaporizer takes the FGF mixture and adds agent vapour according to
    the split_ratio / P_sat equation.  The enriched mixture is what enters
    the breathing circuit.
    """

    def __init__(self, temperature: float = T_ROOM) -> None:
        self.temperature     = float(temperature)
        self._setpoint_pct   = 0.0
        self._split_ratio    = 0.0
        self.psat_ref        = SEVO_PSAT_REF
        self.psat_a          = SEVO_PSAT_A
        self.tref            = SEVO_TREF

    def p_sat(self) -> float:
        """Saturated vapour pressure of Sevoflurane (Pa)."""
        return self.psat_ref * math.exp(self.psat_a * (self.temperature - self.tref))

    def set_agent_concentration(self, vol_pct: float,
                                P_abs: float = P_ATM) -> None:
        """Set setpoint and compute split_ratio."""
        self._setpoint_pct = float(np.clip(vol_pct, 0.0, 8.0))
        psat = self.p_sat()
        if psat > 0.0:
            self._split_ratio = min(1.0, (vol_pct / 100.0) * P_abs / psat)
        else:
            self._split_ratio = 0.0

    def enrich(self, base_mixture: GasMixture, P_abs: float = P_ATM) -> GasMixture:
        """
        Return a new GasMixture with agent vapour added.

        Agent mole fraction:
            f_agent = (P_sat/P_abs) · split_ratio
        """
        psat    = self.p_sat()
        f_agent = float(np.clip((psat / P_abs) * self._split_ratio, 0.0, psat / P_abs))
        out = base_mixture.clone()
        dil = 1.0 - f_agent
        for c in COMPONENTS:
            out.fractions[c] = out.fractions.get(c, 0.0) * dil
        out.fractions['agent'] = out.fractions.get('agent', 0.0) * dil + f_agent
        out.normalise()
        return out

    @property
    def setpoint(self) -> float:
        return self._setpoint_pct

    @property
    def split_ratio(self) -> float:
        return self._split_ratio

    @property
    def current_concentration_pct(self) -> float:
        psat = self.p_sat()
        return (psat / P_ATM) * self._split_ratio * 100.0


# ---------------------------------------------------------------------------
# 9.  BreathingCircuit
# ---------------------------------------------------------------------------

class BreathingCircuit:
    """
    Semi-closed circle breathing circuit (mechanical-ventilation configuration).

        FGF (mixer + vaporizer) ─────────────────────┐
                                                     ▼
        bellows ─► CO₂ absorber ─► [insp driver/valve] ─► y_piece ◄─► patient lung
           ▲                                             │    └─[leak]─► atmosphere
           └──────────── [exp limb: check + PEEP + R] ◄──┘
        bellows ─[spill valve]─► scavenger      atmosphere ─[neg.-pressure relief]─► bellows

    The ventilator driver pushes gas FROM the bellows through the absorber to the
    patient, and exhaled gas returns to the bellows: the circle is closed, so
    rebreathing, FGF composition and CO₂ absorption all act on what the patient breathes.
    """

    def __init__(self, scavenger_node: GasNode) -> None:
        self.scavenger_node = scavenger_node

        # Y-piece + inspiratory/expiratory tubing: 50 mL gas, 2 mL/cmH₂O tubing compliance
        yp_C = cc.ml_to_m3(2.0) / cc.cmh2o_to_pa(1.0)
        self.y_piece = GasNode(
            'y_piece', volume=cc.ml_to_m3(50.0),
            mixture=GasMixture.air(), p_ref=P_ATM,
            compliance=yp_C, volume_rest=cc.ml_to_m3(50.0)
        )

        # Bellows / reservoir: 1000 mL at rest, 500 mL/cmH₂O (very compliant)
        bel_C = cc.ml_to_m3(500.0) / cc.cmh2o_to_pa(1.0)
        self.bellows = GasNode(
            'bellows', volume=cc.ml_to_m3(1000.0),
            mixture=GasMixture.air(),
            compliance=bel_C, p_ref=P_ATM,
            volume_rest=cc.ml_to_m3(1000.0),
        )

        self.atmosphere = GasNode('atmosphere', volume=1.0, mixture=GasMixture.air(),
                                  is_source=True, source_pressure=P_ATM)

        # Inspiratory valve + limb resistance seen by the pressure-regulated driver
        self.R_insp: float = cc.cmh2o_to_pa(2.0) / cc.lps_to_m3s(1.0)

        self.exp_limb = ExpiratoryLimbBranch(
            'exp_limb', self.y_piece, self.bellows,
            resistance=cc.cmh2o_to_pa(5.0) / cc.lps_to_m3s(1.0),
        )
        valve_R = cc.cmh2o_to_pa(2.0) / cc.lps_to_m3s(10.0)
        # Ventilator spill valve: vents excess gas once the bellows is full
        self.spill_valve = ReliefValve('spill_valve', self.bellows, scavenger_node,
                                       crack_cmh2o=2.0, resistance=valve_R)
        # Negative-pressure relief valve: admits room air if the driver empties the bellows
        self.nprv = ReliefValve('neg_pressure_relief', self.atmosphere, self.bellows,
                                crack_cmh2o=1.0, resistance=valve_R)
        self.absorber = CO2Absorber()
        self.leak_R: Optional[float] = None     # None = sealed

    def set_peep(self, cmh2o: float) -> None:
        self.exp_limb.peep_cmh2o = float(cmh2o)

    def set_spill(self, cmh2o: float) -> None:
        self.spill_valve.crack_cmh2o = float(cmh2o)

    def set_leak(self, lpm_at_20cmh2o: float) -> None:
        """Linear leak y-piece ↔ atmosphere, sized by its flow at 20 cmH₂O (0 = sealed)."""
        if lpm_at_20cmh2o < 0:
            raise ValueError("leak flow must be >= 0")
        self.leak_R = (cc.cmh2o_to_pa(20.0) / cc.lpm_to_m3s(lpm_at_20cmh2o)
                       if lpm_at_20cmh2o > 0 else None)

    def set_expiratory_obstruction(self, factor: float) -> None:
        """Multiply expiratory-limb resistance (1 = clear, e.g. 5 = kinked/wet filter)."""
        if factor < 1.0:
            raise ValueError("obstruction factor must be >= 1")
        self.exp_limb.obstruction = float(factor)


# ---------------------------------------------------------------------------
# 10.  PatientLung
# ---------------------------------------------------------------------------

class PatientLung:
    """
    Patient = respiratory mechanics (lung.LungMechanics) + optional prescribed
    muscle effort (lung.MuscleEffort) + alveolar gas composition.

    Mechanics (gauge pressures, V above relaxation volume, Pmus >= 0 inspiratory):
        dV/dt  = (Paw + Pmus − Pel(V)) / R
        P_alv  = Pel(V) − Pmus
    Clinical defaults (adult): C = 50 mL/cmH₂O, R = 5 cmH₂O·s/L, FRC = 2500 mL.
    """

    def __init__(
        self,
        name: str = 'patient_lung',
        compliance_ml_cmh2o: float = 50.0,
        resistance_cmh2o_s_l: float = 5.0,
        frc_ml: float = 2500.0,
        E2_cmh2o_l2: float = 0.0,
    ) -> None:
        self.name = name
        self.mechanics = LungMechanics(resistance_cmh2o_s_l, compliance_ml_cmh2o, E2_cmh2o_l2)
        self.effort: Optional[MuscleEffort] = None
        self.pk: Optional[AgentPK] = None   # agent uptake into blood/tissues (off by default)
        self.tone0: float = 0.0             # baseline airway smooth-muscle tone (TreeMechanics only)
        self.frc: float = cc.ml_to_m3(frc_ml)
        self.lung_volume: float = 0.0   # m³ above relaxation volume

        # Alveolar gas node (composition tracking)
        self.alveoli = GasNode(
            name + '_alveoli', volume=self.frc,
            mixture=GasMixture({'O2': 0.14, 'CO2': 0.056, 'N2': 0.804}),
            p_ref=P_ATM, temperature=T_BODY,
        )

    def set_mechanics(self, resistance_cmh2o_s_l: float, compliance_ml_cmh2o: float,
                      E2_cmh2o_l2: float = 0.0) -> None:
        self.mechanics = LungMechanics(resistance_cmh2o_s_l, compliance_ml_cmh2o, E2_cmh2o_l2)

    def set_tree_mechanics(self, mechanics, tone0: float, pk: Optional[AgentPK] = None) -> None:
        """Digital-twin patient: TreeMechanics or RegionalMechanics, baseline tone, optional agent PK/PD."""
        self.mechanics, self.tone0, self.pk = mechanics, float(tone0), pk
        mechanics.set_tone(tone0)

    def apply_agent_tone(self, F_agent: float) -> None:
        """Bronchodilation: set the tree's tone from the arterial (= alveolar) agent fraction."""
        if self.pk is not None and hasattr(self.mechanics, 'set_tone'):
            self.mechanics.set_tone(self.pk.tone(self.tone0, F_agent))

    @property
    def C_lung(self) -> float:
        return self.mechanics.C

    def enable_spontaneous_breathing(
        self, enabled: bool, resp_rate_bpm: float = 12.0,
        effort_cmh2o: float = 5.0, start_time: float = 0.0,
        ti_s: Optional[float] = None,
    ) -> None:
        self.effort = (MuscleEffort(resp_rate_bpm, effort_cmh2o, ti_s, start_time)
                       if enabled else None)

    def p_muscle(self, t: float) -> float:
        """Inspiratory muscle pressure (Pa, >= 0)."""
        return self.effort.pressure(t) if self.effort else 0.0

    def phase(self, t: float) -> str:
        return self.effort.phase(t) if self.effort else 'passive'

    def alveolar_pressure_gauge(self, t: float, V: Optional[float] = None) -> float:
        V = self.lung_volume if V is None else V
        return self.mechanics.elastic_pressure(V) - self.p_muscle(t)

    def dVdt(self, p_aw_gauge: float, t: float, V: Optional[float] = None) -> float:
        V = self.lung_volume if V is None else V
        return self.mechanics.flow(p_aw_gauge, self.p_muscle(t), V)

    @property
    def et_co2_mmhg(self) -> float:
        P_abs = P_ATM + self.mechanics.elastic_pressure(self.lung_volume)
        return self.alveoli.mixture.get_partial_pressure('CO2', P_abs) * 7.50062e-3

    @property
    def et_co2_percent(self) -> float:
        return self.alveoli.mixture.fractions.get('CO2', 0.0) * 100.0


# ---------------------------------------------------------------------------
# 11.  ScavengingSystem
# ---------------------------------------------------------------------------

class ScavengingSystem:
    """Active waste-gas scavenging: slightly sub-atmospheric fixed-pressure sink."""

    SCAVENGER_PRESSURE: float = P_ATM - 50.0   # 50 Pa below atm

    def __init__(self) -> None:
        self.exhaust_node = GasNode(
            'scavenger', volume=100.0, mixture=GasMixture.air(),
            is_source=True, source_pressure=self.SCAVENGER_PRESSURE,
        )


# ---------------------------------------------------------------------------
# 12.  ODE state vector
# ---------------------------------------------------------------------------
#
#   [I_YP]   moles of each species in the y-piece             mol   (NS values)
#   [I_BEL]  moles of each species in the bellows             mol   (NS values)
#   [I_V]    lung volume above relaxation volume              m³
#   [I_ALV]  alveolar mole fractions                          –     (NS values)
#   [I_U]    inspiratory valve opening (first-order lag)      0..1
#   [I_ABS]  CO₂ absorbed by the soda lime                    mol
#   [I_IN]   cumulative moles entering (FGF, flush, relief, leak-in)   mol  (diagnostic)
#   [I_OUT]  cumulative moles leaving (spill, leak-out)                mol  (diagnostic)
#   [I_LUNG] cumulative net moles from y-piece into the lung           mol  (diagnostic)
#   [I_PK]   agent in VRG / muscle / fat, as equivalent alveolar fraction  –  (frozen unless patient.pk)
#   [I_VR]   regional lung volumes above relaxation, Σ = [I_V]        m³    (frozen unless RegionalMechanics)
#
# Species order = physics.COMPONENTS.

SPECIES = COMPONENTS
NS = len(SPECIES)
I_YP   = slice(0, NS)
I_BEL  = slice(NS, 2 * NS)
I_V    = 2 * NS
I_ALV  = slice(2 * NS + 1, 3 * NS + 1)
I_U    = 3 * NS + 1
I_ABS  = I_U + 1
I_IN   = I_U + 2
I_OUT  = I_U + 3
I_LUNG = I_U + 4
I_PK   = slice(I_U + 5, I_U + 8)
K_REG  = 8                              # max regional compartments (patient_lung.K_MAX)
I_VR   = slice(I_U + 8, I_U + 8 + K_REG)
STATE_SIZE = I_U + 8 + K_REG

_IDX = {c: i for i, c in enumerate(SPECIES)}
_E_O2 = np.eye(NS)[_IDX['O2']]
_E_CO2 = np.eye(NS)[_IDX['CO2']]
_E_AGENT = np.eye(NS)[_IDX['agent']]


def fraction_vector(mix: GasMixture) -> np.ndarray:
    return np.array([mix.fractions.get(c, 0.0) for c in SPECIES])


_AIR_F = fraction_vector(GasMixture.air())


class SimulationError(RuntimeError):
    """Raised when the integrated state leaves the physical domain (e.g. dt too large)."""


# ---------------------------------------------------------------------------
# 13.  AnesthesiaMachinePlant
# ---------------------------------------------------------------------------

class AnesthesiaMachinePlant:
    """
    Top-level LEON PLUS plant: circle circuit + ventilator driver + patient,
    integrated as ONE coupled ODE system.

    Coupling: the airway flow Q = (Paw + Pmus − Pel(V))/R is evaluated once per
    RHS call and used both as dV/dt and as the y-piece outflow
    ṅ = Paw_abs·Q/(R_gas·T): what leaves the circuit is exactly what enters the lung.

    Ventilator driver (commanded through `set_valve`, opening u lags its command
    with time constant `valve_tau_s`):
      * flow mode (VCV):      Q_drv = u · Q_cmd                       (ideal flow source)
      * pressure mode (PCV/PSV): Q_drv = u · max(0, P_cmd − P_yp)/R_insp
      * passive (MAN/SPONT, MON): Q_drv = u · max(0, P_bellows − P_yp)/R_insp  (check valve only)
    The driver draws gas from the bellows through the CO₂ absorber.
    """

    def __init__(self, valve_tau_s: float = 0.02) -> None:
        self.scavenger = ScavengingSystem()
        self.supply = GasSupply()
        self.mixer = ElectronicGasMixer(self.supply)
        self.vaporizer = Vaporizer(temperature=T_ROOM)
        self.circuit = BreathingCircuit(self.scavenger.exhaust_node)
        self.patient = PatientLung()

        # O₂ flush: 100% O₂ at 50 L/min, added to the fresh gas
        self._o2_flush_active: bool = False
        self._o2_flush_mol_s: float = 0.0

        self.t: float = 0.0
        self.valve_tau_s: float = float(valve_tau_s)
        self._u_cmd: float = 0.0
        self._drive_mode: str = 'pressure'
        self._p_cmd: float = P_ATM
        self._q_cmd: float = 0.0
        self._insp_active: bool = False

        self._fgf_mixture: GasMixture = GasMixture.air()
        self.set_fgf_settings(fgf_lpm=2.0, fio2_target=0.40)
        self.vaporizer.set_agent_concentration(0.0)
        self._update_fgf_mixture()

        self._state = self._initial_state()
        self._inv0 = self._invariant(self._state)
        self._sync_objects()

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _initial_state(self) -> np.ndarray:
        s = np.zeros(STATE_SIZE)
        for sl, node in ((I_YP, self.circuit.y_piece), (I_BEL, self.circuit.bellows)):
            s[sl] = node.mixture.total_moles * fraction_vector(node.mixture)
        s[I_V] = self.patient.lung_volume
        s[I_ALV] = fraction_vector(self.patient.alveoli.mixture)
        s[I_ABS] = self.circuit.absorber.absorbed_moles
        self._fill_regions(s)
        return s

    def _fill_regions(self, s: np.ndarray) -> None:
        """Distribute the total lung volume over the regions ∝ C_k (quasi-static), zero otherwise."""
        mech = self.patient.mechanics
        s[I_VR] = 0.0
        if getattr(mech, 'regional', False):
            s[I_VR.start:I_VR.start + mech.K] = s[I_V] * mech.w

    def resync_regions(self) -> None:
        """Call after swapping the patient's mechanics mid-run."""
        self._fill_regions(self._state)

    def _lung_flow(self, s: np.ndarray, paw_gauge: float, Pmus: float):
        """(total lung flow m³/s, regional flows or None)."""
        mech = self.patient.mechanics
        if getattr(mech, 'regional', False):
            return mech.regional_flows(paw_gauge, Pmus, s[I_VR.start:I_VR.start + mech.K])
        return mech.flow(paw_gauge, Pmus, s[I_V]), None

    @property
    def state(self) -> np.ndarray:
        return self._state.copy()

    def _sync_objects(self) -> None:
        """Mirror the state vector into the component objects (read-only views for UI/tests)."""
        s = self._state
        for sl, node in ((I_YP, self.circuit.y_piece), (I_BEL, self.circuit.bellows)):
            n = s[sl]
            N = n.sum()
            node.mixture.total_moles = N
            node.mixture.fractions = {c: float(n[i] / N) for i, c in enumerate(SPECIES)}
            node.set_volume_from_pressure(node.pressure)
        lung = self.patient
        lung.lung_volume = float(s[I_V])
        lung.alveoli.mixture.fractions = {c: float(s[I_ALV][i]) for i, c in enumerate(SPECIES)}
        lung.alveoli.volume = lung.frc + lung.lung_volume
        P_alv = P_ATM + lung.alveolar_pressure_gauge(self.t)
        lung.alveoli.mixture.total_moles = P_alv * lung.alveoli.volume / (R_GAS * T_BODY)
        self.circuit.absorber.absorbed_moles = float(s[I_ABS])

    def _check_physical(self, s: np.ndarray, dt: float) -> None:
        hint = f" at t={self.t:.4f}s (dt={dt}); reduce the time step or check parameters."
        if not np.all(np.isfinite(s)):
            raise SimulationError("non-finite state" + hint)
        for name, sl in (('y_piece', I_YP), ('bellows', I_BEL)):
            n = s[sl]
            N = n.sum()
            if N <= 0.0 or n.min() < -1e-9 * N:
                raise SimulationError(f"negative gas content in {name}" + hint)
        F = s[I_ALV]
        if F.min() < -1e-9 or F.max() > 1.0 + 1e-9:
            raise SimulationError("alveolar fraction outside [0, 1]" + hint)
        if self.patient.frc + s[I_V] <= 0.0:
            raise SimulationError("lung volume below zero absolute volume" + hint)
        if not (-1e-9 <= s[I_U] <= 1.0 + 1e-9):
            raise SimulationError("valve opening outside [0, 1]" + hint)

    def _update_fgf_mixture(self) -> None:
        """Compute enriched FGF mixture from mixer + vaporizer."""
        base    = self.mixer.output_mixture
        P_circuit = P_ATM + cc.cmh2o_to_pa(5.0)   # approximate circuit pressure
        self._fgf_mixture = self.vaporizer.enrich(base, P_abs=P_circuit)

    # ------------------------------------------------------------------
    # Firmware Hardware Interface
    # ------------------------------------------------------------------

    def set_fgf_settings(self, fgf_lpm: float = 2.0, fio2_target: float = 0.40) -> None:
        """Sets the physical gas mixer."""
        fio2_target = float(np.clip(fio2_target, 0.21, 1.0))
        q_o2_lpm  = max(0.0, (fio2_target - 0.21) / 0.79 * fgf_lpm)
        q_air_lpm = max(0.0, fgf_lpm - q_o2_lpm)
        self.mixer.set_flows(q_o2_lpm, 0.0, q_air_lpm)
        self._update_fgf_mixture()

    def _command_valve(self, u: float) -> None:
        self._u_cmd = u
        self._insp_active = u > 0.5
        if self.valve_tau_s <= 0.0:
            self._state[I_U] = u

    def set_valve(self, name: str, value: float) -> None:
        """Raw hardware actuator interface called by the firmware."""
        if name == 'insp_valve_open':
            self._command_valve(1.0 if value > 0.5 else 0.0)
        elif name == 'exp_valve_open':
            self.circuit.exp_limb.is_open = (value > 0.5)
        elif name == 'insp_pressure_target_cmh2o':
            self._drive_mode = 'pressure'
            self._p_cmd = P_ATM + cc.cmh2o_to_pa(value)
        elif name == 'insp_flow_target_lpm':
            self._drive_mode = 'flow'
            self._q_cmd = cc.lpm_to_m3s(max(0.0, value))
        elif name == 'insp_passive':
            if value > 0.5:
                self._drive_mode = 'passive'
        elif name == 'peep_target_cmh2o':
            self.circuit.set_peep(value)
        elif name == 'apl_cmh2o':
            self.circuit.set_spill(value)
        else:
            raise ValueError(f"unknown actuator '{name}'")

    def activate_o2_flush(self, active: bool) -> None:
        """Enable/disable O₂ flush (100% O₂, 50 L/min, added to the fresh gas)."""
        self._o2_flush_active = active
        self._o2_flush_mol_s = cc.lpm_to_m3s(50.0) * P_ATM / (R_GAS * T_ROOM) if active else 0.0

    # ------------------------------------------------------------------
    # ODE right-hand side (pure function of t and the state vector)
    # ------------------------------------------------------------------

    def _branch_flows(self, t: float, s: np.ndarray) -> Dict[str, object]:
        """
        Every flow in the circuit for state s at time t (single source of truth for
        the ODE right-hand side and for the live schematic).  Molar flows in mol/s.
        """
        c, lung = self.circuit, self.patient

        n_yp, n_bel = s[I_YP], s[I_BEL]
        N_yp, N_bel = n_yp.sum(), n_bel.sum()
        F_yp, F_bel = n_yp / N_yp, n_bel / N_bel
        P_yp = c.y_piece.pressure_at(N_yp)
        P_bel = c.bellows.pressure_at(N_bel)
        k_yp = P_yp / (R_GAS * c.y_piece.temperature)      # mol per m³ at y-piece conditions
        V, F_alv = s[I_V], s[I_ALV]
        u = s[I_U] if self.valve_tau_s > 0.0 else self._u_cmd

        # Patient: ONE airway-flow evaluation feeds both dV/dt and the y-piece balance
        Pmus = lung.p_muscle(t)
        lung.apply_agent_tone(F_alv[_IDX['agent']])
        Q_lung, Q_k = self._lung_flow(s, P_yp - P_ATM, Pmus)
        n_lung = k_yp * Q_lung                              # + into lung, − out of lung

        # Ventilator driver: bellows → absorber → inspiratory valve → y-piece
        if self._drive_mode == 'flow':
            Q_drv = u * self._q_cmd
        elif self._drive_mode == 'passive':        # driver off: unpowered check valve, bag → patient
            Q_drv = u * max(0.0, P_bel - P_yp) / c.R_insp
        else:
            Q_drv = u * max(0.0, self._p_cmd - P_yp) / c.R_insp
        removal = c.absorber.removal_fraction(s[I_ABS])
        drv_out = k_yp * Q_drv * F_bel                      # species leaving the bellows
        co2_removed = drv_out[_IDX['CO2']] * removal
        drv_in = drv_out - co2_removed * _E_CO2             # species reaching the y-piece

        return dict(
            F_yp=F_yp, F_bel=F_bel, F_alv=F_alv, P_yp=P_yp, P_bel=P_bel, V=V, u=u, Pmus=Pmus,
            Q_lung=Q_lung, Q_k=Q_k, n_lung=n_lung, drv_out=drv_out, drv_in=drv_in,
            co2_removed=co2_removed, removal=removal,
            n_exp=k_yp * c.exp_limb.q(P_yp, P_bel),
            n_sp=c.spill_valve.q(P_bel, c.scavenger_node.pressure) * P_bel / (R_GAS * c.bellows.temperature),
            n_np=c.nprv.q(P_ATM, P_bel) * P_ATM / (R_GAS * T_ROOM),
            n_lk=k_yp * (P_yp - P_ATM) / c.leak_R if c.leak_R else 0.0,   # + out, − in
            n_fgf=self.mixer.total_fgf_mol_s,
            F_fgf=fraction_vector(self._fgf_mixture),
            n_fl=self._o2_flush_mol_s if self._o2_flush_active else 0.0,
        )

    def ode_rhs(self, t: float, s: np.ndarray) -> np.ndarray:
        f = self._branch_flows(t, s)
        lung, mech = self.patient, self.patient.mechanics
        F_yp, F_bel, F_alv, V = f['F_yp'], f['F_bel'], f['F_alv'], f['V']
        n_lung, n_lk = f['n_lung'], f['n_lk']

        ds = np.empty(STATE_SIZE)
        ds[I_YP] = (f['n_fgf'] * f['F_fgf'] + f['n_fl'] * _E_O2 + f['drv_in'] - f['n_exp'] * F_yp
                    - n_lung * (F_yp if n_lung > 0.0 else F_alv)
                    - n_lk * (F_yp if n_lk > 0.0 else _AIR_F))
        ds[I_BEL] = f['n_exp'] * F_yp - f['drv_out'] - f['n_sp'] * F_bel + f['n_np'] * _AIR_F
        ds[I_V] = f['Q_lung']
        ds[I_VR] = 0.0
        if f['Q_k'] is not None:
            ds[I_VR.start:I_VR.start + len(f['Q_k'])] = f['Q_k']

        # Alveolar composition: inspired gas mixes in; expiration leaves fractions unchanged
        N_alv = (P_ATM + mech.elastic_pressure(V) - f['Pmus']) * (lung.frc + V) / (R_GAS * T_BODY)
        # ponytail: O₂ uptake is availability-limited (→0 as alveolar O₂ → 0) instead of
        # modelling blood O₂ stores; add a blood/tissue compartment if apnoea desaturation matters.
        vo2 = VO2_CONS_MOL_S * (1.0 - math.exp(-F_alv[_IDX['O2']] / 0.01))
        ds[I_ALV] = (max(n_lung, 0.0) * (F_yp - F_alv)
                     + VCO2_PROD_MOL_S * (_E_CO2 - F_alv)
                     - vo2 * (_E_O2 - F_alv)) / N_alv
        if lung.pk is not None:
            dF_t, uptake = lung.pk.derivatives(F_alv[_IDX['agent']], s[I_PK], N_alv * R_GAS * T_BODY / (lung.frc + V))
            ds[I_PK] = dF_t
            ds[I_ALV] -= uptake * (_E_AGENT - F_alv) / N_alv
        else:
            ds[I_PK] = 0.0

        ds[I_U] = (self._u_cmd - f['u']) / self.valve_tau_s if self.valve_tau_s > 0.0 else 0.0
        ds[I_ABS] = f['co2_removed']
        ds[I_IN] = f['n_fgf'] + f['n_fl'] + f['n_np'] + max(-n_lk, 0.0)
        ds[I_OUT] = f['n_sp'] + max(n_lk, 0.0)
        ds[I_LUNG] = n_lung
        return ds

    def circuit_snapshot(self) -> Dict[str, object]:
        """
        Pressures, volumes, compositions and every branch flow at the current state —
        exactly the quantities the solver uses (for visualisation / inspection).
        Volumetric flows are reported in L/min at ambient conditions (P_atm, T_room).
        """
        f = self._branch_flows(self.t, self._state)
        lpm = cc.m3s_to_lpm(R_GAS * T_ROOM / P_ATM)          # mol/s → L/min (ambient)
        comp = lambda F: {c: float(F[i]) for i, c in enumerate(SPECIES)}
        n_lung, n_lk = f['n_lung'], f['n_lk']
        n_drv = float(f['drv_out'].sum())

        def branch(n, F, eq):
            return {'n_mol_s': float(n), 'lpm': float(n) * lpm, 'composition': comp(F), 'equation': eq}

        circ, lung = self.circuit, self.patient
        return {
            'time_s': self.t,
            'nodes': {
                'y_piece': {'P_cmh2o': cc.pa_to_cmh2o(f['P_yp'] - P_ATM),
                            'V_ml': cc.m3_to_ml(circ.y_piece.volume), 'composition': comp(f['F_yp'])},
                'bellows': {'P_cmh2o': cc.pa_to_cmh2o(f['P_bel'] - P_ATM),
                            'V_ml': cc.m3_to_ml(circ.bellows.volume), 'composition': comp(f['F_bel'])},
                'alveoli': {'P_cmh2o': cc.pa_to_cmh2o(lung.alveolar_pressure_gauge(self.t, f['V'])),
                            'V_ml': cc.m3_to_ml(f['V']), 'composition': comp(f['F_alv'])},
            },
            'branches': {
                'fgf': branch(f['n_fgf'], f['F_fgf'], 'mixer + vaporizer (molar source)'),
                'flush': branch(f['n_fl'], _E_O2, '50 L/min O₂ bypass'),
                'driver': branch(n_drv, f['F_bel'],
                                 {'flow': 'Q = u·Q_set', 'passive': 'Q = u·max(0, P_bel − P_yp)/R_insp',
                                  'pressure': 'Q = u·max(0, P_set − P_yp)/R_insp'}[self._drive_mode]),
                'airway': branch(n_lung, f['F_yp'] if n_lung > 0 else f['F_alv'],
                                 'Q = (Paw + Pmus − Pel(V))/R_rs'),
                'exp_limb': branch(f['n_exp'], f['F_yp'], 'Q = max(0, P_yp − max(P_bel, PEEP))/R_exp'),
                'spill': branch(f['n_sp'], f['F_bel'], 'Q = max(0, P_bel − P_scav − P_crack)/R'),
                'nprv': branch(f['n_np'], _AIR_F, 'Q = max(0, P_atm − P_bel − P_crack)/R'),
                'leak': branch(n_lk, f['F_yp'] if n_lk > 0 else _AIR_F, 'Q = (P_yp − P_atm)/R_leak'),
            },
            'devices': {
                'absorber_removal': float(f['removal']),
                'co2_removed_mol_s': float(f['co2_removed']),
                'drive_mode': self._drive_mode, 'drive_opening': float(f['u']),
                'insp_active': self._insp_active,
                'mixer_flows_lpm': self.mixer.flows_lpm,
                'hypoxic_guard': self.mixer.interlock_active,
                'vaporizer_pct': self.vaporizer.setpoint,
                'flush': self._o2_flush_active,
                'peep_cmh2o': circ.exp_limb.peep_cmh2o, 'exp_valve_open': circ.exp_limb.is_open,
                'spill_crack_cmh2o': circ.spill_valve.crack_cmh2o,
                'leak': circ.leak_R is not None,
                'Pmus_cmh2o': cc.pa_to_cmh2o(f['Pmus']), 'patient_phase': lung.phase(self.t),
                'supply_bar': self.supply.SUPPLY_PRESSURE / 1e5,
            },
        }

    # ------------------------------------------------------------------
    # Simulation step
    # ------------------------------------------------------------------

    def step(self, dt: float, method: str = 'rk4') -> None:
        """
        Advance the coupled system by dt seconds.

        method: 'rk4' (default, fixed step), 'euler', or any scipy solve_ivp
        method name ('RK45', 'Radau', 'LSODA', ...) for adaptive integration.
        Controller commands are held constant over the step (zero-order hold).
        Raises SimulationError instead of clipping if the result is unphysical.
        """
        self._update_fgf_mixture()
        s0 = self._state
        if method == 'rk4':
            s1 = rk4_step(self.ode_rhs, self.t, s0, dt)
        elif method == 'euler':
            s1 = s0 + dt * self.ode_rhs(self.t, s0)
        else:
            sol = solve_ivp(self.ode_rhs, (self.t, self.t + dt), s0, method=method,
                            rtol=1e-8, atol=1e-12)
            if not sol.success:
                raise SimulationError(f"solve_ivp({method}) failed: {sol.message}")
            s1 = sol.y[:, -1]
        self._check_physical(s1, dt)
        self._state = s1
        self.t += dt
        self._sync_objects()

    def mass_balance_residual(self) -> float:
        """
        Total-gas conservation residual (mol), ~0 up to round-off:
        Σ circuit moles + absorbed + net moles into lung − cumulative in + cumulative out
        compared with its initial value.
        """
        return self._invariant(self._state) - self._inv0

    @staticmethod
    def _invariant(s: np.ndarray) -> float:
        return s[I_YP].sum() + s[I_BEL].sum() + s[I_ABS] + s[I_LUNG] - s[I_IN] + s[I_OUT]

    # ------------------------------------------------------------------
    # Sensor / actuator interface
    # ------------------------------------------------------------------

    def get_states(self) -> Dict[str, float]:
        """Clinically relevant measurements, all derived from the current state vector."""
        s = self._state
        lung, mech = self.patient, self.patient.mechanics
        P_yp = self.circuit.y_piece.pressure_at(s[I_YP].sum())
        P_bel = self.circuit.bellows.pressure_at(s[I_BEL].sum())
        Pmus = lung.p_muscle(self.t)
        V = float(s[I_V])
        F_yp = s[I_YP] / s[I_YP].sum()
        F_alv = s[I_ALV]
        P_alv = mech.elastic_pressure(V) - Pmus
        lung.apply_agent_tone(F_alv[_IDX['agent']])
        return {k: float(v) for k, v in {
            'time_s':                  self.t,
            'Paw_cmh2o':               cc.pa_to_cmh2o(P_yp - P_ATM),
            'Paw_pa':                  P_yp - P_ATM,
            'flow_lpm':                cc.m3s_to_lpm(self._lung_flow(s, P_yp - P_ATM, Pmus)[0]),
            'lung_vol_ml':             cc.m3_to_ml(V),
            'Palv_cmh2o':              cc.pa_to_cmh2o(P_alv),
            'Pmus_cmh2o':              cc.pa_to_cmh2o(Pmus),
            'effort_active':           float(lung.phase(self.t) == 'active'),
            'co2_pct':                 F_alv[_IDX['CO2']] * 100.0,
            'etco2_mmhg':              F_alv[_IDX['CO2']] * (P_ATM + P_alv) * 7.50062e-3,
            'agent_pct':               F_alv[_IDX['agent']] * 100.0,
            'agent_yp_pct':            F_yp[_IDX['agent']] * 100.0,      # gas-analyzer sample point
            'n2o_pct':                 F_alv[_IDX['N2O']] * 100.0,
            'fao2':                    F_alv[_IDX['O2']],
            'fio2_inspired':           F_yp[_IDX['O2']],
            'fio2':                    self.mixer.fio2,
            'mixer_fio2':              self.mixer.fio2,
            'bellows_vol_ml':          cc.m3_to_ml(self.circuit.bellows.volume),
            'Pbellows_cmh2o':          cc.pa_to_cmh2o(P_bel - P_ATM),
            'co2_absorber_efficiency': self.circuit.absorber.removal_fraction(s[I_ABS]),
            'vaporizer_setpoint_pct':  self.vaporizer.setpoint,
            'insp_active':             float(self._insp_active),
            'drive_opening':           s[I_U],
        }.items()}

    @property
    def actuators(self) -> Dict[str, object]:
        """All controllable actuators."""
        return {
            'set_valve':         self.set_valve,
            'exp_limb':          self.circuit.exp_limb,
            'spill_valve':       self.circuit.spill_valve,
            'vaporizer':         self.vaporizer,
            'set_mixer_flows':   self.mixer.set_flows,
            'set_fgf_settings':  self.set_fgf_settings,
            'activate_o2_flush': self.activate_o2_flush,
        }

    @property
    def sensors(self) -> Dict[str, object]:
        """All sensor readouts."""
        return {
            'get_states':          self.get_states,
            'Paw':                 lambda: self.get_states()['Paw_pa'],
            'flow':                lambda: cc.lpm_to_m3s(self.get_states()['flow_lpm']),
            'lung_volume':         lambda: self.patient.lung_volume,
            'etCO2':               lambda: self.get_states()['etco2_mmhg'],
            'FiO2':                lambda: self.mixer.fio2,
            'agent_concentration': lambda: self.vaporizer.current_concentration_pct,
            'co2_absorber_life':   lambda: self.circuit.absorber.efficiency,
        }


# ---------------------------------------------------------------------------
