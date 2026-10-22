"""
test_components.py
==================
Unit test suite for the LEON PLUS Phase 1 model.
Usage: `python3 -m unittest test_components`
Contains tests to ensure gas mixing, interlocks, CO2 absorption, and lung compliances function correctly.
"""
from __future__ import annotations
import copy
from typing import Dict, List, Optional, Tuple

import unittest
from constants import *
from utils import cc, ClinicalConverter
from physics import *
from components import *

# 15.  Unit tests
# ---------------------------------------------------------------------------

class TestGasMixture(unittest.TestCase):
    """GasMixture class correctness."""

    def test_pure_o2(self) -> None:
        m = GasMixture.pure('O2')
        self.assertAlmostEqual(m.fractions['O2'], 1.0, places=9)

    def test_air_composition(self) -> None:
        m = GasMixture.air()
        self.assertAlmostEqual(m.fractions['O2'], 0.21, places=5)
        self.assertAlmostEqual(m.fractions['N2'], 0.79, places=5)

    def test_fractions_sum_to_one(self) -> None:
        m = GasMixture({'O2': 0.3, 'N2': 0.5, 'N2O': 0.2})
        self.assertAlmostEqual(sum(m.fractions.values()), 1.0, places=9)

    def test_add_flow_mass_conservation(self) -> None:
        m1 = GasMixture.pure('O2', 1.0)
        m2 = GasMixture.pure('N2', 1.0)
        m1.add_flow(m2, 1.0)
        self.assertAlmostEqual(m1.total_moles, 2.0, places=9)
        self.assertAlmostEqual(sum(m1.fractions.values()), 1.0, places=9)

    def test_partial_pressure_dalton(self) -> None:
        m = GasMixture({'O2': 0.21, 'N2': 0.79})
        self.assertAlmostEqual(m.get_partial_pressure('O2', P_ATM), 0.21 * P_ATM, places=3)

    def test_clone_independence(self) -> None:
        m1 = GasMixture.air()
        m2 = m1.clone()
        m2.fractions['O2'] = 0.99
        self.assertAlmostEqual(m1.fractions['O2'], 0.21, places=5)


class TestO2Interlock(unittest.TestCase):
    """O₂/N₂O interlock never allows FiO₂ < 21%."""

    def setUp(self) -> None:
        self.mixer = ElectronicGasMixer(GasSupply())

    def test_normal_o2_air(self) -> None:
        self.mixer.set_flows(1.0, 0.0, 1.0)
        self.assertGreaterEqual(self.mixer.fio2, 0.21)

    def test_interlock_n2o_high(self) -> None:
        """Requesting 0 O₂ + 4 L N₂O should trigger interlock → FiO₂ ≥ 21%."""
        self.mixer.set_flows(0.0, 4.0, 0.0)
        self.assertGreaterEqual(self.mixer.fio2, 0.209)

    def test_interlock_all_levels(self) -> None:
        for n2o in [0.5, 1.0, 2.0, 5.0, 10.0]:
            self.mixer.set_flows(0.0, n2o, 0.0)
            self.assertGreaterEqual(self.mixer.fio2, 0.209,
                                    msg=f"FiO₂ < 21% at N₂O={n2o} L/min")

    def test_pure_air(self) -> None:
        self.mixer.set_flows(0.0, 0.0, 2.0)
        self.assertAlmostEqual(self.mixer.fio2, 0.21, places=3)

    def test_pure_o2(self) -> None:
        self.mixer.set_flows(2.0, 0.0, 0.0)
        self.assertAlmostEqual(self.mixer.fio2, 1.0, places=5)


class TestCO2Absorber(unittest.TestCase):
    """Soda-lime removes a fraction of the CO₂ flowing through it and depletes with use."""

    def setUp(self) -> None:
        self.ab = CO2Absorber(capacity_mol=1.0, eta_fresh=0.99)

    def test_fresh_absorber_active(self) -> None:
        self.assertAlmostEqual(self.ab.removal_fraction(), 0.99, places=12)

    def test_exhausted_stops_removal(self) -> None:
        self.assertAlmostEqual(self.ab.removal_fraction(absorbed=1.0), 0.0, places=12)

    def test_linear_depletion(self) -> None:
        self.assertAlmostEqual(self.ab.removal_fraction(absorbed=0.5), 0.495, places=12)


class TestExpiratoryLimb(unittest.TestCase):
    """Check valve + PEEP valve (referenced to atmosphere) + resistance."""

    def setUp(self) -> None:
        self.limb = ExpiratoryLimbBranch('exp', GasNode('a', 1e-3), GasNode('b', 1e-3),
                                         resistance=cc.cmh2o_to_pa(5.0) / cc.lps_to_m3s(1.0),
                                         peep_cmh2o=5.0)

    def test_closed_below_peep(self) -> None:
        self.assertEqual(self.limb.q(P_ATM + cc.cmh2o_to_pa(4.9), P_ATM), 0.0)

    def test_flow_above_peep(self) -> None:
        q = self.limb.q(P_ATM + cc.cmh2o_to_pa(10.0), P_ATM)
        self.assertAlmostEqual(q, cc.lps_to_m3s(1.0), places=12)   # 5 cmH₂O over PEEP / 5 cmH₂O·s/L

    def test_check_valve_blocks_reverse(self) -> None:
        self.assertEqual(self.limb.q(P_ATM, P_ATM + cc.cmh2o_to_pa(10.0)), 0.0)

    def test_obstruction_scales_resistance(self) -> None:
        self.limb.obstruction = 4.0
        q = self.limb.q(P_ATM + cc.cmh2o_to_pa(10.0), P_ATM)
        self.assertAlmostEqual(q, cc.lps_to_m3s(0.25), places=12)


class TestLungModel(unittest.TestCase):
    """Lung mechanics: Paw + Pmus = R·V̇ + E·V (gauge pressures, V above relaxation volume)."""

    def setUp(self) -> None:
        self.lung = PatientLung(compliance_ml_cmh2o=50.0, resistance_cmh2o_s_l=5.0, frc_ml=2500.0)

    def test_pressure_at_relaxation_volume(self) -> None:
        self.lung.lung_volume = 0.0
        self.assertAlmostEqual(self.lung.alveolar_pressure_gauge(0.0), 0.0, places=12)

    def test_pressure_at_500ml(self) -> None:
        """V = 500 mL → P_alv = 10 cmH₂O gauge."""
        self.lung.lung_volume = cc.ml_to_m3(500.0)
        self.assertAlmostEqual(self.lung.alveolar_pressure_gauge(0.0), cc.cmh2o_to_pa(10.0), places=6)

    def test_equilibrium_no_flow(self) -> None:
        self.lung.lung_volume = cc.ml_to_m3(300.0)
        P_eq = self.lung.alveolar_pressure_gauge(0.0)
        self.assertAlmostEqual(self.lung.dVdt(P_eq, 0.0), 0.0, delta=1e-15)

    def test_inspiration_positive_flow(self) -> None:
        self.lung.lung_volume = 0.0
        self.assertGreater(self.lung.dVdt(cc.cmh2o_to_pa(10.0), 0.0), 0.0)

    def test_flow_value(self) -> None:
        """10 cmH₂O across 5 cmH₂O·s/L at V = 0 → 2 L/s."""
        self.lung.lung_volume = 0.0
        self.assertAlmostEqual(self.lung.dVdt(cc.cmh2o_to_pa(10.0), 0.0), cc.lps_to_m3s(2.0), places=12)

    def test_muscle_effort_inspiratory_positive(self) -> None:
        self.lung.enable_spontaneous_breathing(True, 12.0, 5.0, start_time=0.0)
        T_i = 0.33 * (60.0 / 12.0)
        self.assertAlmostEqual(self.lung.p_muscle(T_i / 2.0), cc.cmh2o_to_pa(5.0), places=9)
        self.assertEqual(self.lung.phase(T_i / 2.0), 'active')
        self.assertEqual(self.lung.phase(T_i * 1.5), 'relaxed')

    def test_effort_drives_inspiration_at_zero_paw(self) -> None:
        self.lung.enable_spontaneous_breathing(True, 12.0, 5.0, start_time=0.0)
        self.assertGreater(self.lung.dVdt(0.0, 0.5), 0.0)

    def test_compliance_si(self) -> None:
        expected = cc.ml_to_m3(50.0) / cc.cmh2o_to_pa(1.0)
        self.assertAlmostEqual(self.lung.C_lung, expected, places=12)

    def test_parameter_validation(self) -> None:
        with self.assertRaises(ValueError):
            PatientLung(compliance_ml_cmh2o=1.0)
        with self.assertRaises(ValueError):
            PatientLung(resistance_cmh2o_s_l=0.0)


class TestVaporizer(unittest.TestCase):
    """Vaporizer concentration equations."""

    def test_zero_concentration(self) -> None:
        v = Vaporizer()
        v.set_agent_concentration(0.0)
        self.assertAlmostEqual(v.split_ratio, 0.0, places=9)

    def test_split_ratio(self) -> None:
        v = Vaporizer(temperature=T_ROOM)
        v.set_agent_concentration(2.0, P_abs=P_ATM)
        psat     = v.p_sat()
        expected = min(1.0, 0.02 * P_ATM / psat)
        self.assertAlmostEqual(v.split_ratio, expected, places=6)

    def test_psat_temperature(self) -> None:
        v_cold = Vaporizer(temperature=T_ROOM)
        v_warm = Vaporizer(temperature=T_BODY)
        self.assertGreater(v_warm.p_sat(), v_cold.p_sat())

    def test_enrich_adds_agent(self) -> None:
        v = Vaporizer()
        v.set_agent_concentration(2.0, P_abs=P_ATM)
        base = GasMixture.air()
        enriched = v.enrich(base, P_ATM)
        self.assertGreater(enriched.fractions.get('agent', 0.0), 0.0)
        self.assertAlmostEqual(sum(enriched.fractions.values()), 1.0, places=9)


# ---------------------------------------------------------------------------
