"""Checks for the airway tree, agent PK/PD and the digital twin (python -m unittest test_twin)."""
import math
import unittest

import numpy as np

from airway_tree import AirwayTree, TreeMechanics, N_GEN
from anesthetic import AgentPK, Perfusion
from components import AnesthesiaMachinePlant
from constants import P_ATM, R_GAS, T_BODY
from digital_twin import LINK_KEYS, Demographics, DigitalTwin, VirtualLeonLink
from leon_control import AnesthesiaControlSystem, PlantActuatorInterface, PlantSensorInterface
from utils import cc


class TestAirwayTree(unittest.TestCase):
    def setUp(self):
        self.tree = AirwayTree()

    def test_structure_and_magnitude(self):
        self.assertEqual(N_GEN, 24)
        self.assertEqual(self.tree.n[23], 2 ** 23)
        dp = self.tree.generation_dp(0.5e-3, 0.1)
        R = cc.pa_to_cmh2o(dp.sum() / 0.5e-3) * 1e-3
        self.assertTrue(0.4 < R < 2.0, R)                       # adult airway resistance range
        self.assertGreater(dp[:6].sum() / dp.sum(), 0.5)        # central airways dominate
        self.assertLess(dp[17:].sum() / dp.sum(), 0.01)         # respiratory zone negligible

    def test_resistance_monotone_in_tone(self):
        k1 = [self.tree.rohrer(t)[0] for t in np.linspace(0, 0.9, 10)]
        self.assertTrue(np.all(np.diff(k1) > 0))

    def test_inflation_per_generation(self):
        """Tethered airways: bronchioles laminar R ∝ λ⁻³ (∝ 1/V); trachea rigid; whole-tree R falls with volume."""
        lam, Q = 1.1, 1e-6                                     # tiny flow → laminar everywhere
        r = self.tree.generation_dp(Q, 0.0, lam) / self.tree.generation_dp(Q, 0.0, 1.0)
        self.assertAlmostEqual(r[0], 1.0, places=12)
        np.testing.assert_allclose(r[11:], lam ** -3.0, rtol=1e-9)
        self.assertTrue(np.all((r[1:11] > lam ** -3.0) & (r[1:11] < 1.0)))   # cartilage: in between
        k1 = [self.tree.rohrer(0.1, l)[0] for l in (0.9, 1.0, 1.1, 1.3)]
        self.assertTrue(np.all(np.diff(k1) < 0), k1)
        m = TreeMechanics(self.tree, tone=0.1)
        dp = m.resistive_dp(0.5e-3, np.array([0.0, 0.5e-3, 1.0e-3]))
        self.assertTrue(np.all(np.diff(dp) < 0))
        self.assertAlmostEqual(float(m.resistive_dp(0.5e-3, 0.0)), m.K1 * 0.5e-3 + m.K2 * 0.25e-6, places=6)

    def test_rohrer_flow_inversion(self):
        m = TreeMechanics(self.tree, tone=0.3)
        for dp in (-800.0, -50.0, 30.0, 1500.0):
            for V in (0.0, 4e-4):                                  # flow() fast path == resistive_dp()
                Q = m.flow(dp + m.elastic_pressure(V), 0.0, V)
                self.assertAlmostEqual(float(m.resistive_dp(Q, V)), dp, places=6)

    def test_geometry(self):
        segs, gens, parent = self.tree.geometry(max_gen=11)
        self.assertTrue(np.all(parent[1:] < np.arange(1, len(parent))))
        self.assertEqual(len(segs), 2 ** 12 - 1)
        L = np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1)
        np.testing.assert_allclose(L, self.tree.L[gens])


class TestAgentPK(unittest.TestCase):
    def test_fa_fi_and_conservation(self):
        """Constant inspired sevoflurane, VA 4 L/min, FRC 2.5 L: FA/FI at 30 min ≈ 0.8–0.85 (Yasuda 1991)."""
        pk = AgentPK()
        F_I, F_A, F_t = 0.02, 0.0, np.zeros(3)
        n_va = 4e-3 / 60 * P_ATM / (R_GAS * T_BODY)
        N_A = P_ATM * 2.5e-3 / (R_GAS * T_BODY)
        dt, taken = 0.05, 0.0
        for _ in range(int(1800 / dt)):
            dF_t, up = pk.derivatives(F_A, F_t, P_ATM)
            F_A += dt * (n_va * (F_I - F_A) - up * (1 - F_A)) / N_A
            F_t += dt * dF_t
            taken += dt * up
        self.assertTrue(0.75 < F_A / F_I < 0.92, F_A / F_I)
        stored = float(pk.cap @ F_t) * P_ATM / (R_GAS * T_BODY)
        self.assertAlmostEqual(stored / taken, 1.0, places=9)

    def test_bronchodilation(self):
        pk = AgentPK()
        f = lambda mac: pk.tone(0.4, mac * pk.mac_pct / 100)
        self.assertEqual(f(0.0), 0.4)
        self.assertTrue(f(0.5) > f(1.0) > f(2.0) > 0.0)


class TestDigitalTwin(unittest.TestCase):
    """Virtual LEON with hidden patient: bronchospasm, C = 40, cardiac output ×1.2, sevoflurane on."""

    @classmethod
    def setUpClass(cls):
        demo = Demographics(170, 'F', 55, 65)
        plant = AnesthesiaMachinePlant()
        tree = AirwayTree(demo.height_cm, demo.sex, demo.age)
        plant.patient.frc = tree.frc_l * 1e-3
        plant.patient.set_tree_mechanics(TreeMechanics(tree, C_ml_cmh2o=40.0), tone0=0.4,
                                         pk=AgentPK(Perfusion(demo.weight_kg, 1.2), age=demo.age))
        plant._state = plant._initial_state()
        plant._inv0 = plant._invariant(plant._state)
        plant.set_fgf_settings(fgf_lpm=6.0, fio2_target=0.5)
        plant.vaporizer.set_agent_concentration(2.0)
        ctrl = AnesthesiaControlSystem(PlantSensorInterface(plant), PlantActuatorInterface(plant))
        ctrl.settings.mode = 'VCV'
        cls.link = VirtualLeonLink(plant)
        cls.twin = DigitalTwin(demo)
        cls.tone_log = []
        dt = 0.0025
        for k in range(int(180 / dt)):
            ctrl.step(dt)
            plant.step(dt)
            if k % 4 == 0:
                cls.twin.update(cls.link.read())
            if k % 4000 == 0 and 'inferred' in cls.twin.est:
                cls.tone_log.append(cls.twin.est['inferred']['airway_tone'])
        cls.plant = plant

    def test_link_exposes_only_machine_signals(self):
        self.assertEqual(set(self.link.read()), set(LINK_KEYS))
        self.assertNotIn('lung_vol_ml', LINK_KEYS)
        self.assertNotIn('Pmus_cmh2o', LINK_KEYS)

    def test_recovers_hidden_mechanics(self):
        m, i = self.twin.est['measured'], self.twin.est['inferred']
        true = self.plant.patient.mechanics
        self.assertAlmostEqual(m['C_ml_cmh2o'], 40.0, delta=0.8)
        self.assertAlmostEqual(m['K1_cmh2o_s_l'], true.R_cmh2o_s_l, delta=0.05 * true.R_cmh2o_s_l)
        self.assertAlmostEqual(i['airway_tone'], true.tone, delta=0.03)
        self.assertFalse(m['effort_detected'])

    def test_recovers_cardiac_output(self):
        self.assertAlmostEqual(self.twin.est['inferred']['co_scale'], 1.2, delta=0.12)

    def test_tracks_bronchodilation(self):
        self.assertGreater(self.tone_log[0], self.tone_log[-1] + 0.05)
        self.assertLess(self.plant.patient.mechanics.tone, 0.4)

    def test_safety_metrics_without_imaging(self):
        est = self.twin.est
        self.assertTrue(0 < est['measured']['driving_pressure_cmh2o'] < 40)
        self.assertTrue(0 < est['inferred']['strain_global'] < 1.5)
        self.assertGreater(est['inferred']['vt_max_ml'], 0)
        self.assertIsInstance(est['alerts'], list)

    def test_predictions(self):
        self.assertTrue(math.isfinite(self.twin.predict_ppeak(500, 30, 5)))
        t = self.twin.predict_time_to_mac(0.8)
        self.assertIsNotNone(t)


if __name__ == '__main__':
    unittest.main()
