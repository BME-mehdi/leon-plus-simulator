"""
test_schematic.py
=================
The live schematic must show exactly what the solver computes.

Run:  python -m unittest test_schematic -v      (uses the offscreen Qt platform)
"""
import os
import unittest

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from components import (AnesthesiaMachinePlant, ElectronicGasMixer, GasSupply, I_BEL, I_LUNG, I_V, I_YP,
                        R_GAS, T_ROOM, P_ATM)
from leon_control import AnesthesiaControlSystem, PlantActuatorInterface, PlantSensorInterface


def ventilated_plant(seconds, mode='VCV', effort=0.0):
    p = AnesthesiaMachinePlant()
    if effort:
        p.patient.enable_spontaneous_breathing(True, 15.0, effort)
    ctrl = AnesthesiaControlSystem(PlantSensorInterface(p), PlantActuatorInterface(p))
    ctrl.settings.mode = mode
    for _ in range(int(round(seconds / 0.0025))):
        ctrl.step(0.0025)
        p.step(0.0025)
    return p, ctrl


class TestSnapshotConsistency(unittest.TestCase):

    def test_snapshot_flows_reproduce_ode_balances(self):
        """Σ species of each node balance rebuilt from snapshot branch flows == ode_rhs."""
        p, _ = ventilated_plant(5.6, effort=3.0)          # mid-inspiration with patient effort
        p.circuit.set_leak(5.0)
        snap = p.circuit_snapshot()
        b = {k: v['n_mol_s'] for k, v in snap['branches'].items()}
        ds = p.ode_rhs(p.t, p.state)
        co2 = snap['devices']['co2_removed_mol_s']
        d_yp = b['fgf'] + b['flush'] + (b['driver'] - co2) - b['exp_limb'] - b['airway'] - b['leak']
        d_bel = b['exp_limb'] - b['driver'] - b['spill'] + b['nprv']
        scale = abs(b['driver']) + abs(b['airway']) + abs(b['exp_limb']) + 1e-12
        self.assertAlmostEqual(ds[I_YP].sum(), d_yp, delta=1e-12 * scale)
        self.assertAlmostEqual(ds[I_BEL].sum(), d_bel, delta=1e-12 * scale)
        self.assertEqual(ds[I_LUNG], b['airway'])

    def test_snapshot_units(self):
        p, _ = ventilated_plant(5.6)
        snap = p.circuit_snapshot()
        lpm_per_mol_s = R_GAS * T_ROOM / P_ATM * 60_000.0
        for name, br in snap['branches'].items():
            self.assertAlmostEqual(br['lpm'], br['n_mol_s'] * lpm_per_mol_s, places=9, msg=name)
        self.assertAlmostEqual(snap['nodes']['alveoli']['V_ml'], p.state[I_V] * 1e6, places=9)
        self.assertAlmostEqual(snap['branches']['fgf']['lpm'], 2.0, delta=0.01)   # default FGF 2 L/min


class TestHypoxicGuard(unittest.TestCase):

    def test_guard_flag(self):
        m = ElectronicGasMixer(GasSupply())
        m.set_flows(0.0, 2.0, 0.0)
        self.assertTrue(m.interlock_active)
        self.assertGreaterEqual(m.fio2, 0.2099)
        m.set_flows(1.0, 1.0, 0.0)
        self.assertFalse(m.interlock_active)


class TestSchematicWidget(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from pyqtgraph.Qt import QtWidgets
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_widget_follows_model(self):
        from circuit_schematic import MAX_TOTAL, CircuitSchematic
        w = CircuitSchematic()
        p = AnesthesiaMachinePlant()
        ctrl = AnesthesiaControlSystem(PlantSensorInterface(p), PlantActuatorInterface(p))
        ctrl.settings.mode = 'VCV'
        seen = {'insp': False, 'exp': False}
        for frame in range(int(8.0 / 0.033)):                 # 8 s of VCV at ~30 frames/s
            for _ in range(13):
                ctrl.step(0.0025)
                p.step(0.0025)
            snap = p.circuit_snapshot()
            w.update_from(snap, 0.033)
            self.assertLessEqual(w.particle_count(), MAX_TOTAL)
            drv, exp = snap['branches']['driver']['lpm'], snap['branches']['exp_limb']['lpm']
            # each disc is lifted exactly when its branch carries flow (both can be open for a
            # few ms at end-inspiration while the inspiratory valve closes with its 20 ms lag)
            self.assertEqual(w.valve_lift['insp'] > 0, abs(drv) > 0)
            self.assertEqual(w.valve_lift['exp'] > 0, abs(exp) > 0)
            seen['insp'] |= drv > 5.0 and exp < 0.5            # clear inspiration observed
            seen['exp'] |= exp > 5.0 and drv < 0.5             # clear expiration (valve lag decays exponentially)
            V = snap['nodes']['alveoli']['V_ml']
            self.assertAlmostEqual(w.lung_radius, 30.0 + 42.0 * np.sqrt(max(V, 0.0) / 1500.0), places=9)
        self.assertTrue(all(seen.values()))
        self.assertGreater(w.particle_count(), 0)
        self.assertIn(f"P = {snap['nodes']['y_piece']['P_cmh2o']:.2f} cmH₂O", w.tooltips['y_piece'])


if __name__ == '__main__':
    unittest.main()
