"""
test_julia_parity.py
====================
Checks that the Julia engine (julia_server.jl, via ZMQ) and the Python reference
engine produce the same coupled trajectory: same firmware, same patient, same
time step.  Starts the Julia server itself; skipped if Julia or pyzmq is missing.

Run:  python -m unittest test_julia_parity -v      (first run includes Julia JIT start-up)
"""
import os
import shutil
import subprocess
import time
import unittest

import numpy as np

from components import AnesthesiaMachinePlant
from leon_control import AnesthesiaControlSystem, PlantActuatorInterface, PlantSensorInterface

HERE = os.path.dirname(os.path.abspath(__file__))

try:
    import zmq  # noqa: F401
    from zmq_plant_client import ZMQAnesthesiaPlant
    HAVE_ZMQ = True
except ImportError:
    HAVE_ZMQ = False


def run(plant, set_patient, mode='PCV', T=10.0, dt=0.0025):
    set_patient()
    ctrl = AnesthesiaControlSystem(PlantSensorInterface(plant), PlantActuatorInterface(plant))
    ctrl.settings.mode = mode
    out = []
    for _ in range(int(round(T / dt))):
        ctrl.step(dt)
        plant.step(dt, method='rk4')
        s = plant.get_states()
        out.append((s['Paw_cmh2o'], s['lung_vol_ml'], s['flow_lpm'], s['etco2_mmhg']))
    return np.array(out)


@unittest.skipUnless(shutil.which('julia') and HAVE_ZMQ, "needs julia + pyzmq")
class TestJuliaParity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.server = subprocess.Popen(['julia', 'julia_server.jl'], cwd=HERE,
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in cls.server.stdout:               # wait until it is listening
            if 'listening' in line:
                break
        cls.jl = ZMQAnesthesiaPlant()

    @classmethod
    def tearDownClass(cls):
        cls.jl.socket.close(linger=0)
        cls.jl.context.term()
        cls.server.terminate()
        cls.server.wait(timeout=10)
        cls.server.stdout.close()

    def _compare(self, mode, R, C, effort):
        py = AnesthesiaMachinePlant()

        def py_patient():
            py.patient.set_mechanics(R, C)
            py.patient.enable_spontaneous_breathing(effort > 0, 15.0, effort)

        self.jl.reset()
        a = run(py, py_patient, mode)
        b = run(self.jl, lambda: self.jl.set_patient(R=R, C=C, effort_cmh2o=effort,
                                                     effort_rate_bpm=15.0, onset_s=0.0), mode)
        scale = np.max(np.abs(a), axis=0)
        rel = np.max(np.abs(a - b), axis=0) / scale
        self.assertTrue(np.all(rel < 1e-6), f"{mode}: max relative differences {rel}")

    def test_pcv_passive(self):
        self._compare('PCV', 5.0, 50.0, 0.0)

    def test_psv_with_effort(self):
        self._compare('PSV', 10.0, 30.0, 6.0)

    def test_vcv(self):
        self._compare('VCV', 8.0, 40.0, 0.0)

    def test_step_latency(self):
        self.jl.reset()
        t0 = time.perf_counter()
        for _ in range(1000):
            self.jl.step(0.0025)
        ms_per_step = (time.perf_counter() - t0) * 1e3 / 1000
        print(f"\n  Julia/ZMQ: {ms_per_step:.3f} ms per step (incl. round trip)")
        # 2.5 ms of simulated time must cost less than 2.5 ms of wall time for real-time use
        self.assertLess(ms_per_step, 2.5)


if __name__ == '__main__':
    unittest.main()
