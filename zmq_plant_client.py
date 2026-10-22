import zmq
import json

class ZMQAnesthesiaPlant:
    """
    Drop-in replacement for AnesthesiaMachinePlant that offloads 
    the ODE physics simulation to a Julia ZMQ Server.
    """
    def __init__(self, endpoint="tcp://127.0.0.1:5555"):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.connect(endpoint)
        self._last_states = {}

        # Initial sync
        self._send_request({"command": "GET_STATES"})

    def _send_request(self, req):
        self.socket.send_string(json.dumps(req))
        resp_str = self.socket.recv_string()
        resp = json.loads(resp_str)
        if resp.get("status") == "error":
            raise RuntimeError(f"Julia plant error: {resp.get('error')}")
        if "states" in resp:
            self._last_states = resp["states"]
        return resp

    def step(self, dt, method='rk4'):
        self._send_request({"command": "STEP", "dt": dt, "method": method})

    def get_states(self):
        return self._last_states

    def set_valve(self, name, value):
        self._send_request({
            "command": "SET_VALVE",
            "name": name,
            "value": value
        })

    def set_fgf_settings(self, fgf_lpm=2.0, fio2_target=0.40):
        self._send_request({
            "command": "SET_FGF_SETTINGS",
            "fgf_lpm": fgf_lpm,
            "fio2_target": fio2_target
        })

    def activate_o2_flush(self, active):
        self._send_request({
            "command": "ACTIVATE_O2_FLUSH",
            "active": active
        })

    def set_patient(self, R=5.0, C=50.0, E2=0.0, effort_cmh2o=0.0, effort_rate_bpm=12.0,
                    ti_s=None, onset_s=None):
        """Patient mechanics + optional prescribed effort (same meaning as PatientLung)."""
        req = {"command": "SET_PATIENT", "R": R, "C": C, "E2": E2,
               "effort_cmh2o": effort_cmh2o, "effort_rate_bpm": effort_rate_bpm, "ti_s": ti_s}
        if onset_s is not None:
            req["onset_s"] = onset_s
        self._send_request(req)

    def set_leak(self, lpm_at_20cmh2o):
        self._send_request({"command": "SET_LEAK", "lpm_at_20cmh2o": lpm_at_20cmh2o})

    def reset(self):
        self._send_request({"command": "RESET"})
