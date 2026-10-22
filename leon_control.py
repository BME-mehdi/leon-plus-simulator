"""
leon_control.py
===============
Ventilator firmware: settings, ventilation modes (explicit state machines),
alarms and safety interlocks.  Talks to the plant only through
SensorInterface / ActuatorInterface, so the same firmware can drive the Python
plant, the Julia plant (zmq_plant_client) or hardware.

Pressure settings `pressure_control_cmh2o` and `pressure_support_cmh2o` are
ABOVE PEEP; the inspiratory pressure target sent to the plant is PEEP + setting.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class SensorInterface(ABC):
    @abstractmethod
    def read(self) -> dict:
        """Returns dictionary of sensor readings"""
        pass

class ActuatorInterface(ABC):
    @abstractmethod
    def set_valve(self, name: str, opening: float):
        """Sends one actuator command to the plant"""
        pass


class PlantSensorInterface(SensorInterface):
    """Adapter: any plant exposing get_states() (Python or Julia/ZMQ)."""
    def __init__(self, plant):
        self.plant = plant
    def read(self):
        s = self.plant.get_states()
        return {
            'paw': s['Paw_cmh2o'],
            'flow': s['flow_lpm'],
            'flow_insp': max(0.0, s['flow_lpm']),
            'volume_lung': s['lung_vol_ml'],
        }

class PlantActuatorInterface(ActuatorInterface):
    def __init__(self, plant):
        self.plant = plant
    def set_valve(self, name: str, opening: float):
        self.plant.set_valve(name, opening)


@dataclass
class VentilatorSettings:
    mode: str = "VCV"
    tidal_volume_ml: float = 500
    respiratory_rate_bpm: float = 12
    inspiratory_time_s: float = 1.0
    inspiratory_flow_lpm: float = 30.0
    pressure_control_cmh2o: float = 15.0     # above PEEP
    pressure_support_cmh2o: float = 10.0     # above PEEP
    peep_cmh2o: float = 5.0
    fio2_set: float = 0.21
    trigger_sensitivity_pressure: float = -2.0   # cmH₂O relative to PEEP
    trigger_lockout_s: float = 0.5               # no triggering this early in expiration
    psv_cycle_fraction: float = 0.25             # cycle off at this fraction of peak flow
    psv_max_ti_s: float = 3.0                    # safety back-up cycling
    apnea_delay_s: float = 30.0
    paw_high_alarm_cmh2o: float = 40.0
    apl_cmh2o: float = 1.0                       # APL valve, used in MAN/SPONT only


# Ventilator spill valve while the machine ventilates (bellows full → vent to scavenger)
VENT_SPILL_CMH2O = 2.0


class BreathPhase:
    INACTIVE = 0
    INSPIRATION = 1
    EXPIRATION = 2


class BreathController:
    """Breath phase timer + pressure trigger (Paw < PEEP + sensitivity during expiration)."""

    def __init__(self):
        self.phase = BreathPhase.EXPIRATION
        self.phase_start_time = 0.0

    def update(self, sensor_data, current_time, settings):
        dt_phase = current_time - self.phase_start_time
        triggered = (self.phase == BreathPhase.EXPIRATION
                     and dt_phase >= settings.trigger_lockout_s
                     and sensor_data.get('paw', 0.0) < settings.peep_cmh2o + settings.trigger_sensitivity_pressure)
        return self.phase, triggered, dt_phase

    def set_phase(self, new_phase, current_time):
        self.phase = new_phase
        self.phase_start_time = current_time


def _expiration_commands(settings):
    return {'insp_valve_open': 0.0, 'exp_valve_open': 1.0, 'peep_target_cmh2o': settings.peep_cmh2o,
            'apl_cmh2o': VENT_SPILL_CMH2O}


class VentilationMode(ABC):
    def __init__(self):
        self.breath_ctrl = BreathController()

    def enter(self, settings: VentilatorSettings, current_time: float):
        self.breath_ctrl.set_phase(BreathPhase.EXPIRATION, current_time)

    def exit(self):
        pass

    def begin_inspiration(self, current_time: float):
        self.breath_ctrl.set_phase(BreathPhase.INSPIRATION, current_time)

    @abstractmethod
    def compute_commands(self, sensor_data: dict, current_time: float, settings: VentilatorSettings) -> dict:
        pass


class _TimeCycledMode(VentilationMode):
    """Mandatory breaths: time-triggered (patient-triggered too if synchronised), time-cycled after Ti."""

    synchronized = False

    def _inspiratory_commands(self, settings) -> dict:
        raise NotImplementedError

    def compute_commands(self, sensor_data, current_time, settings):
        phase, triggered, dt_phase = self.breath_ctrl.update(sensor_data, current_time, settings)
        period = 60.0 / settings.respiratory_rate_bpm
        ti = settings.inspiratory_time_s

        if phase == BreathPhase.EXPIRATION and (dt_phase >= period - ti or (self.synchronized and triggered)):
            self.begin_inspiration(current_time)
            phase, dt_phase = BreathPhase.INSPIRATION, 0.0
        if phase == BreathPhase.INSPIRATION and dt_phase >= ti:
            self.breath_ctrl.set_phase(BreathPhase.EXPIRATION, current_time)
            phase = BreathPhase.EXPIRATION

        commands = _expiration_commands(settings)
        if phase == BreathPhase.INSPIRATION:
            commands.update(self._inspiratory_commands(settings))
            commands['insp_valve_open'] = 1.0
            commands['exp_valve_open'] = 0.0
        return commands


class PCVMode(_TimeCycledMode):
    """Pressure control: regulated inspiratory pressure PEEP + ΔP; flow and volume emerge."""
    def _inspiratory_commands(self, settings):
        return {'insp_pressure_target_cmh2o': settings.peep_cmh2o + settings.pressure_control_cmh2o}


class SPCVMode(PCVMode):
    """Synchronised PCV: as PCV, but a patient trigger in expiration starts the mandatory breath early."""
    synchronized = True


class VCVMode(_TimeCycledMode):
    """Volume control: constant inspiratory flow for Ti; airway pressure emerges."""
    def _inspiratory_commands(self, settings):
        return {'insp_flow_target_lpm': settings.inspiratory_flow_lpm}


class PSVMode(VentilationMode):
    """Pressure support: patient-triggered, pressure-limited, flow-cycled (with max-Ti back-up)."""

    def __init__(self):
        super().__init__()
        self.peak_flow = 0.0

    def compute_commands(self, sensor_data, current_time, settings):
        phase, triggered, dt_phase = self.breath_ctrl.update(sensor_data, current_time, settings)
        flow = sensor_data.get('flow_insp', 0.0)

        if phase == BreathPhase.EXPIRATION and triggered:
            self.begin_inspiration(current_time)
            phase, dt_phase = BreathPhase.INSPIRATION, 0.0

        if phase == BreathPhase.INSPIRATION:
            self.peak_flow = max(self.peak_flow, flow)
            flow_cycled = dt_phase > 0.1 and flow < settings.psv_cycle_fraction * self.peak_flow
            if flow_cycled or dt_phase >= settings.psv_max_ti_s:
                self.breath_ctrl.set_phase(BreathPhase.EXPIRATION, current_time)
                phase = BreathPhase.EXPIRATION

        commands = _expiration_commands(settings)
        if phase == BreathPhase.INSPIRATION:
            commands['insp_pressure_target_cmh2o'] = settings.peep_cmh2o + settings.pressure_support_cmh2o
            commands['insp_valve_open'] = 1.0
            commands['exp_valve_open'] = 0.0
        return commands

    def begin_inspiration(self, current_time):
        super().begin_inspiration(current_time)
        self.peak_flow = 0.0


class SIMVMode(VentilationMode):
    """
    SIMV: one mandatory PCV breath per period (synchronised to a patient trigger
    in the last 25 % of the window), PSV for spontaneous breaths in between.
    """

    def __init__(self):
        super().__init__()
        self.pcv = PCVMode()
        self.psv = PSVMode()
        self.is_mandatory = False
        self.window_start = 0.0

    def enter(self, settings, current_time):
        self.pcv.enter(settings, current_time)
        self.psv.enter(settings, current_time)
        self.is_mandatory = False
        self.window_start = current_time

    def compute_commands(self, sensor_data, current_time, settings):
        period = 60.0 / settings.respiratory_rate_bpm
        dt_window = current_time - self.window_start
        psv_expiring = self.psv.breath_ctrl.phase == BreathPhase.EXPIRATION
        _, triggered, _ = self.psv.breath_ctrl.update(sensor_data, current_time, settings)

        if not self.is_mandatory and psv_expiring and (
                dt_window >= period or (triggered and dt_window >= 0.75 * period)):
            self.window_start = current_time
            self.is_mandatory = True
            self.pcv.begin_inspiration(current_time)

        if self.is_mandatory:
            commands = self.pcv.compute_commands(sensor_data, current_time, settings)
            if self.pcv.breath_ctrl.phase == BreathPhase.EXPIRATION:
                self.is_mandatory = False
                self.psv.enter(settings, current_time)   # restart lockout after the mandatory breath
            return commands
        return self.psv.compute_commands(sensor_data, current_time, settings)


class _VentilatorOffMode(VentilationMode):
    """
    Ventilator driver off; the patient can breathe through the circle's passive
    inspiratory/expiratory valves (bellows acts as the reservoir bag).
    """
    apl_from_settings = False

    def compute_commands(self, sensor_data, current_time, settings):
        return {'insp_passive': 1.0, 'insp_valve_open': 1.0, 'exp_valve_open': 1.0,
                'peep_target_cmh2o': 0.0,
                'apl_cmh2o': settings.apl_cmh2o if self.apl_from_settings else 0.0}


class ManualSpontMode(_VentilatorOffMode):
    """MAN/SPONT: no machine breaths; pressure limited by the APL valve setting."""
    apl_from_settings = True


class MonitorMode(_VentilatorOffMode):
    """MON: ventilation off, monitoring and alarms only (APL fully open)."""


class HLMMode(VentilationMode):
    """
    HLM (heart-lung machine / bypass): no tidal ventilation; the driver holds the
    airway at PEEP (static inflation), apnea alarm suppressed.
    """

    def compute_commands(self, sensor_data, current_time, settings):
        return {'insp_pressure_target_cmh2o': settings.peep_cmh2o, 'insp_valve_open': 1.0,
                'exp_valve_open': 1.0, 'peep_target_cmh2o': settings.peep_cmh2o,
                'apl_cmh2o': VENT_SPILL_CMH2O}


class Alarm:
    def __init__(self, name, severity, condition_callable, message, latching=False):
        self.name = name
        self.severity = severity
        self.condition = condition_callable
        self.message = message
        self.latching = latching
        self.active = False
        self.latched = False

class AlarmManager:
    def __init__(self):
        self.alarms = [
            Alarm("High_Paw", "HIGH", lambda d, s: d.get('paw', 0) > s.paw_high_alarm_cmh2o, "Airway pressure high", True),
            Alarm("Apnea", "HIGH", lambda d, s: s.mode != 'HLM' and (d.get('t_now', 0) - d.get('last_trigger', d.get('t_now', 0))) > s.apnea_delay_s, "Apnea detected", True)
        ]
        self.log = []      # (time_s, message, 'ON' | 'OFF' | 'RESET')

    def update(self, sensor_data, settings):
        t = sensor_data.get('t_now', 0.0)
        active_alarms = []
        for a in self.alarms:
            is_firing = a.condition(sensor_data, settings)
            if is_firing != a.active:
                self.log.append((t, a.message, 'ON' if is_firing else 'OFF'))
            a.active = is_firing
            if is_firing and a.latching:
                a.latched = True
            if a.active or a.latched:
                active_alarms.append(a.message)
        return active_alarms

    def reset(self, t: float = 0.0):
        """Acknowledge latched alarms (alarms still firing stay active)."""
        for a in self.alarms:
            if a.latched and not a.active:
                self.log.append((t, a.message, 'RESET'))
            a.latched = False

class SafetyInterlocks:
    def apply(self, commands, sensor_data):
        if sensor_data.get('paw', 0.0) > 45.0: # Mechanical pop-off / safety cutoff
            commands['insp_valve_open'] = 0.0
            commands['exp_valve_open'] = 1.0
        return commands

class VentilatorStateMachine:
    def __init__(self):
        self.state = "STANDBY"
        self.current_mode_name = None
        self.current_mode_obj = None
        self.modes = {
            "VCV": VCVMode(),
            "PCV": PCVMode(),
            "S-PCV": SPCVMode(),
            "PSV": PSVMode(),
            "SIMV": SIMVMode(),
            "MAN/SPONT": ManualSpontMode(),
            "MON": MonitorMode(),
            "HLM": HLMMode(),
        }

    def evaluate(self, current_time, settings):
        if settings.mode not in self.modes:
            raise ValueError(f"unknown ventilation mode '{settings.mode}'")
        if settings.mode != self.current_mode_name:
            if self.current_mode_obj:
                self.current_mode_obj.exit()
            self.state = "MECH_VENT"
            self.current_mode_name = settings.mode
            self.current_mode_obj = self.modes[settings.mode]
            self.current_mode_obj.enter(settings, current_time)

class AnesthesiaControlSystem:
    def __init__(self, sensor: SensorInterface, actuator: ActuatorInterface):
        self.sensor = sensor
        self.actuator = actuator
        self.settings = VentilatorSettings()
        self.state_machine = VentilatorStateMachine()
        self.alarm_mgr = AlarmManager()
        self.safety = SafetyInterlocks()
        self.current_time = 0.0
        
        self.last_trigger_time = 0.0
        self._mode_seen = None
        
    def step(self, dt):
        self.current_time += dt
        data = self.sensor.read()
        data['t_now'] = self.current_time
        
        # Apnea detection: any inspiratory gas flow into the patient counts as a breath;
        # the apnea timer restarts on every mode change (e.g. leaving HLM / bypass)
        if data.get('flow', 0.0) > 2.0 or self.settings.mode != self._mode_seen:   # L/min
            self._mode_seen = self.settings.mode
            self.last_trigger_time = self.current_time
        data['last_trigger'] = self.last_trigger_time
        
        alarms = self.alarm_mgr.update(data, self.settings)
        
        self.state_machine.evaluate(self.current_time, self.settings)
        mode = self.state_machine.current_mode_obj
        
        commands = {}
        if mode:
            commands = mode.compute_commands(data, self.current_time, self.settings)
            
        commands = self.safety.apply(commands, data)
        for k, v in commands.items():
            self.actuator.set_valve(k, v)
            
        return alarms


MONITOR_KEYS = ('MV', 'VTe', 'Ppeak', 'PEEP', 'Freq', 'Pmean', 'Cstat', 'Resist')


def compute_monitoring(t, paw, flow, vol, window_s: float = 30.0) -> dict:
    """
    Ventilator-style monitored values computed ONLY from measurable signals:
    t (s), Paw (cmH₂O), flow (L/min, + = into patient), volume (mL).

    Breaths are detected as upward crossings of +2 L/min inspiratory flow; values
    refer to the last complete breath.  Cstat/Resist come from a least-squares fit
    of Paw = R·Q + V/C + P0 over that breath (valid for a passive patient; patient
    effort biases it, as on a real ventilator).  Unavailable values are NaN.
    """
    out = {k: float('nan') for k in MONITOR_KEYS}
    t, paw, flow, vol = (np.asarray(a, dtype=float) for a in (t, paw, flow, vol))
    if len(t) < 3:
        return out
    m = t >= t[-1] - window_s
    t, paw, flow, vol = t[m], paw[m], flow[m], vol[m]
    onsets = np.flatnonzero((flow[1:] > 2.0) & (flow[:-1] <= 2.0)) + 1
    if len(onsets) < 2:
        return out
    out['Freq'] = 60.0 * (len(onsets) - 1) / (t[onsets[-1]] - t[onsets[0]])
    b = slice(onsets[-2], onsets[-1])                     # last complete breath
    out['VTe'] = float(np.ptp(vol[b]))
    out['MV'] = out['VTe'] * out['Freq'] / 1000.0
    out['Ppeak'] = float(paw[b].max())
    out['Pmean'] = float(paw[b].mean())
    ee = (t[b] <= t[onsets[-1]] - 0.15)                   # end-expiration, before any trigger dip
    out['PEEP'] = float(paw[b][ee][-1]) if ee.any() else float('nan')
    A = np.column_stack([flow[b] / 60.0, vol[b] / 1000.0, np.ones(b.stop - b.start)])
    R, E, _ = np.linalg.lstsq(A, paw[b], rcond=None)[0]   # cmH₂O·s/L, cmH₂O/L
    if R > 0 and E > 0:
        out['Resist'], out['Cstat'] = float(R), 1000.0 / float(E)
    return out
