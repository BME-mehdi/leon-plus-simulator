"""
leon_gui.py
===========
MODE A — interactive LEON PLUS front panel driving the coupled simulation
(firmware in leon_control.py, physics in components.py).  Every displayed
value is computed from the simulated plant state.

Run:  python leon_gui.py
"""
import datetime
import math
import sys
import time

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from airway_tree import AirwayTree, TreeMechanics
from airway_view import TwinPage
from anesthetic import AgentPK, Perfusion
from circuit_schematic import CircuitSchematic
from components import AnesthesiaMachinePlant, SimulationError
from digital_twin import Demographics, DigitalTwin, VirtualLeonLink
from patient_lung import PatientLungModel, RegionalMechanics
from leon_control import (AnesthesiaControlSystem, PlantActuatorInterface, PlantSensorInterface,
                          compute_monitoring)

MODES = ["MAN/SPONT", "VCV", "SIMV", "PCV", "S-PCV", "PSV", "HLM", "MON"]
TABS = ["Curves", "Schematic", "Trend Curves", "Trend Tab", "Alarm log", "Option", "Twin"]
TREND_COLUMNS = ['Time', 'Mode', 'Ppeak', 'PEEP', 'Pmean', 'VTe', 'MV', 'Freq', 'Cstat', 'Resist',
                 'FiO2 %', 'etCO2', 'MAC']
SEVO_MAC_PCT = 2.05     # adult (≈40 y) MAC of sevoflurane, vol %
N2O_MAC_PCT = 104.0     # MAC of nitrous oxide, vol %
ROTA_MAX_LPM = 10.0


def fmt(v, digits=0):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{digits}f}"


class LeonVentilatorWindow(QtWidgets.QMainWindow):
    """Window dedicated to the LEON PLUS interface and controls."""

    settings_changed = QtCore.pyqtSignal(dict)
    alarm_reset_requested = QtCore.pyqtSignal()
    o2_flush = QtCore.pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("LEON PLUS")
        self.resize(1100, 860)

        # Dark Blue Theme
        self.setStyleSheet("""
            QMainWindow { background-color: #0d1236; }
            QLabel { color: white; font-family: Arial; }
            QGroupBox { border: 1px solid #334466; margin-top: 1ex; color: #88aaff; font-weight: bold; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; }
            QDoubleSpinBox { background-color: #000000; color: white; border: 1px solid #555555; font-size: 18px; font-weight: bold; }
            QPushButton { background-color: #2b3b6b; color: white; border: 1px solid #111111; padding: 5px; font-weight: bold; }
            QPushButton:checked { background-color: #4CAF50; color: black; }
            QPushButton#tab { background-color: #1a234d; color: #aaaaaa; }
            QPushButton#tab:checked { background-color: #334466; color: white; }
            QTableWidget, QListWidget { background-color: #000000; color: white; gridline-color: #334466; font-size: 12px; }
            QHeaderView::section { background-color: #1a234d; color: #88aaff; border: 1px solid #334466; }
        """)

        main_widget = QtWidgets.QWidget()
        window_layout = QtWidgets.QVBoxLayout(main_widget)
        window_layout.setContentsMargins(5, 5, 5, 5)
        self.setCentralWidget(main_widget)

        # --- TOP STATUS BAR ---
        top_bar = QtWidgets.QHBoxLayout()
        self.warning_lbl = QtWidgets.QLabel("SYSTEM OK | AC PWR")
        self.warning_lbl.setStyleSheet("background-color: #00FF00; color: black; padding: 2px; font-weight: bold;")
        top_bar.addWidget(self.warning_lbl, stretch=1)

        adult_lbl = QtWidgets.QLabel("Adult")
        adult_lbl.setStyleSheet("background-color: #334466; color: white; padding: 2px; font-weight: bold;")
        adult_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        top_bar.addWidget(adult_lbl, stretch=1)

        self.clock_lbl = QtWidgets.QLabel()
        self.clock_lbl.setStyleSheet("background-color: #1a234d; color: white; padding: 2px;")
        self.clock_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        top_bar.addWidget(self.clock_lbl, stretch=1)
        window_layout.addLayout(top_bar)
        self._clock_timer = QtCore.QTimer(self)
        self._clock_timer.timeout.connect(self._update_clock)
        self._clock_timer.start(1000)
        self._update_clock()

        # --- MAIN BODY ---
        main_layout = QtWidgets.QHBoxLayout()
        window_layout.addLayout(main_layout, stretch=1)

        # --- LEFT SIDEBAR ---
        left_panel = QtWidgets.QFrame()
        left_panel.setFixedWidth(175)
        left_layout = QtWidgets.QVBoxLayout(left_panel)
        self.mode_label = QtWidgets.QLabel("VCV")
        self.mode_label.setStyleSheet("color: red; font-size: 20px; font-weight: bold;")
        left_layout.addWidget(self.mode_label)

        gas_box = QtWidgets.QGroupBox("Gas Measurement")
        gas_layout = QtWidgets.QVBoxLayout(gas_box)
        self.lbl_gas_o2 = QtWidgets.QLabel("O2: --")
        self.lbl_gas_co2 = QtWidgets.QLabel("etCO2: --")
        self.lbl_gas_n2o = QtWidgets.QLabel("N2O: --")
        self.lbl_gas_mac = QtWidgets.QLabel("MAC: --")
        for lbl in (self.lbl_gas_o2, self.lbl_gas_co2, self.lbl_gas_n2o, self.lbl_gas_mac):
            gas_layout.addWidget(lbl)
        left_layout.addWidget(gas_box)

        rota_box = QtWidgets.QGroupBox("Rotameter")
        rota_layout = QtWidgets.QHBoxLayout(rota_box)
        self.rota = {}

        def add_rota_bar(name, color):
            vbox = QtWidgets.QVBoxLayout()
            lbl = QtWidgets.QLabel(name)
            lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            bar = QtWidgets.QProgressBar()
            bar.setOrientation(QtCore.Qt.Orientation.Vertical)
            bar.setRange(0, int(ROTA_MAX_LPM * 10))       # 0.1 L/min resolution
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {color}; }}")
            val = QtWidgets.QLabel("0.0")
            val.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            val.setStyleSheet("font-size: 10px; color: #aaaaaa;")
            vbox.addWidget(lbl)
            vbox.addWidget(bar)
            vbox.addWidget(val)
            rota_layout.addLayout(vbox)
            self.rota[name] = (bar, val)

        add_rota_bar("O2", "#ffffff")
        add_rota_bar("N2O", "#0000ff")
        add_rota_bar("Air", "#ffff00")
        left_layout.addWidget(rota_box, stretch=1)
        left_layout.addWidget(QtWidgets.QLabel("L/min"), alignment=QtCore.Qt.AlignmentFlag.AlignCenter)
        left_layout.addStretch()
        main_layout.addWidget(left_panel)

        # --- CENTER AREA ---
        center_panel = QtWidgets.QWidget()
        center_layout = QtWidgets.QVBoxLayout(center_panel)
        main_layout.addWidget(center_panel, stretch=1)

        # Tabs
        tabs_layout = QtWidgets.QHBoxLayout()
        self.tab_group = QtWidgets.QButtonGroup(self)
        for i, name in enumerate(TABS):
            btn = QtWidgets.QPushButton(name)
            btn.setObjectName("tab")
            btn.setCheckable(True)
            btn.setChecked(i == 0)
            self.tab_group.addButton(btn, i)
            tabs_layout.addWidget(btn)
        tabs_layout.addStretch()
        center_layout.addLayout(tabs_layout)
        self.pages = QtWidgets.QStackedWidget()
        self.tab_group.idClicked.connect(self.pages.setCurrentIndex)
        center_layout.addWidget(self.pages, stretch=3)

        # Page 0 — Curves
        self.graph_widget = pg.GraphicsLayoutWidget()
        self.graph_widget.setBackground('#000000')
        self.pages.addWidget(self.graph_widget)
        self.plot_paw = self._create_plot(self.graph_widget, "Paw", "cmH2O", (255, 0, 0))
        self.graph_widget.nextRow()
        self.plot_flow = self._create_plot(self.graph_widget, "Flow", "L/min", (255, 255, 255))
        self.graph_widget.nextRow()
        self.plot_vol = self._create_plot(self.graph_widget, "Vol", "mL", (255, 255, 0))

        # Page 1 — live circuit schematic (gas particles, valves, inspector)
        self.schematic = CircuitSchematic()
        self.pages.addWidget(self.schematic)

        # Page 2 — Trend curves
        self.trend_widget = pg.GraphicsLayoutWidget()
        self.trend_widget.setBackground('#000000')
        self.pages.addWidget(self.trend_widget)
        self.trend_plots = {}
        for i, (key, unit, color) in enumerate((('Ppeak', 'cmH2O', (255, 0, 0)), ('VTe', 'mL', (255, 255, 0)),
                                                ('MV', 'L/min', (255, 255, 255)), ('etCO2', 'mmHg', (0, 255, 255)))):
            if i:
                self.trend_widget.nextRow()
            self.trend_plots[key] = self._create_plot(self.trend_widget, key, unit, color, show_time=True)
        self.trend_plots['Ppeak']['label'].setText("Ppeak / PEEP (orange) [cmH2O]")
        self.trend_peep_line = self.trend_plots['Ppeak']['plot'].plot(pen=pg.mkPen((255, 128, 0), width=2))

        # Page 3 — Trend table (newest first)
        self.trend_table = QtWidgets.QTableWidget(0, len(TREND_COLUMNS))
        self.trend_table.setHorizontalHeaderLabels(TREND_COLUMNS)
        self.trend_table.verticalHeader().setVisible(False)
        self.trend_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.pages.addWidget(self.trend_table)

        # Page 4 — Alarm log
        alarm_page = QtWidgets.QWidget()
        alarm_layout = QtWidgets.QVBoxLayout(alarm_page)
        self.alarm_list = QtWidgets.QListWidget()
        alarm_layout.addWidget(self.alarm_list)
        reset_btn = QtWidgets.QPushButton("Alarm reset (acknowledge latched alarms)")
        reset_btn.clicked.connect(self.alarm_reset_requested.emit)
        alarm_layout.addWidget(reset_btn)
        self.pages.addWidget(alarm_page)

        # Page 5 — Options
        opt_page = QtWidgets.QWidget()
        opt_layout = QtWidgets.QVBoxLayout(opt_page)
        opt_row1 = QtWidgets.QHBoxLayout()
        self.trig_spin = self._create_param_block(opt_row1, "Trigger", "cmH2O below PEEP", 0.5, 10.0, 2.0, step=0.5)
        self.apnea_spin = self._create_param_block(opt_row1, "Apnea time", "s", 5.0, 120.0, 30.0, step=5.0)
        self.pawmax_spin = self._create_param_block(opt_row1, "Paw high alarm", "cmH2O", 10.0, 80.0, 40.0)
        opt_layout.addLayout(opt_row1)
        opt_row2 = QtWidgets.QHBoxLayout()
        self.apl_spin = self._create_param_block(opt_row2, "APL (MAN/SPONT)", "cmH2O", 0.0, 70.0, 1.0)
        self.sevo_spin = self._create_param_block(opt_row2, "Sevoflurane", "vol %", 0.0, 8.0, 0.0, step=0.5)
        self.n2o_spin = self._create_param_block(opt_row2, "N2O share of FGF", "%", 0.0, 70.0, 0.0, step=10.0)
        opt_layout.addLayout(opt_row2)
        flush_btn = QtWidgets.QPushButton("O2 FLUSH  (hold: 50 L/min O2)")
        flush_btn.setStyleSheet("background-color: #335533; font-size: 16px; padding: 12px;")
        flush_btn.pressed.connect(lambda: self.o2_flush.emit(True))
        flush_btn.released.connect(lambda: self.o2_flush.emit(False))
        opt_layout.addWidget(flush_btn)
        opt_layout.addStretch()
        self.pages.addWidget(opt_page)

        # Page 6 — lung digital twin (3D airway tree)
        self.twin_page = TwinPage()
        self.pages.addWidget(self.twin_page)

        # Bottom Controls
        bottom_panel = QtWidgets.QFrame()
        bottom_panel.setStyleSheet("background-color: #1a234d; border-top: 2px solid #555555;")
        bottom_layout = QtWidgets.QVBoxLayout(bottom_panel)
        center_layout.addWidget(bottom_panel, stretch=1)

        # Mode Buttons (all functional)
        mode_layout = QtWidgets.QHBoxLayout()
        self.mode_group = QtWidgets.QButtonGroup(self)
        for m in MODES:
            btn = QtWidgets.QPushButton(m)
            btn.setCheckable(True)
            btn.setChecked(m == "VCV")
            self.mode_group.addButton(btn)
            btn.clicked.connect(self._on_mode_clicked)
            mode_layout.addWidget(btn)
        bottom_layout.addLayout(mode_layout)

        # Parameter Blocks
        param_layout = QtWidgets.QHBoxLayout()
        self.flow_spin = self._create_param_block(param_layout, "Flow", "L/min", 1.0, 100.0, 30.0)
        self.rate_spin = self._create_param_block(param_layout, "Freq", "bpm", 1.0, 60.0, 12.0)
        self.ti_spin = self._create_param_block(param_layout, "Ti", "s", 0.1, 5.0, 1.0, step=0.1)
        self.pcv_spin = self._create_param_block(param_layout, "Pinsp", "cmH2O above PEEP", 5.0, 50.0, 15.0)
        self.psv_spin = self._create_param_block(param_layout, "Psupp", "cmH2O above PEEP", 0.0, 50.0, 10.0)
        self.peep_spin = self._create_param_block(param_layout, "PEEP", "cmH2O", 0.0, 20.0, 5.0)

        # Stopwatch: Start → Stop → Reset
        stopwatch_frame = QtWidgets.QFrame()
        stopwatch_frame.setStyleSheet("background-color: #334466; border: 1px solid #111111; border-radius: 4px;")
        sw_layout = QtWidgets.QVBoxLayout(stopwatch_frame)
        self.sw_btn = QtWidgets.QPushButton("Start")
        self.sw_btn.clicked.connect(self._on_stopwatch)
        self.sw_time = QtWidgets.QLabel("00:00:00")
        self.sw_time.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.sw_time.setStyleSheet("border: none; background: transparent; font-size: 16px; font-weight: bold;")
        sw_layout.addWidget(self.sw_btn)
        sw_layout.addWidget(self.sw_time)
        param_layout.addWidget(stopwatch_frame)
        self._sw_start = None
        self._sw_accum = 0.0
        bottom_layout.addLayout(param_layout)

        # Patient model + fresh gas (simulator controls, not LEON PLUS front-panel items)
        patient_layout = QtWidgets.QHBoxLayout()
        self.r_spin = self._create_param_block(patient_layout, "Pat. R", "cmH2O·s/L", 0.5, 100.0, 5.0, step=0.5)
        self.c_spin = self._create_param_block(patient_layout, "Pat. C", "mL/cmH2O", 5.0, 200.0, 50.0, step=5.0)
        self.effort_spin = self._create_param_block(patient_layout, "Pmus max", "cmH2O (0=passive)", 0.0, 30.0, 0.0, step=0.5)
        self.effort_rate_spin = self._create_param_block(patient_layout, "Pat. rate", "bpm", 1.0, 60.0, 15.0)
        self.fio2_spin = self._create_param_block(patient_layout, "FiO2", "fraction", 0.21, 1.0, 0.40, step=0.05)
        self.fgf_spin = self._create_param_block(patient_layout, "FGF", "L/min", 0.2, 15.0, 2.0, step=0.5)
        bottom_layout.addLayout(patient_layout)

        # --- RIGHT SIDEBAR ---
        right_panel = QtWidgets.QFrame()
        right_panel.setFixedWidth(130)
        right_layout = QtWidgets.QVBoxLayout(right_panel)

        mon_box = QtWidgets.QGroupBox("Monitoring")
        mon_layout = QtWidgets.QVBoxLayout(mon_box)
        self.mon_labels = {
            'MV': self._add_mon_val(mon_layout, "MV", "L/min"),
            'VTe': self._add_mon_val(mon_layout, "VTe", "mL"),
            'Ppeak': self._add_mon_val(mon_layout, "Ppeak", "cmH2O"),
            'PEEP': self._add_mon_val(mon_layout, "PEEP", "cmH2O"),
            'Freq': self._add_mon_val(mon_layout, "Freq", "bpm"),
            'Pmean': self._add_mon_val(mon_layout, "Pmean", "cmH2O"),
            'Cstat': self._add_mon_val(mon_layout, "Cstat", "mL/cmH2O"),
            'Resist': self._add_mon_val(mon_layout, "Resist", "cmH2O/L/s"),
        }
        right_layout.addWidget(mon_box)
        right_layout.addStretch()
        main_layout.addWidget(right_panel)

    # ------------------------------------------------------------------ helpers
    def _update_clock(self):
        self.clock_lbl.setText(f"🔋 100%   {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")

    def _add_mon_val(self, layout, name, unit):
        lbl_name = QtWidgets.QLabel(f"{name} [{unit}]")
        lbl_name.setStyleSheet("color: #aaaaaa; font-size: 11px;")
        lbl_val = QtWidgets.QLabel("--")
        lbl_val.setStyleSheet("color: white; font-size: 22px; font-weight: bold;")
        lbl_val.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        layout.addWidget(lbl_name)
        layout.addWidget(lbl_val)
        return lbl_val

    def _create_param_block(self, layout, name, unit, min_val, max_val, default, step=1.0):
        frame = QtWidgets.QFrame()
        frame.setStyleSheet("background-color: #334466; border: 1px solid #111111; border-radius: 4px;")
        vbox = QtWidgets.QVBoxLayout(frame)
        vbox.setContentsMargins(2, 2, 2, 2)

        lbl = QtWidgets.QLabel(name)
        lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet("border: none; background: transparent; font-size: 12px;")

        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(min_val, max_val)
        spin.setDecimals(2 if step < 0.1 else 1)
        spin.setValue(default)
        spin.setSingleStep(step)
        spin.setKeyboardTracking(False)
        spin.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)

        unit_lbl = QtWidgets.QLabel(unit)
        unit_lbl.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        unit_lbl.setStyleSheet("border: none; background: transparent; font-size: 10px; color: #aaaaaa;")

        vbox.addWidget(lbl)
        vbox.addWidget(spin)
        vbox.addWidget(unit_lbl)

        layout.addWidget(frame)
        spin.valueChanged.connect(self._emit_settings)
        return spin

    def _create_plot(self, widget, title, unit, color, show_time=False):
        plot = widget.addPlot()
        if show_time:
            plot.setLabel('bottom', 'time (min)')
        else:
            plot.hideAxis('bottom')
        left_axis = plot.getAxis('left')
        left_axis.setPen('#555555')
        left_axis.setTextPen('#aaaaaa')
        label = pg.TextItem(f"{title} [{unit}]", color='#aaaaaa', anchor=(0, 0))
        plot.addItem(label)
        plot.showGrid(x=True, y=True, alpha=0.2)
        plot.setMouseEnabled(x=False, y=False)
        plot.setMenuEnabled(False)
        line = plot.plot(pen=pg.mkPen(color=color, width=2))
        return {'plot': plot, 'line': line, 'label': label}

    @staticmethod
    def _autoscale(p_dict, x0, x1, data):
        p_dict['plot'].setXRange(x0, x1, padding=0)
        data = np.asarray(data, dtype=float)
        data = data[np.isfinite(data)]
        if len(data):
            y_min, y_max = np.min(data), np.max(data)
            pad = max((y_max - y_min) * 0.1, 1.0)
            p_dict['plot'].setYRange(y_min - pad, y_max + pad, padding=0)
            p_dict['label'].setPos(x0, y_max + pad)

    def _on_mode_clicked(self):
        btn = self.mode_group.checkedButton()
        if btn:
            self.mode_label.setText(btn.text())
            self._emit_settings()

    def _on_stopwatch(self):
        state = self.sw_btn.text()
        if state == "Start":
            self._sw_start = time.perf_counter()
            self.sw_btn.setText("Stop")
        elif state == "Stop":
            self._sw_accum += time.perf_counter() - self._sw_start
            self._sw_start = None
            self.sw_btn.setText("Reset")
        else:
            self._sw_accum = 0.0
            self.sw_time.setText("00:00:00")
            self.sw_btn.setText("Start")

    def _emit_settings(self):
        mode_btn = self.mode_group.checkedButton()
        settings = {
            'mode': mode_btn.text() if mode_btn else "VCV",
            'resp_rate_bpm': self.rate_spin.value(),
            'ti_s': self.ti_spin.value(),
            'insp_flow_lpm': self.flow_spin.value(),
            'peep_cmh2o': self.peep_spin.value(),
            'pcv_target_cmh2o': self.pcv_spin.value(),
            'psv_target_cmh2o': self.psv_spin.value(),
            'R_cmh2o_s_l': self.r_spin.value(),
            'C_ml_cmh2o': self.c_spin.value(),
            'effort_cmh2o': self.effort_spin.value(),
            'effort_rate_bpm': self.effort_rate_spin.value(),
            'fio2': self.fio2_spin.value(),
            'fgf_lpm': self.fgf_spin.value(),
            'trigger_cmh2o': self.trig_spin.value(),
            'apnea_delay_s': self.apnea_spin.value(),
            'paw_high_alarm_cmh2o': self.pawmax_spin.value(),
            'apl_cmh2o': self.apl_spin.value(),
            'sevo_pct': self.sevo_spin.value(),
            'n2o_share_pct': self.n2o_spin.value(),
        }
        self.settings_changed.emit(settings)

    # ------------------------------------------------------------------ display
    def update_data(self, sim_t_arr, paw_arr, flow_arr, vol_arr, window_size_s, elapsed_s):
        mask = sim_t_arr >= (elapsed_s - window_size_s)
        t, p, f, v = sim_t_arr[mask], paw_arr[mask], flow_arr[mask], vol_arr[mask]
        self.plot_paw['line'].setData(t, p)
        self.plot_flow['line'].setData(t, f)
        self.plot_vol['line'].setData(t, v)
        max_t = max(window_size_s, elapsed_s)
        for p_dict, data in ((self.plot_paw, p), (self.plot_flow, f), (self.plot_vol, v)):
            self._autoscale(p_dict, max_t - window_size_s, max_t, data)
        if self._sw_start is not None:
            s = int(self._sw_accum + time.perf_counter() - self._sw_start)
            self.sw_time.setText(f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}")

    def update_monitoring(self, mon):
        digits = {'MV': 1, 'Pmean': 1, 'PEEP': 1, 'Resist': 1}
        for k, lbl in self.mon_labels.items():
            lbl.setText(fmt(mon[k], digits.get(k, 0)))

    def update_gas(self, states, flows_lpm, mac):
        self.lbl_gas_o2.setText(f"O2 i/e: {states['fio2_inspired'] * 100:.0f} / {states['fao2'] * 100:.0f} %")
        self.lbl_gas_co2.setText(f"etCO2: {states['etco2_mmhg']:.0f} mmHg")
        self.lbl_gas_n2o.setText(f"N2O: {states['n2o_pct']:.0f} %")
        self.lbl_gas_mac.setText(f"MAC: {mac:.2f}")
        for name, (bar, val) in self.rota.items():
            q = flows_lpm[name]
            bar.setValue(int(round(min(q, ROTA_MAX_LPM) * 10)))
            val.setText(f"{q:.1f}")

    def update_trends(self, trend):
        if not trend['t']:
            return
        tm = np.array(trend['t']) / 60.0
        x0, x1 = max(0.0, tm[-1] - 30.0), max(tm[-1], 1.0)
        for key, p in self.trend_plots.items():
            p['line'].setData(tm, np.array(trend[key], dtype=float))
            self._autoscale(p, x0, x1, trend[key] + (trend['PEEP'] if key == 'Ppeak' else []))
        self.trend_peep_line.setData(tm, np.array(trend['PEEP'], dtype=float))

    def add_trend_row(self, values):
        self.trend_table.insertRow(0)
        for col, v in enumerate(values):
            self.trend_table.setItem(0, col, QtWidgets.QTableWidgetItem(v))
        if self.trend_table.rowCount() > 500:
            self.trend_table.removeRow(500)

    def add_alarm_log(self, t, message, event):
        color = {'ON': '#ff5555', 'OFF': '#55ff55', 'RESET': '#aaaaaa'}[event]
        item = QtWidgets.QListWidgetItem(
            f"{datetime.datetime.now():%H:%M:%S}   sim {int(t) // 60:02d}:{int(t) % 60:02d}   {event:5}  {message}")
        item.setForeground(pg.mkColor(color))
        self.alarm_list.insertItem(0, item)

    def set_alarm_banner(self, alarms):
        if alarms:
            self.warning_lbl.setText(" | ".join(alarms))
            self.warning_lbl.setStyleSheet("background-color: red; color: white; font-weight: bold; padding: 2px;")
        else:
            self.warning_lbl.setText("SYSTEM OK | AC PWR")
            self.warning_lbl.setStyleSheet("background-color: #00FF00; color: black; font-weight: bold; padding: 2px;")


class SimulationEngine(QtCore.QObject):
    """Connects the LEON front panel, the firmware and the physics plant."""

    BUFFER_S = 35.0          # waveform history kept for display and monitoring
    TREND_EVERY_S = 5.0      # trend curve sampling
    TABLE_EVERY_S = 30.0     # trend table rows

    def __init__(self):
        super().__init__()
        self.window_size_s = 5.0
        self.plant = AnesthesiaMachinePlant()
        self.control_sys = AnesthesiaControlSystem(PlantSensorInterface(self.plant),
                                                   PlantActuatorInterface(self.plant))
        self.sim_t = 0.0
        self.buf = {k: [] for k in ('t', 'paw', 'flow', 'vol')}
        self.trend = {k: [] for k in ('t', 'Ppeak', 'PEEP', 'VTe', 'MV', 'etCO2')}
        self._next_trend = self.TREND_EVERY_S
        self._next_row = self.TABLE_EVERY_S
        self._log_seen = 0
        self._alarms = []
        self.twin = None                       # DigitalTwin once a twin patient is connected
        self.link = VirtualLeonLink(self.plant)
        self._n_steps = 0
        self._C = 50.0
        self._breath_volume_ml = 0.0

        self.leon_win = LeonVentilatorWindow()
        self.leon_win.twin_page.enable_requested.connect(self.on_twin_enable)
        self.leon_win.settings_changed.connect(self.on_leon_settings_changed)
        self.leon_win.alarm_reset_requested.connect(self.on_alarm_reset)
        self.leon_win.o2_flush.connect(self.plant.activate_o2_flush)
        self.leon_win._emit_settings()

        self.start_time = time.perf_counter()
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.on_tick)

    def start(self):
        self.leon_win.show()
        self.timer.start(33)

    @QtCore.pyqtSlot(dict)
    def on_leon_settings_changed(self, settings):
        st = self.control_sys.settings
        st.mode = settings['mode']
        st.respiratory_rate_bpm = settings['resp_rate_bpm']
        st.inspiratory_time_s = settings['ti_s']
        st.inspiratory_flow_lpm = settings['insp_flow_lpm']
        st.peep_cmh2o = settings['peep_cmh2o']
        st.pressure_control_cmh2o = settings['pcv_target_cmh2o']
        st.pressure_support_cmh2o = settings['psv_target_cmh2o']
        st.trigger_sensitivity_pressure = -settings['trigger_cmh2o']
        st.apnea_delay_s = settings['apnea_delay_s']
        st.paw_high_alarm_cmh2o = settings['paw_high_alarm_cmh2o']
        st.apl_cmh2o = settings['apl_cmh2o']

        # Patient and gas supply are physical inputs of the plant, not firmware settings
        patient = self.plant.patient
        self._C = settings['C_ml_cmh2o']
        if self.twin is None:
            patient.set_mechanics(settings['R_cmh2o_s_l'], self._C)
        else:   # twin patient: R comes from the airway tree and its tone, only C follows the slider
            m = patient.mechanics
            patient.set_tree_mechanics(m.with_compliance(self._C), patient.tone0, patient.pk)
            self.plant.resync_regions()
        effort, rate = settings['effort_cmh2o'], settings['effort_rate_bpm']
        e = patient.effort
        if effort <= 0:
            patient.enable_spontaneous_breathing(False)
        elif e is None or e.pmax_cmh2o != effort or e.rate_bpm != rate:   # keep phase if unchanged
            patient.enable_spontaneous_breathing(True, rate, effort, start_time=self.plant.t)
        # FGF split: N₂O takes its share, O₂/Air make up the rest so that the O₂ fraction
        # of the TOTAL fresh gas equals the FiO₂ setting (capped when the N₂O share leaves
        # too little room; the mixer's hypoxic-guard interlock still enforces ≥ 21 %).
        fgf, fio2 = settings['fgf_lpm'], settings['fio2']
        q_n2o = fgf * settings['n2o_share_pct'] / 100.0
        rest = fgf - q_n2o
        q_o2 = min(rest, max(0.0, (fio2 * fgf - 0.21 * rest) / 0.79))
        self.plant.mixer.set_flows(q_o2, q_n2o, rest - q_o2)
        self.plant.vaporizer.set_agent_concentration(settings['sevo_pct'])

    @QtCore.pyqtSlot(dict)
    def on_twin_enable(self, d):
        """Hidden simulated patient sized like the entered demographics, plus a twin that sees only the link."""
        demo = Demographics(d['height_cm'], d['sex'], d['age'], d['weight_kg'])
        patient, page = self.plant.patient, self.leon_win.twin_page
        pk = AgentPK(Perfusion(demo.weight_kg), age=demo.age)
        ct_case = d.get('ct_case')
        if ct_case is not None:       # doctor-confirmed CT: patient-specific 3D anatomy
            from patient_ct import PatientCTLungModel
            model = ct_case.geometry or PatientCTLungModel(ct_case)
            ct_case.geometry = model
            model.set_demographics(demo.height_cm, demo.sex, demo.age)
            tree = AirwayTree(demo.height_cm, demo.sex, demo.age)
            patient.frc = model.frc_l * 1e-3
            patient.set_tree_mechanics(TreeMechanics(tree, self._C, frc_l=model.frc_l), d['tone0'], pk)
            self.twin = DigitalTwin(demo, frc_l=model.frc_l * 1e-3)
            page.set_ct_tree(model, tree)
        elif d['case'] is not None:   # doctor-confirmed X-ray: patient-specific regional lung
            lung = PatientLungModel(d['case'].lung_image(), demo.height_cm, demo.sex, demo.age)
            patient.frc = lung.frc_l * 1e-3
            patient.set_tree_mechanics(RegionalMechanics(lung, self._C), d['tone0'], pk)
            self.twin = DigitalTwin(demo, lung=lung)
            page.set_patient_tree(lung, d['case'])
        else:
            tree = AirwayTree(demo.height_cm, demo.sex, demo.age)
            patient.frc = tree.frc_l * 1e-3
            patient.set_tree_mechanics(TreeMechanics(tree, self._C), d['tone0'], pk)
            self.twin = DigitalTwin(demo)
            page.set_population_tree(tree)
        self.plant.resync_regions()
        self._breath_volume_ml = 0.0

    @QtCore.pyqtSlot()
    def on_alarm_reset(self):
        self.control_sys.alarm_mgr.reset(self.sim_t)
        self._alarms = [a.message for a in self.control_sys.alarm_mgr.alarms if a.active]
        self.leon_win.set_alarm_banner(self._alarms)

    def on_tick(self):
        elapsed_s = time.perf_counter() - self.start_time
        dt = 0.0025   # RK4; resolves the ~10 ms valve/tubing transients (see test F)
        while self.sim_t < elapsed_s:
            self._alarms = self.control_sys.step(dt)   # firmware: read sensors, command actuators
            try:
                self.plant.step(dt, method='rk4')        # physics: advance the coupled ODEs
            except SimulationError as e:
                self.timer.stop()
                self.leon_win.warning_lbl.setText(f"SIMULATION STOPPED: {e}")
                self.leon_win.warning_lbl.setStyleSheet("background-color: red; color: white; font-weight: bold; padding: 2px;")
                print(e)
                return
            self.sim_t += dt
            self._n_steps += 1
            # Integrate the ventilator's measured airway flow since end expiration.
            # Positive flow is inspiration; reverse flow returns the estimate to zero.
            s = self.plant.get_states()
            self._breath_volume_ml = max(
                0.0, self._breath_volume_ml + s['flow_lpm'] * dt * (1000.0 / 60.0))
            if self.twin is not None and self._n_steps % 4 == 0:
                self.twin.update(self.link.read())
            self.buf['t'].append(self.sim_t)
            self.buf['paw'].append(s['Paw_cmh2o'])
            self.buf['flow'].append(s['flow_lpm'])
            self.buf['vol'].append(s['lung_vol_ml'])

        s = self.plant.get_states()
        arr = {k: np.array(v) for k, v in self.buf.items()}
        self.leon_win.update_data(arr['t'], arr['paw'], arr['flow'], arr['vol'], self.window_size_s, elapsed_s)
        mon = compute_monitoring(arr['t'], arr['paw'], arr['flow'], arr['vol'])
        self.leon_win.update_monitoring(mon)
        mac = s['agent_pct'] / SEVO_MAC_PCT + s['n2o_pct'] / N2O_MAC_PCT
        self.leon_win.update_gas(s, self.plant.mixer.flows_lpm, mac)
        twin_alerts = self.twin.est.get('alerts', []) if self.twin is not None else []
        self.leon_win.set_alarm_banner(self._alarms + [f"Twin (advisory): {a}" for a in twin_alerts])
        if self.leon_win.pages.currentWidget() is self.leon_win.schematic:
            now = time.perf_counter()
            self.leon_win.schematic.update_from(self.plant.circuit_snapshot(),
                                                min(now - getattr(self, '_last_frame', now), 0.1))
            self._last_frame = now
        elif self.leon_win.pages.currentWidget() is self.leon_win.twin_page and self.twin is not None:
            self.leon_win.twin_page.update_breathing(self._breath_volume_ml, self.twin)
            self.leon_win.twin_page.update_from(self.twin, self.plant.patient.mechanics)

        log = self.control_sys.alarm_mgr.log
        for t, msg, event in log[self._log_seen:]:
            self.leon_win.add_alarm_log(t, msg, event)
        self._log_seen = len(log)

        if self.sim_t >= self._next_trend:
            self._next_trend = self.sim_t + self.TREND_EVERY_S
            for k, v in (('t', self.sim_t), ('Ppeak', mon['Ppeak']), ('PEEP', mon['PEEP']),
                         ('VTe', mon['VTe']), ('MV', mon['MV']), ('etCO2', s['etco2_mmhg'])):
                self.trend[k].append(v)
            self.leon_win.update_trends(self.trend)
        if self.sim_t >= self._next_row:
            self._next_row = self.sim_t + self.TABLE_EVERY_S
            m = int(self.sim_t)
            self.leon_win.add_trend_row([
                f"{m // 3600:02d}:{m // 60 % 60:02d}:{m % 60:02d}", self.control_sys.settings.mode,
                fmt(mon['Ppeak']), fmt(mon['PEEP'], 1), fmt(mon['Pmean'], 1), fmt(mon['VTe']),
                fmt(mon['MV'], 1), fmt(mon['Freq']), fmt(mon['Cstat']), fmt(mon['Resist'], 1),
                fmt(s['fio2_inspired'] * 100), fmt(s['etco2_mmhg']), fmt(mac, 2)])

        keep = arr['t'] >= elapsed_s - self.BUFFER_S
        if len(keep) and not keep[0]:
            self.buf = {k: v[keep].tolist() for k, v in arr.items()}


def main():
    # pyqtgraph caches OpenGL shader programs globally. Share GL contexts across
    # the main Twin view and the modal CT review view so line shaders remain valid.
    QtCore.QCoreApplication.setAttribute(QtCore.Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QtWidgets.QApplication(sys.argv)
    engine = SimulationEngine()
    engine.start()
    print("Starting interactive real-time simulation...")
    sys.exit(app.exec())


if __name__ == '__main__':
    main()
