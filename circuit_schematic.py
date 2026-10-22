"""
circuit_schematic.py
====================
Live 2D "transparent reality" schematic of the anesthesia machine (inspired by the
Virtual Anesthesia Machine, the Simscape Medical Ventilator schematic and the
BioGears anesthesia-machine component set).

Everything animated here is driven by `AnesthesiaMachinePlant.circuit_snapshot()`:
the same pressures, volumes, compositions and branch flows the ODE solver uses.
Gas particles travel along each branch at a speed ∝ its flow and carry the
species the model says that branch carries.  Hover any node / branch for its
values; click to pin it in the info panel.  The gas supplies (pipeline,
cylinders) are drawn for context only — they are not simulated.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

SPECIES = ('O2', 'N2', 'N2O', 'CO2', 'agent', 'He')     # = physics.COMPONENTS order
SPECIES_COLORS = ['#ffffff', '#7f8fa6', '#3d7bff', '#ff6b3d', '#ffd400', '#ff66ff']
SPECIES_LABELS = ['O₂', 'N₂', 'N₂O', 'CO₂', 'Sevo', 'He']
AIR = np.array([0.21, 0.79, 0, 0, 0, 0], dtype=float)

LPM_PER_LENGTH = 40.0     # a branch flowing 40 L/min moves particles one path length per second
SPAWN_PER_LPM = 0.8       # particles spawned per second per L/min of flow
MAX_PER_BRANCH = 120
MAX_TOTAL = 600
P_COLOR_MAX = 40.0        # cmH₂O at the red end of the pressure colormap

BG = '#0d1236'
TUBE = '#8090b0'


def pressure_color(p_cmh2o: float) -> QtGui.QColor:
    """Blue (0 cmH₂O) → green → red (≥ 40 cmH₂O)."""
    x = min(max(p_cmh2o / P_COLOR_MAX, 0.0), 1.0)
    return QtGui.QColor.fromHsvF((1.0 - x) * 0.66, 0.85, 1.0)


class Polyline:
    """Polyline path with arc-length parametrisation (vectorised point lookup)."""

    def __init__(self, pts: List[Tuple[float, float]]):
        self.p = np.asarray(pts, dtype=float)
        seg = np.hypot(*np.diff(self.p, axis=0).T)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = self.cum[-1]

    def at(self, s: np.ndarray) -> np.ndarray:
        d = np.clip(s, 0.0, 1.0) * self.length
        return np.column_stack([np.interp(d, self.cum, self.p[:, 0]), np.interp(d, self.cum, self.p[:, 1])])

    def qpath(self, i0: int = 0, i1: Optional[int] = None) -> QtGui.QPainterPath:
        pts = self.p[i0:None if i1 is None else i1 + 1]
        path = QtGui.QPainterPath(QtCore.QPointF(*pts[0]))
        for x, y in pts[1:]:
            path.lineTo(x, y)
        return path

    def mid(self) -> Tuple[float, float]:
        return tuple(self.at(np.array([0.5]))[0])


class ParticleLayer(QtWidgets.QGraphicsItem):
    """Paints every gas particle (all branches and volumes) in one pass."""

    def __init__(self, rect: QtCore.QRectF):
        super().__init__()
        self._rect = rect
        self.xy = np.zeros((0, 2))
        self.species = np.zeros(0, dtype=int)
        self.brushes = [QtGui.QBrush(QtGui.QColor(c)) for c in SPECIES_COLORS]

    def boundingRect(self):
        return self._rect

    def set_points(self, xy: np.ndarray, species: np.ndarray):
        self.xy, self.species = xy, species
        self.update()

    def paint(self, painter, option, widget=None):
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        for k, brush in enumerate(self.brushes):
            sel = self.xy[self.species == k]
            if len(sel):
                painter.setBrush(brush)
                for x, y in sel:
                    painter.drawEllipse(QtCore.QPointF(x, y), 2.6, 2.6)


class CircuitSchematic(QtWidgets.QGraphicsView):
    """Live pneumatic schematic.  Call `update_from(plant.circuit_snapshot(), dt)` each frame."""

    W, H = 1180, 720

    def __init__(self, parent=None, seed: int = 0):
        super().__init__(parent)
        self.rng = np.random.default_rng(seed)
        self.scene_ = QtWidgets.QGraphicsScene(0, 0, self.W, self.H)
        self.setScene(self.scene_)
        self.setBackgroundBrush(QtGui.QBrush(QtGui.QColor(BG)))
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.setMouseTracking(True)
        self.pinned: Optional[str] = None
        self.tooltips: Dict[str, str] = {}
        self._hit: Dict[str, QtWidgets.QGraphicsItem] = {}
        self._build()

    # ------------------------------------------------------------------ geometry
    def _build(self):
        sc = self.scene_
        self.paths = {
            # supplies → flowmeters → manifold (context: flows come from the mixer state)
            'sup_O2':  Polyline([(95, 75), (190, 75), (190, 215), (190, 60), (190, 45), (300, 45)]),
            'sup_N2O': Polyline([(95, 150), (230, 150), (230, 215), (230, 60), (230, 45), (300, 45)]),
            'sup_Air': Polyline([(95, 225), (270, 225), (270, 215), (270, 60), (270, 45), (300, 45)]),
            'mix':     Polyline([(300, 45), (345, 45), (345, 95), (370, 95)]),
            'fgf':     Polyline([(450, 95), (520, 95), (720, 95), (720, 520)]),
            'flush':   Polyline([(95, 75), (120, 75), (120, 20), (500, 20), (520, 95)]),
            # circle system
            'driver':  Polyline([(190, 565), (190, 640), (300, 640), (420, 640), (480, 640),
                                 (480, 520), (560, 520), (720, 520), (840, 520)]),
            'exp_limb': Polyline([(840, 400), (650, 400), (560, 400), (262, 400)]),
            'airway':  Polyline([(840, 460), (920, 460), (985, 460)]),
            'spill':   Polyline([(245, 322), (245, 300), (300, 300)]),
            'nprv':    Polyline([(35, 450), (118, 450)]),
            'leak':    Polyline([(840, 520), (880, 580), (930, 620)]),
        }
        self.branch_src = {          # (snapshot branch key, sign source)
            'mix': 'fgf', 'fgf': 'fgf', 'flush': 'flush', 'driver': 'driver', 'exp_limb': 'exp_limb',
            'airway': 'airway', 'spill': 'spill', 'nprv': 'nprv', 'leak': 'leak',
        }
        self.particles = {k: {'s': np.zeros(0), 'sp': np.zeros(0, dtype=int), 'acc': 0.0} for k in self.paths}

        pen = lambda c, w=10: QtGui.QPen(QtGui.QColor(c), w, QtCore.Qt.PenStyle.SolidLine,
                                         QtCore.Qt.PenCapStyle.RoundCap, QtCore.Qt.PenJoinStyle.RoundJoin)
        self._pen = pen

        # Tubes (pressure-tinted outlines are updated each frame)
        self.tubes: Dict[str, List[QtWidgets.QGraphicsPathItem]] = {}
        self.tube_inner: Dict[str, List[QtWidgets.QGraphicsPathItem]] = {}
        segments = {
            'sup_O2': [(0, None)], 'sup_N2O': [(0, None)], 'sup_Air': [(0, None)], 'mix': [(0, None)],
            'fgf': [(0, None)], 'flush': [(0, None)],
            'driver_bel': [('driver', 0, 5)], 'driver_yp': [('driver', 5, None)],
            'exp_limb': [(0, None)], 'airway': [(0, None)], 'spill': [(0, None)],
            'nprv': [(0, None)], 'leak': [(0, None)],
        }
        for name, segs in segments.items():
            items = []
            for seg in segs:
                key, i0, i1 = (seg[0], seg[1], seg[2]) if isinstance(seg[0], str) else (name, seg[0], seg[1])
                item = sc.addPath(self.paths[key].qpath(i0, i1), pen(TUBE, 12))
                item.setZValue(1)
                inner = sc.addPath(self.paths[key].qpath(i0, i1), pen('#141a40', 7))
                inner.setZValue(2)
                items.append(item)
                self.tube_inner.setdefault(name, []).append(inner)
            self.tubes[name] = items
        self._set_tube_visible('leak', False)

        # ---------------- gas supplies (not simulated) ----------------
        for name, y, col in (('O₂', 75, '#ffffff'), ('N₂O', 150, '#3d7bff'), ('Air', 225, '#ffe066')):
            cyl = sc.addRect(20, y - 28, 42, 56, QtGui.QPen(QtGui.QColor(col), 2), QtGui.QBrush(QtGui.QColor('#222a55')))
            cyl.setZValue(3)
            sc.addEllipse(26, y - 36, 30, 14, QtGui.QPen(QtGui.QColor(col), 2), QtGui.QBrush(QtGui.QColor('#222a55'))).setZValue(3)
            self._text(name, 26, y - 10, col, 11, bold=True)
            self._text('4 bar', 66, y - 22, '#aaaaaa', 8)
            self._hitbox(f'supply_{name}', QtCore.QRectF(18, y - 38, 48, 70))
        self._text('Pipeline / cylinders', 12, 262, '#88aaff', 9, bold=True)

        # ---------------- flowmeters + hypoxic guard ----------------
        self.bobbins = {}
        for gas, x, col in (('O2', 190, '#ffffff'), ('N2O', 230, '#3d7bff'), ('Air', 270, '#ffe066')):
            glass = sc.addRect(x - 11, 55, 22, 165, QtGui.QPen(QtGui.QColor('#aac4ff'), 1.5),
                               QtGui.QBrush(QtGui.QColor(255, 255, 255, 25)))
            glass.setZValue(4)
            b = sc.addEllipse(-8, -6, 16, 12, QtGui.QPen(QtGui.QColor('#000000'), 1), QtGui.QBrush(QtGui.QColor(col)))
            b.setZValue(6)
            self.bobbins[gas] = b
            self._hitbox(f'flowmeter_{gas}', QtCore.QRectF(x - 12, 55, 24, 165))
        self.guard = sc.addLine(190, 232, 230, 232, QtGui.QPen(QtGui.QColor('#555555'), 4))
        self.guard.setZValue(5)
        self._text('hypoxic guard', 172, 238, '#aaaaaa', 8)
        self._text('Flowmeters', 175, 250, '#88aaff', 9, bold=True)
        self.flow_text = {g: self._text('', x - 14, 30 if g != 'N2O' else 30, '#cccccc', 8)
                          for g, x in (('O2', 190), ('N2O', 230), ('Air', 270))}
        for g, x in (('O2', 176), ('N2O', 222), ('Air', 260)):
            self.flow_text[g].setPos(x, 222 + 26)
            self.flow_text[g].setVisible(False)

        # ---------------- vaporizer, CGO, O₂ flush ----------------
        vap = sc.addRect(370, 60, 80, 85, QtGui.QPen(QtGui.QColor('#ffd400'), 2), QtGui.QBrush(QtGui.QColor('#2a2a10')))
        vap.setZValue(4)
        sc.addRect(378, 110, 64, 28, QtGui.QPen(QtCore.Qt.PenStyle.NoPen), QtGui.QBrush(QtGui.QColor(255, 212, 0, 110))).setZValue(5)
        self.vap_text = self._text('SEVO 0.0 %', 376, 66, '#ffd400', 9, bold=True)
        self._text('Vaporizer', 378, 148, '#88aaff', 9, bold=True)
        self._hitbox('vaporizer', QtCore.QRectF(370, 60, 80, 85))
        self._text('CGO', 500, 103, '#aaaaaa', 8)
        self.flush_btn = sc.addEllipse(290, 9, 22, 22, QtGui.QPen(QtGui.QColor('#88ff88'), 2), QtGui.QBrush(QtGui.QColor('#224422')))
        self.flush_btn.setZValue(6)
        self._text('O₂ flush', 318, 4, '#88ff88', 8)
        self._hitbox('flush_btn', QtCore.QRectF(288, 7, 26, 26))

        # ---------------- bellows / ventilator ----------------
        house = sc.addRect(120, 322, 142, 243, QtGui.QPen(QtGui.QColor('#aac4ff'), 2), QtGui.QBrush(QtGui.QColor(255, 255, 255, 18)))
        house.setZValue(3)
        self.bellows = sc.addRect(130, 400, 122, 160, QtGui.QPen(QtGui.QColor('#cfd8ff'), 2),
                                  QtGui.QBrush(QtGui.QColor(160, 180, 255, 40)))
        self.bellows.setZValue(4)
        self.bellows_folds = [sc.addLine(0, 0, 0, 0, QtGui.QPen(QtGui.QColor('#cfd8ff'), 1)) for _ in range(6)]
        for f in self.bellows_folds:
            f.setZValue(5)
        self._text('Bellows / bag', 140, 568, '#88aaff', 9, bold=True)
        self.drive_text = self._text('', 8, 335, '#66ff66', 9, bold=True)
        self.drive_arrow = sc.addPolygon(QtGui.QPolygonF([QtCore.QPointF(184, 322), QtCore.QPointF(196, 322), QtCore.QPointF(190, 334)]),
                                         QtGui.QPen(QtGui.QColor('#66ff66')), QtGui.QBrush(QtGui.QColor('#66ff66')))
        self.drive_arrow.setZValue(7)
        self._hitbox('bellows', QtCore.QRectF(120, 322, 142, 243))

        # spill / APL valve + scavenger, NPRV
        self.spill_lid = sc.addRect(231, 304, 28, 6, QtGui.QPen(QtGui.QColor('#ffaa55'), 1), QtGui.QBrush(QtGui.QColor('#ffaa55')))
        self.spill_lid.setZValue(7)
        self.spill_text = self._text('spill/APL', 290, 268, '#ffaa55', 8)
        sc.addRect(300, 284, 62, 32, QtGui.QPen(QtGui.QColor('#999999'), 1.5), QtGui.QBrush(QtGui.QColor('#202020'))).setZValue(3)
        self._text('scavenger', 304, 293, '#bbbbbb', 8)
        self._hitbox('spill', QtCore.QRectF(228, 296, 34, 26))
        self.nprv_dot = sc.addEllipse(70, 443, 14, 14, QtGui.QPen(QtGui.QColor('#88ccff'), 1.5), QtGui.QBrush(QtGui.QColor('#203050')))
        self.nprv_dot.setZValue(7)
        self._text('neg. pressure\nrelief (air)', 20, 462, '#88ccff', 8)

        # ---------------- soda lime ----------------
        self.absorber = sc.addRect(300, 610, 120, 60, QtGui.QPen(QtGui.QColor('#dddddd'), 2), QtGui.QBrush(QtGui.QColor('#f4f4f4')))
        self.absorber.setZValue(3)
        self.absorber_text = self._text('Soda lime', 330, 676, '#88aaff', 9, bold=True)
        self._hitbox('absorber', QtCore.QRectF(300, 610, 120, 60))

        # ---------------- unidirectional valves + PEEP ----------------
        self.valves = {}
        for key, x, y, label in (('insp', 560, 520, 'insp. valve'), ('exp', 650, 400, 'exp. valve')):
            dome = sc.addEllipse(x - 18, y - 30, 36, 36, QtGui.QPen(QtGui.QColor('#aac4ff'), 2), QtGui.QBrush(QtGui.QColor(255, 255, 255, 25)))
            dome.setZValue(8)
            disc = sc.addRect(x - 13, 0, 26, 4, QtGui.QPen(QtGui.QColor('#ffffff')), QtGui.QBrush(QtGui.QColor('#ffffff')))
            disc.setZValue(9)
            self.valves[key] = (disc, y)
            self._text(label, x - 26, y + 8, '#aaaaaa', 8)
            self._hitbox(f'{key}_valve', QtCore.QRectF(x - 20, y - 32, 40, 40))
        peep = sc.addRect(545, 382, 30, 36, QtGui.QPen(QtGui.QColor('#ff88cc'), 2), QtGui.QBrush(QtGui.QColor('#331a2a')))
        peep.setZValue(8)
        self.peep_text = self._text('PEEP', 538, 360, '#ff88cc', 8, bold=True)
        self._hitbox('peep_valve', QtCore.QRectF(545, 382, 30, 36))
        self._text('Expiratory limb', 360, 378, '#88aaff', 9, bold=True)
        self._text('Inspiratory limb', 600, 528, '#88aaff', 9, bold=True)
        self._text('fresh gas', 726, 240, '#aaaaaa', 8)

        # ---------------- Y-piece, leak, lungs ----------------
        yp = sc.addRect(828, 392, 24, 136, QtGui.QPen(QtGui.QColor('#aac4ff'), 2), QtGui.QBrush(QtGui.QColor(255, 255, 255, 30)))
        yp.setZValue(3)
        self._text('Y-piece', 818, 534, '#88aaff', 9, bold=True)
        self._hitbox('y_piece', QtCore.QRectF(826, 390, 28, 140))
        self.leak_text = self._text('leak ≋', 900, 628, '#ff5555', 9, bold=True)
        self.leak_text.setVisible(False)
        self.lungs = []
        for cy in (395, 525):
            item = sc.addEllipse(0, 0, 1, 1, QtGui.QPen(QtGui.QColor('#ff9fb3'), 2), QtGui.QBrush(QtGui.QColor(255, 120, 150, 60)))
            item.setZValue(3)
            self.lungs.append((item, 1045.0, float(cy)))
        sc.addLine(985, 460, 1010, 410, QtGui.QPen(QtGui.QColor(TUBE), 6)).setZValue(1)
        sc.addLine(985, 460, 1010, 510, QtGui.QPen(QtGui.QColor(TUBE), 6)).setZValue(1)
        self._text('Patient lungs', 1000, 600, '#88aaff', 9, bold=True)
        self.diaphragm = self._text('', 990, 618, '#66ff66', 9, bold=True)
        self._hitbox('alveoli', QtCore.QRectF(990, 330, 130, 260))
        self._hitbox('airway', QtCore.QRectF(855, 448, 130, 24))

        # Branch hit areas (for tooltips) along their paths
        for key in ('fgf', 'driver', 'exp_limb', 'spill', 'nprv', 'leak'):
            stroker = QtGui.QPainterPathStroker()
            stroker.setWidth(14)
            item = self.scene_.addPath(stroker.createStroke(self.paths[key].qpath()), QtGui.QPen(QtCore.Qt.PenStyle.NoPen),
                                       QtGui.QBrush(QtGui.QColor(0, 0, 0, 1)))
            item.setZValue(10)
            item.setData(0, key)
            self._hit[key] = item

        # flow labels on branches
        self.flow_labels = {}
        for key, (x, y) in {'fgf': (726, 300), 'driver': (430, 585), 'exp_limb': (700, 372), 'airway': (868, 432),
                            'spill': (300, 320), 'nprv': (40, 425), 'leak': (930, 600), 'mix': (300, 55)}.items():
            self.flow_labels[key] = self._text('', x, y, '#dddddd', 8)

        # Particles live in the volumes too (bellows, y-piece, lungs)
        self.vol_particles = {
            'bellows': {'u': self.rng.random((60, 2)), 'sp': np.zeros(60, dtype=int)},
            'y_piece': {'u': self.rng.random((10, 2)), 'sp': np.zeros(10, dtype=int)},
            'alveoli': {'u': self.rng.random((70, 2)), 'sp': np.zeros(70, dtype=int)},
        }
        self.layer = ParticleLayer(QtCore.QRectF(0, 0, self.W, self.H))
        self.layer.setZValue(20)
        sc.addItem(self.layer)

        # Legend + pressure colour bar + info panel
        x0 = 470
        self._text('Gas:', x0, 676, '#88aaff', 9, bold=True)
        for i, (lbl, col) in enumerate(zip(SPECIES_LABELS[:5], SPECIES_COLORS[:5])):
            sc.addEllipse(x0 + 40 + i * 62, 682, 9, 9, QtGui.QPen(QtCore.Qt.PenStyle.NoPen), QtGui.QBrush(QtGui.QColor(col))).setZValue(21)
            self._text(lbl, x0 + 52 + i * 62, 676, col, 9)
        self._text('particle speed ∝ simulated flow', x0, 694, '#888888', 8)
        grad = QtGui.QLinearGradient(905, 0, 1085, 0)
        for x in np.linspace(0, 1, 6):
            grad.setColorAt(x, pressure_color(x * P_COLOR_MAX))
        sc.addRect(905, 680, 180, 10, QtGui.QPen(QtCore.Qt.PenStyle.NoPen), QtGui.QBrush(grad)).setZValue(21)
        self._text('tube pressure  0', 818, 676, '#aaaaaa', 8)
        self._text(f'{P_COLOR_MAX:.0f} cmH₂O', 1090, 676, '#aaaaaa', 8)
        panel = sc.addRect(860, 8, 312, 190, QtGui.QPen(QtGui.QColor('#334466'), 1), QtGui.QBrush(QtGui.QColor(10, 14, 40, 230)))
        panel.setZValue(22)
        self.info = QtWidgets.QGraphicsTextItem()
        self.info.setDefaultTextColor(QtGui.QColor('#ffffff'))
        self.info.setFont(QtGui.QFont('monospace', 8))
        self.info.setPos(866, 12)
        self.info.setTextWidth(300)
        self.info.setZValue(23)
        sc.addItem(self.info)
        self.info.setPlainText('Hover a part for live values.\nClick to pin it here.')

    def _text(self, s, x, y, color, size, bold=False):
        item = self.scene_.addSimpleText(s)
        f = QtGui.QFont('Arial', size)
        f.setBold(bold)
        item.setFont(f)
        item.setBrush(QtGui.QBrush(QtGui.QColor(color)))
        item.setPos(x, y)
        item.setZValue(15)
        return item

    def _set_tube_visible(self, name, visible):
        for it in self.tubes[name] + self.tube_inner[name]:
            it.setVisible(visible)

    def _hitbox(self, key, rect):
        item = self.scene_.addRect(rect, QtGui.QPen(QtCore.Qt.PenStyle.NoPen), QtGui.QBrush(QtGui.QColor(0, 0, 0, 1)))
        item.setZValue(10)
        item.setData(0, key)
        self._hit[key] = item

    # ------------------------------------------------------------------ interaction
    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.fitInView(self.scene_.sceneRect(), QtCore.Qt.AspectRatioMode.KeepAspectRatio)

    def mousePressEvent(self, ev):
        for item in self.items(ev.position().toPoint()):
            key = item.data(0)
            if key:
                self.pinned = key
                self.info.setPlainText(self.tooltips.get(key, key))
                return
        self.pinned = None
        super().mousePressEvent(ev)

    # ------------------------------------------------------------------ live update
    def _sample(self, frac: np.ndarray, n: int) -> np.ndarray:
        p = np.clip(np.asarray(frac, dtype=float), 0.0, None)
        tot = p.sum()
        if n <= 0 or tot <= 0:
            return np.zeros(max(n, 0), dtype=int)
        return self.rng.choice(len(p), size=n, p=p / tot)

    @staticmethod
    def _frac(comp: Dict[str, float]) -> np.ndarray:
        return np.array([comp.get(s, 0.0) for s in SPECIES])

    @staticmethod
    def _comp_text(comp: Dict[str, float]) -> str:
        return '  '.join(f"{lbl} {comp.get(s, 0) * 100:.1f}%" for s, lbl in zip(SPECIES, SPECIES_LABELS)
                         if comp.get(s, 0) > 5e-4)

    def update_from(self, snap: dict, dt: float) -> None:
        nodes, br, dev = snap['nodes'], snap['branches'], snap['devices']
        P_yp, P_bel = nodes['y_piece']['P_cmh2o'], nodes['bellows']['P_cmh2o']
        mixer = dev['mixer_flows_lpm']
        F_fgf = self._frac(br['fgf']['composition'])
        F_mix = F_fgf.copy()
        F_mix[4] = 0.0                                      # agent is added by the vaporizer

        flows = {   # signed L/min and composition carried, per drawn branch
            'sup_O2': (mixer['O2'], np.eye(6)[0]), 'sup_N2O': (mixer['N2O'], np.eye(6)[2]),
            'sup_Air': (mixer['Air'], AIR), 'mix': (sum(mixer.values()), F_mix),
            'fgf': (br['fgf']['lpm'], F_fgf), 'flush': (br['flush']['lpm'], np.eye(6)[0]),
        }
        for key in ('driver', 'exp_limb', 'airway', 'spill', 'nprv', 'leak'):
            flows[key] = (br[key]['lpm'], self._frac(br[key]['composition']))

        # --- particles in branches ---
        removal = dev['absorber_removal']
        s_abs = self.paths['driver'].cum[3] / self.paths['driver'].length   # absorber centre on the driver path
        xy, sp = [], []
        total = sum(len(p['s']) for p in self.particles.values())
        for key, path in self.paths.items():
            q, frac = flows[key]
            P = self.particles[key]
            v = abs(q) / LPM_PER_LENGTH * dt * (1.0 if q >= 0 else -1.0)
            if len(P['s']):
                s_old = P['s']
                P['s'] = s_old + v
                if key == 'driver' and removal > 0:          # CO₂ captured by the soda lime
                    crossing = (s_old < s_abs) & (P['s'] >= s_abs) & (P['sp'] == 3)
                    kill = crossing & (self.rng.random(len(s_old)) < removal)
                    P['s'], P['sp'] = P['s'][~kill], P['sp'][~kill]
                keep = (P['s'] >= 0.0) & (P['s'] <= 1.0)
                P['s'], P['sp'] = P['s'][keep], P['sp'][keep]
            P['acc'] += abs(q) * SPAWN_PER_LPM * dt
            n_new = int(P['acc'])
            P['acc'] -= n_new
            n_new = max(0, min(n_new, MAX_PER_BRANCH - len(P['s']), MAX_TOTAL - total))
            if n_new:
                start = 0.0 if q >= 0 else 1.0
                P['s'] = np.concatenate([P['s'], np.full(n_new, start) + self.rng.random(n_new) * v])
                P['sp'] = np.concatenate([P['sp'], self._sample(frac, n_new)])
                total += n_new
            if len(P['s']):
                xy.append(path.at(P['s']))
                sp.append(P['sp'])

        # --- particles inside volumes: jitter + recolour towards current composition ---
        V_bel = nodes['bellows']['V_ml']
        h_bel = float(np.clip(40 + V_bel / 3000.0 * 190, 40, 230))
        self.bellows_height = h_bel
        r_lung = 30.0 + 42.0 * math.sqrt(max(nodes['alveoli']['V_ml'], 0.0) / 1500.0)
        self.lung_radius = r_lung
        boxes = {
            'bellows': lambda u: np.column_stack([132 + u[:, 0] * 118, 560 - u[:, 1] * (h_bel - 4)]),
            'y_piece': lambda u: np.column_stack([832 + u[:, 0] * 16, 396 + u[:, 1] * 128]),
            'alveoli': lambda u: self._lung_points(u, r_lung),
        }
        for key, box in boxes.items():
            vp = self.vol_particles[key]
            vp['u'] = np.clip(vp['u'] + self.rng.normal(0, 0.02, vp['u'].shape), 0, 1)
            k = max(1, len(vp['sp']) // 15)
            idx = self.rng.integers(0, len(vp['sp']), k)
            vp['sp'][idx] = self._sample(self._frac(nodes[key]['composition']), k)
            xy.append(box(vp['u']))
            sp.append(vp['sp'])
        self.layer.set_points(np.vstack(xy), np.concatenate(sp))

        # --- tubes tinted by local pressure ---
        tint = {'driver_bel': P_bel, 'spill': P_bel, 'nprv': P_bel, 'driver_yp': P_yp,
                'exp_limb': P_yp, 'airway': P_yp, 'leak': P_yp, 'fgf': P_yp}
        for name, items in self.tubes.items():
            col = pressure_color(tint[name]) if name in tint else QtGui.QColor(TUBE)
            for it in items:
                it.setPen(self._pen(col, 12))
        self._set_tube_visible('leak', dev['leak'])
        self.leak_text.setVisible(dev['leak'])

        # --- animated parts ---
        for gas, x in (('O2', 190), ('N2O', 230), ('Air', 270)):
            y = 212 - min(mixer[gas], 10.0) / 10.0 * 150
            self.bobbins[gas].setPos(x, y)
        self.guard.setPen(QtGui.QPen(QtGui.QColor('#ffd400' if dev['hypoxic_guard'] else '#555555'), 4))
        self.vap_text.setText(f"SEVO {dev['vaporizer_pct']:.1f} %")
        self.flush_btn.setBrush(QtGui.QBrush(QtGui.QColor('#33dd33' if dev['flush'] else '#224422')))
        exhausted = 1.0 - removal / 0.99
        self.absorber.setBrush(QtGui.QBrush(QtGui.QColor.fromRgbF(0.96 - 0.4 * exhausted, 0.96 - 0.7 * exhausted, 0.96)))
        self.absorber_text.setText(f"Soda lime  η={removal * 100:.1f} %")
        self.valve_lift = {}
        for key, q in (('insp', br['driver']['lpm']), ('exp', br['exp_limb']['lpm'])):
            disc, y = self.valves[key]
            lift = min(1.0, abs(q) / 30.0) * 14.0
            disc.setPos(0, y - 4 - lift)
            self.valve_lift[key] = lift
        self.peep_text.setText(f"PEEP {dev['peep_cmh2o']:.0f}")
        self.spill_lid.setPos(0, -min(1.0, br['spill']['lpm'] / 10.0) * 10)
        self.spill_text.setText(f"spill/APL {dev['spill_crack_cmh2o']:.0f} cmH₂O")
        self.nprv_dot.setBrush(QtGui.QBrush(QtGui.QColor('#55aaff' if br['nprv']['lpm'] > 0.01 else '#203050')))
        mode = dev['drive_mode']
        on = dev['drive_opening'] > 0.5 and mode != 'passive'
        self.drive_text.setText({'flow': 'VENTILATOR\nflow drive', 'pressure': 'VENTILATOR\npressure drive',
                                 'passive': 'VENTILATOR\nOFF (spont.)'}[mode] + ('\npushing ▶' if on else ''))
        self.drive_arrow.setVisible(on)
        top = 565 - h_bel
        self.bellows.setRect(130, top, 122, h_bel)
        for i, f in enumerate(self.bellows_folds):
            yy = top + (i + 1) * h_bel / 7
            f.setLine(130, yy, 252, yy)
        co2 = nodes['alveoli']['composition'].get('CO2', 0.0)
        for item, cx, cy in self.lungs:
            item.setRect(cx - r_lung * 0.8, cy - r_lung * 0.75, r_lung * 1.6, r_lung * 1.5)
            item.setBrush(QtGui.QBrush(QtGui.QColor.fromRgbF(1.0, max(0.2, 0.55 - co2 * 4), 0.6, 0.25)))
        pm = dev['Pmus_cmh2o']
        self.diaphragm.setText(f"▼ diaphragm Pmus {pm:.1f} cmH₂O" if pm > 0.1 else '')

        for key, label in self.flow_labels.items():
            q = flows[key][0]
            label.setText(f"{q:+.1f} L/min" if abs(q) >= 0.05 else '')

        # --- inspector texts ---
        def node_tip(name, title):
            n = nodes[name]
            return (f"{title}\nP = {n['P_cmh2o']:.2f} cmH₂O   V = {n['V_ml']:.0f} mL\n"
                    f"{self._comp_text(n['composition'])}")

        def branch_tip(key, title):
            b = br[key]
            return (f"{title}\nflow = {b['lpm']:+.2f} L/min ({b['n_mol_s'] * 1e3:+.3f} mmol/s)\n"
                    f"carries: {self._comp_text(b['composition'])}\n{b['equation']}")

        tips = {
            'y_piece': node_tip('y_piece', 'Y-piece + tubing (compliant node, 2 mL/cmH₂O)'),
            'bellows': node_tip('bellows', 'Bellows / bag (compliant node)') +
                       f"\ndrive: {mode}, opening u = {dev['drive_opening']:.2f}",
            'alveoli': node_tip('alveoli', 'Lungs: Paw + Pmus = R·V̇ + Pel(V)') + f"\nPmus = {pm:.2f} cmH₂O, phase {dev['patient_phase']}",
            'airway': branch_tip('airway', 'Airway (patient resistance)'),
            'fgf': branch_tip('fgf', 'Fresh gas flow → inspiratory limb'),
            'driver': branch_tip('driver', 'Bellows → soda lime → insp. valve → Y') +
                      f"\nCO₂ captured: {dev['co2_removed_mol_s'] * 1e3:.4f} mmol/s",
            'exp_limb': branch_tip('exp_limb', 'Expiratory limb (check + PEEP valve)'),
            'spill': branch_tip('spill', 'Spill / APL valve → scavenger'),
            'nprv': branch_tip('nprv', 'Negative-pressure relief (room air in)'),
            'leak': branch_tip('leak', 'Leak at the Y-piece'),
            'absorber': f"Soda lime CO₂ absorber\nremoval fraction η = {removal:.4f}\n"
                        f"captures {dev['co2_removed_mol_s'] * 1e3:.4f} mmol/s",
            'insp_valve': f"Inspiratory unidirectional valve\nflow {br['driver']['lpm']:+.2f} L/min",
            'exp_valve': f"Expiratory unidirectional valve\nflow {br['exp_limb']['lpm']:+.2f} L/min\n"
                         f"open: {dev['exp_valve_open']}",
            'peep_valve': f"PEEP valve: {dev['peep_cmh2o']:.1f} cmH₂O (referenced to atmosphere)",
            'vaporizer': f"Sevoflurane vaporizer\nsetpoint {dev['vaporizer_pct']:.1f} vol %\n"
                         f"FGF agent {F_fgf[4] * 100:.2f} %",
            'flush_btn': f"O₂ flush: {'ON (50 L/min O₂)' if dev['flush'] else 'off'}",
        }
        for gas in ('O2', 'N2O', 'Air'):
            tips[f'flowmeter_{gas}'] = (f"{gas} flowmeter: {mixer[gas]:.2f} L/min" +
                                        ("\nhypoxic guard ACTIVE (O₂ raised)" if dev['hypoxic_guard'] and gas == 'O2' else ''))
        for name in ('O₂', 'N₂O', 'Air'):
            tips[f'supply_{name}'] = f"{name} pipeline/cylinder {dev['supply_bar']:.0f} bar\n(reference only — not simulated)"
        self.tooltips = tips
        for key, item in self._hit.items():
            item.setToolTip(tips.get(key, key))
        if self.pinned in tips:
            self.info.setPlainText(tips[self.pinned])

    @staticmethod
    def _lung_points(u: np.ndarray, r: float) -> np.ndarray:
        half = len(u) // 2
        ang = u[:, 0] * 2 * np.pi
        rad = np.sqrt(u[:, 1]) * r * 0.7
        cy = np.where(np.arange(len(u)) < half, 395.0, 525.0)
        return np.column_stack([1045.0 + rad * np.cos(ang) * 1.1, cy + rad * np.sin(ang)])

    def particle_count(self) -> int:
        return sum(len(p['s']) for p in self.particles.values())
