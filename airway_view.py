"""
airway_view.py
==============
"Twin" tab: the lung digital twin in 3D.

* Without an X-ray: population tree (generations 0–11 drawn, 12–23 lumped into
  acinus markers) coloured by the twin's inferred tone / resistance.
* Breathing: every segment stretches by its own generation's factor (airway_tree.airway_scale)
  at the tissue stretch λ computed from MEASURED volume (C·PEEP + inspired volume); the acinus
  markers (gens 12–23, β = 1) grow with λ.  Real tidal motion is a few per cent; ×3 is optional.
* With a doctor-confirmed chest X-ray: the patient's own volume-filling tree,
  drawn in front of the radiograph, coloured by regional strain or X-ray involvement.

Everything per generation / region is INFERRED; the side panel separates measured,
inferred and (development only) the hidden simulator truth.
"""
from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from airway_tree import TONE_WEIGHT, AirwayTree, airway_scale, lung_stretch
from patient_lung import ZONES
from ct_ingest import LOBE_CLASSES, list_saved_ct_cases

DRAW_GEN = 11
CALIBRE_MODE = "Calibre change vs FRC (model, live)"
POP_MODES = ("Resistance share (inferred)", "Narrowing (inferred tone)", "Agent MAC (measured)", CALIBRE_MODE)
PATIENT_MODES = ("Ventilation per unit lung (inferred)", "X-ray involvement (doctor-confirmed)",
                 "Agent MAC (measured)", CALIBRE_MODE)
CALIBRE_TOP = 0.10                     # +10 % diameter = top of the colour scale
EXAGGERATION = 3.0
CT_LOBE_COLORS = ((0.95, 0.25, 0.22, 0.62), (1.0, 0.62, 0.15, 0.62),
                  (0.85, 0.85, 0.18, 0.62), (0.22, 0.55, 0.98, 0.62),
                  (0.45, 0.72, 1.0, 0.62))
WIDTHS = ((0, 3, 7.0), (4, 7, 3.0), (8, 99, 1.0))     # (gen from, gen to, line width px)


def _fmt(v, d=2):
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"


class ReviewDialog(QtWidgets.QDialog):
    """The doctor reviews masks + AI suggestions and confirms the zone involvement (human in the loop)."""

    def __init__(self, case, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Chest X-ray review: confirm before the twin uses it")
        self.case = case
        lay = QtWidgets.QHBoxLayout(self)
        img = np.clip(case.image512 / max(case.image512.max(), 1e-9), 0, 1)
        rgb = np.repeat((img * 255).astype(np.uint8)[..., None], 3, axis=2)
        for key, col in (('right', (255, 60, 60)), ('left', (60, 120, 255)), ('trachea', (60, 220, 60))):
            m = case.masks[key]
            edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
            rgb[edge] = col
        self._rgb = np.ascontiguousarray(rgb)
        qimg = QtGui.QImage(self._rgb.data, 512, 512, 3 * 512, QtGui.QImage.Format.Format_RGB888)
        pic = QtWidgets.QLabel()
        pic.setPixmap(QtGui.QPixmap.fromImage(qimg))
        lay.addWidget(pic)

        side = QtWidgets.QVBoxLayout()
        lay.addLayout(side)
        top = sorted(case.findings.items(), key=lambda kv: -kv[1])[:6]
        side.addWidget(QtWidgets.QLabel(
            "<b>AI findings</b> (image-level, TorchXRayVision; calibrated score,<br>"
            "0.5 = model operating threshold, not a probability of disease):<br>"
            + "<br>".join(f"{k}: {v:.2f}" for k, v in top)
            + f"<br><br><i>{case.scale_source}</i><br>Red = right lung, blue = left, green = trachea."))
        side.addWidget(QtWidgets.QLabel("<b>Non-aerated fraction per zone</b><br>(AI suggestion, edit as needed)"))
        form = QtWidgets.QFormLayout()
        self.spins = {}
        for z in ZONES:
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(0.0, 1.0)
            s.setSingleStep(0.05)
            s.setValue(case.zones_suggested.get(z, 0.0))
            self.spins[z] = s
            form.addRow(z.replace('_', ' '), s)
        side.addLayout(form)
        self.doctor = QtWidgets.QLineEdit()
        self.doctor.setPlaceholderText("Reviewing physician (required)")
        side.addWidget(self.doctor)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                        | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        ok = bb.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        ok.setText("Confirm")
        ok.setEnabled(False)
        self.doctor.textChanged.connect(lambda t: ok.setEnabled(bool(t.strip())))
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        side.addWidget(bb)

    def confirmed_case(self):
        self.case.zones_confirmed = {z: s.value() for z, s in self.spins.items()}
        self.case.confirmed_by = self.doctor.text().strip()
        return self.case


class CTReviewDialog(QtWidgets.QDialog):
    """Three-plane mask review and 3D fit preview; confirmation is required to use it."""

    def __init__(self, case, parent=None) -> None:
        super().__init__(parent)
        self.case = case
        self.setWindowTitle("CT lung segmentation review")
        self.resize(1120, 760)
        layout = QtWidgets.QHBoxLayout(self)
        previews = QtWidgets.QVBoxLayout()
        layout.addLayout(previews, stretch=2)
        plane_row = QtWidgets.QHBoxLayout()
        previews.addLayout(plane_row)
        self._images = []
        for title, image, masks in self._review_planes(case):
            row = QtWidgets.QVBoxLayout()
            row.addWidget(QtWidgets.QLabel(title))
            label = QtWidgets.QLabel()
            label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
            label.setMinimumSize(300, 210)
            label.setPixmap(self._pixmap(image, masks).scaled(
                360, 280, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
                QtCore.Qt.TransformationMode.SmoothTransformation))
            row.addWidget(label)
            plane_row.addLayout(row)
            self._images.append(label)

        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor('k')
        self.view.setMinimumWidth(450)
        self.view.setMinimumHeight(300)
        previews.addWidget(self.view, stretch=1)
        for i, (vertices, faces) in enumerate(case.geometry.meshes):
            if len(vertices) and len(faces):
                md = gl.MeshData(vertexes=vertices * 100.0, faces=faces)
                item = gl.GLMeshItem(meshdata=md, smooth=False, drawEdges=False,
                                     color=CT_LOBE_COLORS[i], shader='balloon', glOptions='translucent')
                self.view.addItem(item)
        segs = np.stack([case.geometry.start, case.geometry.end], axis=1) * 100.0
        keep = case.geometry.gen <= 10
        self.view.addItem(gl.GLLinePlotItem(pos=segs[keep].reshape(-1, 3), mode='lines',
                                           width=2, color=(0.9, 0.95, 1.0, 0.9), antialias=True))
        extent = np.ptp(case.geometry.points, axis=0).max() * 100.0
        self.view.setCameraPosition(distance=max(25.0, float(extent) * 1.7), elevation=12, azimuth=-90)

        side = QtWidgets.QVBoxLayout()
        layout.addLayout(side, stretch=1)
        side.addWidget(QtWidgets.QLabel(
            "<b>Automatic CT segmentation</b><br>Review the lobe overlays and 3D fit. "
            "The masks are not editable in this version. Confirm only if the segmentation is acceptable."))
        side.addWidget(QtWidgets.QLabel(
            f"Volume: {case.lung_volume_l:.2f} L<br>Voxel spacing: "
            f"{case.spacing_mm[0]:.2f} × {case.spacing_mm[1]:.2f} × {case.spacing_mm[2]:.2f} mm<br>"
            f"Series: {case.series_description}"))
        self.doctor = QtWidgets.QLineEdit()
        self.doctor.setPlaceholderText("Reviewing physician (required)")
        side.addWidget(self.doctor)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Ok
                                              | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        accept = buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok)
        accept.setText("Confirm CT fit")
        accept.setEnabled(False)
        self.doctor.textChanged.connect(lambda text: accept.setEnabled(bool(text.strip())))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        side.addWidget(buttons)
        side.addStretch()

    @staticmethod
    def _review_planes(case):
        volume, lobes = case.volume_hu, [case.lobes[k] for k in LOBE_CLASSES]
        union = case.lung_mask
        x_active = np.flatnonzero(union.any(axis=(1, 2)))
        y_active = np.flatnonzero(union.any(axis=(0, 2)))
        z_active = np.flatnonzero(union.any(axis=(0, 1)))
        x = int(x_active[len(x_active) // 2])
        y, z = int(y_active[len(y_active) // 2]), int(z_active[len(z_active) // 2])
        return (
            ("Axial", volume[:, :, z], [m[:, :, z] for m in lobes]),
            ("Coronal", volume[:, y, :], [m[:, y, :] for m in lobes]),
            ("Sagittal", volume[x, :, :], [m[x, :, :] for m in lobes]),
        )

    @staticmethod
    def _pixmap(image, masks):
        gray = np.clip((np.asarray(image, float) + 1000.0) * (255.0 / 1400.0), 0, 255).astype(np.uint8)
        rgb = np.repeat(gray[..., None], 3, axis=-1)
        for mask, color in zip(masks, CT_LOBE_COLORS):
            m = np.asarray(mask, bool)
            c = (np.asarray(color[:3]) * 255).astype(float)
            rgb[m] = (0.50 * rgb[m] + 0.50 * c).astype(np.uint8)
        rgb = np.ascontiguousarray(np.rot90(rgb))
        h, w = rgb.shape[:2]
        qimg = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888).copy()
        return QtGui.QPixmap.fromImage(qimg)

    def confirmed_case(self):
        self.case.confirmed_by = self.doctor.text().strip()
        return self.case


class Worker(QtCore.QThread):
    """Runs fn(progress) off the UI thread; emits its result or the error message."""
    completed = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn = fn

    def run(self):
        try:
            self.completed.emit(self.fn(self.progress.emit))
        except Exception as exc:          # missing optional deps, unreadable file, bad segmentation, …
            self.failed.emit(str(exc))


def _xray_job(path: str):
    def job(report):
        from cxr_ingest import analyse, load_cxr
        report("Analysing X-ray…")
        return analyse(*load_cxr(path))
    return job


def _ct_job(path: str, series_uid: str = '', saved_case: bool = False):
    def job(report):
        if saved_case:
            from ct_ingest import load_ct_case
            report("Loading saved CT…")
            case = load_ct_case(path)
        else:
            from ct_ingest import analyse_ct
            case = analyse_ct(path, series_uid or None, report)
        from patient_ct import PatientCTLungModel
        case.geometry = PatientCTLungModel(case)
        case.lung_mask                    # warm the cached union here, not in the review dialog
        return case
    return job


class TwinPage(QtWidgets.QWidget):
    enable_requested = QtCore.pyqtSignal(dict)      # demographics, hidden tone, optional confirmed case

    def __init__(self, data_dir: str = 'twin_data') -> None:
        super().__init__()
        self.data_dir = data_dir
        self.case = None
        self.ct_case = None
        self.worker = None
        self.ct_model = None
        self.cmap = pg.colormap.get('viridis')
        lay = QtWidgets.QHBoxLayout(self)
        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor('k')
        lay.addWidget(self.view, stretch=3)

        side = QtWidgets.QVBoxLayout()
        lay.addLayout(side, stretch=1)
        form = QtWidgets.QFormLayout()
        self.height = self._spin(140, 210, 175, " cm")
        self.weight = self._spin(30, 200, 70, " kg")
        self.age = self._spin(18, 100, 40, " y")
        self.sex = QtWidgets.QComboBox()
        self.sex.addItems(["M", "F"])
        self.tone0 = self._spin(0.0, 0.8, 0.1, "", step=0.05, decimals=2)
        for name, w in (("Height", self.height), ("Weight", self.weight), ("Age", self.age),
                        ("Sex", self.sex), ("Hidden tone (sim)", self.tone0)):
            form.addRow(name, w)
        side.addLayout(form)
        self.upload_btn = QtWidgets.QPushButton("Upload chest X-ray…")
        self.upload_btn.clicked.connect(self._upload)
        side.addWidget(self.upload_btn)
        self.ct_upload_btn = QtWidgets.QPushButton("Upload CT (NIfTI / DICOM ZIP)…")
        self.ct_upload_btn.clicked.connect(self._upload_ct)
        side.addWidget(self.ct_upload_btn)
        saved_row = QtWidgets.QHBoxLayout()
        self.saved_ct = QtWidgets.QComboBox()
        self.saved_ct.setMinimumContentsLength(14)
        saved_row.addWidget(self.saved_ct, stretch=1)
        self.load_ct_btn = QtWidgets.QPushButton("Load saved CT")
        self.load_ct_btn.clicked.connect(self._load_saved_ct)
        saved_row.addWidget(self.load_ct_btn)
        side.addLayout(saved_row)
        self.ct_status = QtWidgets.QLabel("CT not connected.")
        self.ct_status.setWordWrap(True)
        side.addWidget(self.ct_status)
        self.case_lbl = QtWidgets.QLabel("No X-ray: population airway tree.")
        self.case_lbl.setWordWrap(True)
        side.addWidget(self.case_lbl)
        self.enable_btn = QtWidgets.QPushButton("Connect twin patient")
        self.enable_btn.clicked.connect(self._emit_enable)
        side.addWidget(self.enable_btn)
        self.motion = QtWidgets.QCheckBox("Exaggerated breathing motion ×3")
        self.motion.setChecked(True)
        self.motion.setEnabled(False)
        side.addWidget(self.motion)
        self.mode = QtWidgets.QComboBox()
        side.addWidget(self.mode)
        self.info = QtWidgets.QLabel("Twin not connected.")
        self.info.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.info.setWordWrap(True)
        self.info.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        side.addWidget(self.info, stretch=1)

        self.items = []
        self._refresh_saved_ct()
        self.set_population_tree(AirwayTree())

    @staticmethod
    def _spin(lo, hi, val, suffix, step=1.0, decimals=0):
        s = QtWidgets.QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setValue(val)
        s.setSingleStep(step)
        s.setDecimals(decimals)
        s.setSuffix(suffix)
        return s

    # ---------------------------------------------------------------- X-ray connector
    def _upload(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Chest X-ray (PA)", "", "Images (*.dcm *.dicom *.png *.jpg *.jpeg);;All files (*)")
        if not path:
            return
        self._start_worker(_xray_job(path), lambda case: self._on_xray_ready(case, path),
                           self.case_lbl, "X-ray analysis failed")

    def _on_xray_ready(self, case, path: str) -> None:
        dlg = ReviewDialog(case, self)
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        from cxr_ingest import save_case
        self.case = dlg.confirmed_case()
        self.ct_case = None
        d = save_case(self.case, self.data_dir, path)
        self.case_lbl.setText(f"X-ray confirmed by {self.case.confirmed_by}; stored in {d}. "
                              "Press Connect to build the patient lung.")

    def _upload_ct(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "CT volume or zipped DICOM series", "",
            "CT volumes (*.nii *.nii.gz *.zip);;NIfTI (*.nii *.nii.gz);;DICOM series ZIP (*.zip)")
        if not path:
            return
        series_uid = ''
        if path.lower().endswith('.zip'):
            try:
                from ct_ingest import inspect_dicom_zip
                series = inspect_dicom_zip(path)
            except Exception as exc:
                QtWidgets.QMessageBox.warning(self, "CT series inspection failed", str(exc))
                return
            if not series:
                QtWidgets.QMessageBox.warning(self, "No CT series", "The ZIP contains no readable CT image series.")
                return
            if len(series) == 1:
                series_uid = series[0]['uid']
            else:
                labels = [f"{s['description'] or 'Unnamed series'} — {s['slices']} slices, "
                          f"{s['rows']}×{s['columns']} ({s['uid'][-8:]})" for s in series]
                label, ok = QtWidgets.QInputDialog.getItem(
                    self, "Select CT series", "Choose the chest CT series:", labels, 0, False)
                if not ok:
                    return
                series_uid = series[labels.index(label)]['uid']
        self._start_worker(_ct_job(path, series_uid), self._on_ct_ready, self.ct_status, "CT processing failed")

    def _load_saved_ct(self) -> None:
        path = self.saved_ct.currentData()
        if path:
            self._start_worker(_ct_job(path, saved_case=True), self._on_ct_ready, self.ct_status,
                               "CT processing failed")

    def _refresh_saved_ct(self, selected: str = '') -> None:
        self.saved_ct.clear()
        try:
            paths = list_saved_ct_cases(self.data_dir)
        except OSError:
            paths = []
        for path in paths:
            try:
                import json
                meta = json.loads((path / 'profile.json').read_text())
                label = f"{meta.get('source_name', path.name)} [{meta.get('case_id', '')}]"
            except Exception:
                label = path.name
            self.saved_ct.addItem(label, str(path))
        if selected:
            idx = self.saved_ct.findData(selected)
            if idx >= 0:
                self.saved_ct.setCurrentIndex(idx)
        self.load_ct_btn.setEnabled(self.saved_ct.count() > 0)

    def _set_busy(self, busy: bool) -> None:
        self.upload_btn.setEnabled(not busy)
        self.ct_upload_btn.setEnabled(not busy)
        self.load_ct_btn.setEnabled(not busy and self.saved_ct.count() > 0)

    def _start_worker(self, job, on_done, status: QtWidgets.QLabel, fail_title: str) -> None:
        """One background job at a time (X-ray or CT); the simulation keeps running meanwhile."""
        self._set_busy(True)
        old = status.text()
        status.setText("Preparing…")
        self.worker = w = Worker(job, self)
        w.progress.connect(status.setText)

        def done(result):
            self._set_busy(False)
            status.setText(old)
            on_done(result)

        def failed(message):
            self._set_busy(False)
            status.setText(old)
            QtWidgets.QMessageBox.warning(self, fail_title, message)

        w.completed.connect(done)
        w.failed.connect(failed)
        w.finished.connect(lambda: setattr(self, 'worker', None) if self.worker is w else None)
        w.start()

    def _on_ct_ready(self, case) -> None:
        self._refresh_saved_ct()
        dlg = CTReviewDialog(case, self)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            from ct_ingest import save_ct_case
            self.ct_case = dlg.confirmed_case()
            self.case = None
            stored = save_ct_case(self.ct_case, self.data_dir)
            originals = list(stored.glob('original.*'))
            self.ct_case.source_path = str(originals[0]) if originals else None
            self.ct_status.setText(
                f"CT fit confirmed by {self.ct_case.confirmed_by}; saved to {stored}. "
                "Click Connect twin patient to use it.")
            self._refresh_saved_ct(str(stored))
        else:
            self.ct_status.setText("CT review cancelled; current twin unchanged.")

    def _emit_enable(self) -> None:
        self.enable_requested.emit({'height_cm': self.height.value(), 'weight_kg': self.weight.value(),
                                    'age': self.age.value(), 'sex': self.sex.currentText(),
                                    'tone0': self.tone0.value(), 'case': self.case,
                                    'ct_case': self.ct_case})

    # ---------------------------------------------------------------- geometry
    def _set_kinematics(self, segs_cm, gens, parent, seg_region, acinus_seg, acinus_size) -> None:
        """Rest (FRC) tree for per-generation inflation. parent[i] < i; gen = depth from the trachea."""
        self._vec = segs_cm[:, 1] - segs_cm[:, 0]
        self._root = segs_cm[0, 0].copy()
        self._parent, self._seg_region = parent, seg_region
        self._levels = [np.flatnonzero(gens == g) for g in range(1, int(gens.max()) + 1)]
        self._acinus_seg, self._acinus_size = acinus_seg, acinus_size
        self._sD = np.ones(len(gens))                # live diameter factor per segment (colour mode)
        self._sD_acinus = np.ones(len(acinus_seg))
        self._lam_key = None
        self.motion.setEnabled(True)

    def _inflated(self, sL: np.ndarray) -> np.ndarray:
        """Segment end points when each segment's length is scaled by sL (parents first)."""
        start, end = np.empty_like(self._vec), np.empty_like(self._vec)
        start[0], end[0] = self._root, self._root + self._vec[0] * sL[0]
        for idx in self._levels:
            start[idx] = end[self._parent[idx]]
            end[idx] = start[idx] + self._vec[idx] * sL[idx, None]
        return np.stack([start, end], axis=1)

    def _add_segments(self, segs_cm: np.ndarray, gens: np.ndarray) -> None:
        self.lines = []
        for g0, g1, w in WIDTHS:
            sel = (gens >= g0) & (gens <= g1)
            it = gl.GLLinePlotItem(pos=segs_cm[sel].reshape(-1, 3), mode='lines', width=w, antialias=True)
            it.sel = sel
            self.view.addItem(it)
            self.items.append(it)
            self.lines.append(it)

    def set_population_tree(self, tree: AirwayTree) -> None:
        self._clear()
        self.patient, self.tree = None, tree
        self.ct_model = None
        self.term_gens = None
        self.mode.clear()
        self.mode.addItems(POP_MODES)
        segs, self.gens, parent = tree.geometry(DRAW_GEN)
        segs = segs * 100.0
        segs -= segs.reshape(-1, 3).mean(axis=0)
        self._add_segments(segs, self.gens)
        ends = np.flatnonzero(self.gens == DRAW_GEN)
        self.acini = gl.GLScatterPlotItem(pos=segs[ends, 1], size=4.0)
        self.view.addItem(self.acini)
        self.items.append(self.acini)
        self._set_kinematics(segs, self.gens, parent, np.full(len(self.gens), -1), ends, 4.0)
        self.view.setCameraPosition(distance=40, elevation=10, azimuth=0)
        self.update_from(None, None)

    def set_patient_tree(self, lung, case) -> None:
        """The patient's tree (origin at the carina, cm) in front of the radiograph."""
        self._clear()
        self.patient = lung
        self.ct_model = None
        self.term_gens = None
        self.mode.clear()
        self.mode.addItems(PATIENT_MODES)
        segs = np.stack([lung.start, lung.end], axis=1) * 100.0
        self.gens, self.seg_region = lung.gen, lung.region
        self._add_segments(segs, self.gens)
        terms = np.flatnonzero(lung.terminal_point >= 0)
        self.term_region = lung.region[terms]
        self.acini = gl.GLScatterPlotItem(pos=segs[terms, 1], size=2.0)
        self.view.addItem(self.acini)
        self.items.append(self.acini)
        self._set_kinematics(segs, self.gens, lung.parent, lung.region, terms, 2.0)
        img = np.clip(case.image512 / max(case.image512.max(), 1e-9), 0, 1)
        rgba = np.zeros((512, 512, 4), dtype=np.ubyte)
        rgba[..., :3] = (img[..., None] * 200).astype(np.ubyte)
        rgba[..., 3] = 110
        # GLImageItem draws data[x, y] in its x–y plane: transpose to (col, row), flip rows so +z is up
        plane = gl.GLImageItem(np.ascontiguousarray(rgba.transpose(1, 0, 2)[:, ::-1]))
        k = lung.s * 100.0                                   # cm per pixel
        plane.scale(k, k, 1)
        plane.rotate(90, 1, 0, 0)                            # x–y plane → x–z (coronal) plane
        plane.translate(-lung.cx * k, 0.0, -(511 - lung.cz) * k)   # mid-coronal plane: no perspective mismatch
        self.view.addItem(plane)
        self.items.append(plane)
        self.view.setCameraPosition(pos=pg.Vector(0, 0, -8), distance=32, elevation=0, azimuth=-90)
        self.update_from(None, None)

    def set_ct_tree(self, model, tree: AirwayTree) -> None:
        """Show reviewed CT lobe surfaces with the volume-filling fitted airway tree."""
        self._clear()
        self.patient, self.ct_model, self.tree = None, model, tree
        self.mode.clear()
        self.mode.addItems(POP_MODES)
        self._ct_meshes = []
        for i, (vertices, faces) in enumerate(model.meshes):
            if len(vertices) and len(faces):
                mesh = gl.MeshData(vertexes=vertices * 100.0, faces=faces)
                item = gl.GLMeshItem(meshdata=mesh, smooth=False, drawEdges=False,
                                     color=CT_LOBE_COLORS[i], shader='balloon', glOptions='translucent')
                self.view.addItem(item)
                self.items.append(item)
                self._ct_meshes.append(item)
        segs = np.stack([model.start, model.end], axis=1) * 100.0
        self.gens = model.gen
        self._add_segments(segs, self.gens)
        terminal_branches = model.term_branches
        stride = max(1, len(terminal_branches) // 600)
        ends = terminal_branches[::stride]
        self.term_gens = model.gen[ends]
        self.acini = gl.GLScatterPlotItem(pos=segs[ends, 1], size=2.0)
        self.view.addItem(self.acini)
        self.items.append(self.acini)
        self._set_kinematics(segs, self.gens, model.parent, np.full(len(self.gens), -1), ends, 2.0)
        extent = np.ptp(model.points, axis=0).max() * 100.0
        self.view.setCameraPosition(distance=max(25.0, float(extent) * 1.7), elevation=12, azimuth=-90)
        self.update_from(None, None)

    def _clear(self) -> None:
        for it in self.items:
            self.view.removeItem(it)
        self.items = []
        self._color_key = None

    def update_breathing(self, inspired_volume_ml: float, twin) -> None:
        """Per-generation inflation from MEASURED volume (twin: C·PEEP + inspired), never plant state."""
        if twin is None or not hasattr(twin, 'K1'):         # no breath fitted yet: stay at FRC
            return
        X = EXAGGERATION if self.motion.isChecked() else 1.0
        lam = twin.stretch(inspired_volume_ml)              # whole-lung tissue stretch
        if self.patient is not None:                        # X-ray: each region inflates with its own volume
            V = twin.peep / twin.E + max(float(inspired_volume_ml), 0.0) * 1e-6
            lam_k = lung_stretch(self.patient.frc_k, V * twin.mech.w)
            lam_seg = np.append(lam_k, lam)[self._seg_region]      # region −1 (central) → whole lung
            lam_acinus = lam_k[self.term_region]
        else:
            lam_seg = np.full(len(self.gens), lam)
            lam_acinus = np.full(len(self._acinus_seg), lam)
        key = (round(float(np.mean(lam_seg)), 5), X)
        if key == self._lam_key:
            return
        self._lam_key = key
        sL, self._sD = airway_scale(lam_seg, self.gens)
        self._sD_acinus = lam_acinus                         # acinar airways and alveoli: β = 1
        segs = self._inflated(1.0 + X * (sL - 1.0))
        for it in self.lines:
            it.setData(pos=segs[it.sel].reshape(-1, 3))
        self.acini.setData(pos=segs[self._acinus_seg, 1], size=self._acinus_size * (1.0 + X * (lam_acinus - 1.0)))
        for it in getattr(self, '_ct_meshes', []) if self.ct_model is not None else []:
            s = 1.0 + X * (lam - 1.0)                        # lobe surfaces move with the tissue about the carina
            it.resetTransform()
            it.scale(s, s, s)
        if self.mode.currentText() == CALIBRE_MODE:
            self._color_key = None                           # live colours follow the breath

    # ---------------------------------------------------------------- colours + panel
    def _rgba(self, x):
        return self.cmap.map(np.clip(np.asarray(x, float), 0, 1), mode='float')

    def update_from(self, twin, truth) -> None:
        est = twin.est if twin is not None else {}
        inf, meas = est.get('inferred', {}), est.get('measured', {})
        mode = self.mode.currentIndex()
        last = getattr(self, '_color_key', None)       # holds the dict, so identity can't be recycled
        if last is not None and last[0] is est and last[1] == mode:
            return
        self._color_key = (est, mode)
        if self.mode.currentText() == CALIBRE_MODE:
            seg_val, acin_val = (self._sD - 1.0) / CALIBRE_TOP, (self._sD_acinus - 1.0) / CALIBRE_TOP
        elif self.patient is None:
            tone = inf.get('airway_tone', 0.0)
            d = self.tree.diameters(tone)
            if mode == 0:
                share = twin.generation_share() if est else np.zeros(len(d))
                per_gen = share / max(share.max(), 1e-12)
            elif mode == 1:
                per_gen = tone * TONE_WEIGHT / 0.6
            else:
                per_gen = np.full(len(d), meas.get('MAC', 0.0) / 1.5)
            seg_val = per_gen[np.minimum(self.gens, len(per_gen) - 1)]
            acin_val = per_gen[np.minimum(self.term_gens, len(per_gen) - 1)] if self.term_gens is not None else (
                per_gen[DRAW_GEN + 1:].mean() if mode != 2 else per_gen[0])
        else:
            lung = self.patient
            if mode == 0:
                per_region = np.asarray(inf.get('ventilation_index_k', np.ones(lung.K))) / 1.5   # 1.5 = top of scale
            elif mode == 1:
                per_region = lung.region_involvement
            else:
                per_region = np.full(lung.K, meas.get('MAC', 0.0) / 1.5)
            per_region = np.append(per_region, 0.0)               # index −1 → central airways
            seg_val, acin_val = per_region[self.seg_region], per_region[self.term_region]
        cols = self._rgba(seg_val)
        for it in self.lines:
            it.setData(color=np.repeat(cols[it.sel], 2, axis=0))
        self.acini.setData(color=self._rgba(acin_val) if np.ndim(acin_val) else tuple(self._rgba(acin_val)))
        if est and est is not getattr(self, '_shown_est', None):   # panel text only once per breath
            self._shown_est = est
            self.info.setText(self._panel(est, twin, truth))

    @staticmethod
    def _panel(est, twin, truth) -> str:
        meas, inf = est['measured'], est['inferred']
        rows = [("<b>Measured</b> (fit per breath)", None),
                ("R (K1)", f"{_fmt(meas['K1_cmh2o_s_l'])} cmH₂O·s/L"),
                ("C", f"{_fmt(meas['C_ml_cmh2o'], 1)} mL/cmH₂O"),
                ("Fet agent", f"{_fmt(meas['Fet_agent_pct'])} % ({_fmt(meas['MAC'])} MAC)"),
                ("Patient effort", "yes: fit skipped" if meas['effort_detected'] else "no")]
        if 'driving_pressure_cmh2o' in meas:
            rows += [("Driving pressure", f"{_fmt(meas['driving_pressure_cmh2o'], 1)} cmH₂O"),
                     ("VT", f"{_fmt(meas['vt_ml_per_kg_pbw'], 1)} mL/kg PBW")]
        rows += [("<b>Inferred</b> (anatomy prior + model)", None),
                 ("Airway tone", _fmt(inf['airway_tone'])),
                 ("Cardiac output ×", _fmt(inf['co_scale']))]
        if 'ventilation_index_k' in inf:
            v = np.asarray(inf['ventilation_index_k'])
            rows += [("FRC (supine, GA)", f"{_fmt(inf['frc_anaesthetised_l'])} L"),
                     ("Aerated FRC", f"{_fmt(inf['aerated_frc_l'])} L"),
                     ("Ventilation index min–max", f"{_fmt(float(v.min()))}–{_fmt(float(v.max()))}")]
        if 'strain_global' in inf:
            rows += [("Strain (VT / EELV)", _fmt(inf['strain_global'])),
                     ("Max VT (limits)", f"{_fmt(inf['vt_max_ml'], 0)} mL")]
        if hasattr(twin, 'K1'):
            lam_ei = twin.stretch(twin.vt * 1e6)
            _, sD = airway_scale(lam_ei, np.array([0, 3, 8, 12, 20]))
            r = lambda V: float(twin.mech.resistive_dp(1e-4, V)) / 1e-4
            V_ee = twin.peep / twin.E
            rows += [("<b>Inflation at end-inspiration</b> (model)", None),
                     ("Tissue stretch λ", f"{_fmt(lam_ei, 3)} (FRC = 1)"),
                     ("Calibre gen 0/3/8/12/20", " / ".join(f"+{(x - 1) * 100:.1f}%" for x in sD)),
                     ("R end-insp vs end-exp", f"{(r(V_ee + twin.vt) / r(V_ee) - 1) * 100:+.1f} %")]
        rows += [("<b>Prediction</b>", None),
                 ("Time to 1 MAC", (lambda t: "not within 30 min" if t is None else f"{t / 60:.1f} min")(
                     twin.predict_time_to_mac(1.0)))]
        if truth is not None:
            rows += [("<b>Hidden truth</b> (simulator only)", None),
                     ("R (effective)", _fmt(truth.R_cmh2o_s_l)), ("Tone", _fmt(truth.tone))]
        html = "<table>" + "".join(
            f"<tr><td colspan=2>{k}</td></tr>" if v is None else f"<tr><td>{k}</td><td>{v}</td></tr>"
            for k, v in rows) + "</table>"
        for a in est.get('alerts', []):
            html += f"<p style='color:#ff5555'><b>⚠ {a}</b> (advisory)</p>"
        return html
