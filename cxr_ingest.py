"""
cxr_ingest.py
=============
Chest X-ray connector + AI process (after the Lung-DT architecture, Avanzato et al.,
Sensors 2024;24:958), extended to extract ANATOMY as well as findings.

    load_cxr(path) ──► analyse(img) ──► Case (masks + findings + 6-zone suggestion)
        ──► doctor confirms / edits the zones ──► save_case() ──► Case.lung_image() → patient_lung

Models: TorchXRayVision (Cohen et al.; code Apache-2.0, weights research use).
  PSPNet (ChestX-Det, 14 structures) → Left Lung, Right Lung, Weasand (trachea)
  DenseNet densenet121-res224-all (18 findings) + input-gradient saliency for coarse localisation.
Image-level classifiers localise poorly (and can learn dataset shortcuts, DeGrave 2021), so the
zone involvement is only a SUGGESTION: nothing reaches the twin until a doctor confirms it.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from patient_lung import ZONES, LungImage

SEG_SIZE, CLS_SIZE = 512, 224
# Findings that remove aeration (volume no longer ventilated)
AERATION_FINDINGS = ('Consolidation', 'Atelectasis', 'Effusion', 'Pneumothorax', 'Edema',
                     'Lung Opacity', 'Infiltration', 'Pneumonia')
# densenet121-res224-all ships op_threshs, so torchxrayvision returns sigmoid+op_norm scores in [0, 1]
# where 0.5 is each finding's operating threshold (calibrated cut-off, not a disease probability).
SALIENCY_MIN_P = 0.5
# ponytail: PA magnification for 180 cm SID when the DICOM has no magnification factor; calibration knob
DEFAULT_PA_MAGNIFICATION = 1.08


def load_cxr(path: str):
    """(image H×W float 0–255, mm/px or None, description of where the scale came from)."""
    path = Path(path)
    import pydicom
    if path.suffix.lower() in ('.dcm', '.dicom') or pydicom.misc.is_dicom(path):
        ds = pydicom.dcmread(path)
        a = ds.pixel_array.astype(float)
        if getattr(ds, 'PhotometricInterpretation', '') == 'MONOCHROME1':
            a = a.max() - a
        lo, hi = np.percentile(a, [0.5, 99.5])
        img = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255.0
        if 'PixelSpacing' in ds and str(getattr(ds, 'PixelSpacingCalibrationType', '')).upper() == 'GEOMETRY':
            return img, float(ds.PixelSpacing[0]), 'DICOM PixelSpacing (magnification-corrected)'
        if 'ImagerPixelSpacing' in ds:
            mag = float(getattr(ds, 'EstimatedRadiographicMagnificationFactor', 0) or 0)
            if mag > 0:
                return img, float(ds.ImagerPixelSpacing[0]) / mag, 'DICOM ImagerPixelSpacing / magnification'
            return (img, float(ds.ImagerPixelSpacing[0]) / DEFAULT_PA_MAGNIFICATION,
                    f'DICOM ImagerPixelSpacing / assumed {DEFAULT_PA_MAGNIFICATION}')
        if 'PixelSpacing' in ds:
            return img, float(ds.PixelSpacing[0]), 'DICOM PixelSpacing (calibration unknown)'
        return img, None, 'DICOM without spacing: size from height equations'
    from skimage import io
    a = io.imread(path, as_gray=True).astype(float)
    img = a * 255.0 if a.max() <= 1.0 else a
    return img, None, 'PNG/JPEG has no physical scale: size from height equations'


@dataclass
class Case:
    """One uploaded X-ray and everything derived from it (stored as profile.json + masks.npz)."""
    image_sha256: str
    scale_source: str
    mm_per_px: Optional[float]                 # at SEG_SIZE resolution
    findings: Dict[str, float]
    zones_suggested: Dict[str, float]
    zones_confirmed: Optional[Dict[str, float]] = None
    confirmed_by: str = ''
    models: Dict[str, str] = field(default_factory=dict)
    masks: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    image512: Optional[np.ndarray] = field(default=None, repr=False)

    def lung_image(self) -> LungImage:
        if self.zones_confirmed is None:
            raise ValueError("zones not confirmed by a doctor")
        m = self.masks
        return LungImage(m['right'], m['left'], m['trachea'], self.mm_per_px, dict(self.zones_confirmed))


def _zone_masks(right: np.ndarray, left: np.ndarray) -> Dict[str, np.ndarray]:
    """Upper / mid / lower thirds of each lung by its own vertical extent."""
    out = {}
    for name, m in (('R', right), ('L', left)):
        rows = np.flatnonzero(m.any(axis=1))
        edges = np.linspace(rows[0], rows[-1] + 1, 4).round().astype(int) if len(rows) else [0] * 4
        for i, part in enumerate(('upper', 'mid', 'lower')):
            z = np.zeros_like(m)
            z[edges[i]:edges[i + 1]] = True
            out[f'{name}_{part}'] = m & z
    return out


def analyse(img: np.ndarray, mm_per_px: Optional[float], scale_source: str = '') -> Case:
    import torch
    import torchxrayvision as xrv
    from skimage.transform import resize

    x = xrv.datasets.normalize(img, 255)[None]               # 1×H×W in [-1024, 1024]
    x = xrv.datasets.XRayCenterCrop()(x)
    side = x.shape[-1]
    seg_model = xrv.baseline_models.chestx_det.PSPNet()
    with torch.no_grad():
        logits = seg_model(torch.from_numpy(xrv.datasets.XRayResizer(SEG_SIZE)(x)).float()[None])
    prob = torch.sigmoid(logits)[0].numpy()
    t = list(seg_model.targets)
    masks = {k: prob[t.index(lbl)] > 0.5 for k, lbl in
             (('right', 'Right Lung'), ('left', 'Left Lung'), ('trachea', 'Weasand'))}

    cls = xrv.models.DenseNet(weights='densenet121-res224-all')
    xin = torch.from_numpy(xrv.datasets.XRayResizer(CLS_SIZE)(x)).float()[None].requires_grad_(True)
    out = cls(xin)[0]
    findings = {p: float(v) for p, v in zip(cls.pathologies, out.detach().numpy()) if p}

    lungs = masks['right'] | masks['left']
    zm = _zone_masks(masks['right'], masks['left'])
    suggested = {z: 0.0 for z in ZONES}
    for f in AERATION_FINDINGS:
        p = findings.get(f, 0.0)
        if p < SALIENCY_MIN_P:
            continue
        g, = torch.autograd.grad(out[cls.pathologies.index(f)], xin, retain_graph=True)
        sal = resize(np.abs(g[0, 0].numpy()), (SEG_SIZE, SEG_SIZE)) * lungs
        total = sal.sum()
        for z, m in zm.items():
            if total > 0 and m.any():
                # saliency concentration in the zone relative to its area share of the lungs
                c = (sal[m].sum() / total) / (m.sum() / lungs.sum())
                # ponytail: crude mapping of saliency concentration to involvement; the doctor edits it
                suggested[z] = max(suggested[z], round(p * float(np.clip((c - 1) / 2, 0, 1)), 2))

    return Case(
        image_sha256=hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest(),
        scale_source=scale_source,
        mm_per_px=mm_per_px * side / SEG_SIZE if mm_per_px else None,
        findings=findings, zones_suggested=suggested,
        models={'segmentation': 'torchxrayvision chestx_det.PSPNet', 'findings': 'densenet121-res224-all',
                'torchxrayvision': xrv.__version__},
        masks=masks,
        image512=resize(_center_square(img), (SEG_SIZE, SEG_SIZE)),
    )


def _center_square(img: np.ndarray) -> np.ndarray:
    """Same crop as XRayCenterCrop, so masks and image align."""
    h, w = img.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    return img[y0:y0 + s, x0:x0 + s]


def save_case(case: Case, root: str, source_path: Optional[str] = None) -> Path:
    """Storage block: twin_data/<sha[:12]>/{profile.json, masks.npz, original}."""
    d = Path(root) / case.image_sha256[:12]
    d.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in asdict(case).items() if k not in ('masks', 'image512')}
    (d / 'profile.json').write_text(json.dumps(meta, indent=2))
    np.savez_compressed(d / 'masks.npz', image512=case.image512, **case.masks)
    if source_path:
        shutil.copy2(source_path, d / ('original' + Path(source_path).suffix))
    return d


def load_case(case_dir: str) -> Case:
    d = Path(case_dir)
    meta = json.loads((d / 'profile.json').read_text())
    z = np.load(d / 'masks.npz')
    return Case(**meta, masks={k: z[k] for k in ('right', 'left', 'trachea')}, image512=z['image512'])


if __name__ == '__main__':
    import sys
    img, mm, src = load_cxr(sys.argv[1])
    c = analyse(img, mm, src)
    print(src)
    print({k: round(v, 2) for k, v in sorted(c.findings.items(), key=lambda kv: -kv[1])[:6]})
    print("zones suggested:", c.zones_suggested)
    print("mask px:", {k: int(v.sum()) for k, v in c.masks.items()})
