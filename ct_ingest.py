"""CT volume loading, TotalSegmentator inference, and local CT case storage.

Optional dependencies are imported lazily so the X-ray and population twin paths
remain usable without the CT stack installed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Callable, Optional

import numpy as np

LOBE_CLASSES = (
    'lung_upper_lobe_right', 'lung_middle_lobe_right', 'lung_lower_lobe_right',
    'lung_upper_lobe_left', 'lung_lower_lobe_left',
)
SEGMENT_CLASSES = LOBE_CLASSES + ('trachea',)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for block in iter(lambda: src.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class CTCase:
    """Canonical RAS CT volume and reviewed segmentation, all in NIfTI voxel space."""
    case_id: str
    source_name: str
    series_description: str
    volume_hu: np.ndarray                 # x, y, z; float32 HU
    affine: np.ndarray                    # voxel indices -> RAS millimetres
    lobes: dict[str, np.ndarray]          # x, y, z boolean masks
    trachea: np.ndarray
    spacing_mm: tuple[float, float, float]
    confirmed_by: str = ''
    source_path: Optional[str] = None
    geometry: object = field(default=None, repr=False)

    @cached_property
    def lung_mask(self) -> np.ndarray:
        # cached: an OR over five full-resolution volumes costs seconds; lobes never change after load
        return np.logical_or.reduce([self.lobes[k] for k in LOBE_CLASSES])

    @property
    def lung_volume_l(self) -> float:
        voxel_mm3 = abs(float(np.linalg.det(self.affine[:3, :3])))
        return float(self.lung_mask.sum() * voxel_mm3 / 1e6)


def inspect_dicom_zip(path: str) -> list[dict]:
    """List CT series in a DICOM ZIP without extracting pixel data."""
    try:
        import pydicom
    except ImportError as e:
        raise RuntimeError('DICOM ZIP support needs pydicom. Install the optional CT dependencies.') from e

    grouped: dict[str, dict] = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if name.endswith('/'):
                continue
            try:
                with zf.open(name) as stream:
                    ds = pydicom.dcmread(stream, stop_before_pixels=True, force=True,
                                         specific_tags=['Modality', 'SeriesInstanceUID',
                                                        'SeriesDescription', 'ProtocolName',
                                                        'InstanceNumber', 'Rows', 'Columns'])
            except Exception:
                continue
            if str(getattr(ds, 'Modality', '')).upper() != 'CT':
                continue
            uid = str(getattr(ds, 'SeriesInstanceUID', ''))
            if not uid:
                continue
            item = grouped.setdefault(uid, {'uid': uid, 'description': '', 'slices': 0,
                                             'rows': int(getattr(ds, 'Rows', 0)),
                                             'columns': int(getattr(ds, 'Columns', 0))})
            item['slices'] += 1
            item['description'] = str(getattr(ds, 'SeriesDescription', '') or
                                      getattr(ds, 'ProtocolName', '') or item['description'])
    return sorted(grouped.values(), key=lambda x: (-x['slices'], x['description']))


def _safe_extract_series(zip_path: str, uid: str, destination: Path) -> None:
    import pydicom

    destination.mkdir(parents=True, exist_ok=True)
    copied = 0
    with zipfile.ZipFile(zip_path) as zf:
        for idx, name in enumerate(zf.namelist()):
            if name.endswith('/'):
                continue
            try:
                with zf.open(name) as stream:
                    ds = pydicom.dcmread(stream, stop_before_pixels=True, force=True,
                                         specific_tags=['Modality', 'SeriesInstanceUID'])
            except Exception:
                continue
            if str(getattr(ds, 'Modality', '')).upper() != 'CT' or str(
                    getattr(ds, 'SeriesInstanceUID', '')) != uid:
                continue
            payload = zf.read(name)
            # Use generated names; never trust paths inside the archive.
            (destination / f'{idx:06d}.dcm').write_bytes(payload)
            copied += 1
    if copied < 2:
        raise ValueError('The selected DICOM series has fewer than two image slices.')


def _load_ct_image(path: str, series_uid: Optional[str], work: Path):
    import nibabel as nib
    from nibabel.orientations import aff2axcodes

    source = Path(path)
    if source.suffix.lower() == '.zip':
        if not series_uid:
            choices = inspect_dicom_zip(path)
            if len(choices) != 1:
                raise ValueError('Select one CT series from the ZIP before processing.')
            series_uid = choices[0]['uid']
        dicom_dir, nifti_dir = work / 'dicom', work / 'nifti'
        _safe_extract_series(path, series_uid, dicom_dir)
        nifti_dir.mkdir()
        try:
            import dicom2nifti
        except ImportError as e:
            raise RuntimeError('DICOM ZIP support needs dicom2nifti. Install the optional CT dependencies.') from e
        dicom2nifti.convert_directory(str(dicom_dir), str(nifti_dir), compression=True, reorient=True)
        nifti_files = list(nifti_dir.glob('*.nii.gz')) + list(nifti_dir.glob('*.nii'))
        if len(nifti_files) != 1:
            raise ValueError('The selected DICOM series did not convert to exactly one CT volume.')
        image = nib.load(str(nifti_files[0]))
        description = f'DICOM series {series_uid}'
    else:
        if not (source.name.lower().endswith('.nii') or source.name.lower().endswith('.nii.gz')):
            raise ValueError('Choose a NIfTI CT (.nii or .nii.gz) or a ZIP containing a DICOM CT series.')
        image = nib.load(str(source))
        description = 'NIfTI CT'
    image = nib.as_closest_canonical(image)
    if len(image.shape) != 3:
        raise ValueError(f'Expected a 3D CT volume; got shape {image.shape}.')
    vol = np.asarray(image.dataobj, dtype=np.float32)
    if not np.isfinite(vol).all():
        raise ValueError('CT volume contains non-finite values.')
    spacing = tuple(float(x) for x in nib.affines.voxel_sizes(image.affine))
    if min(spacing) <= 0 or max(vol.shape) < 32:
        raise ValueError('CT volume has invalid spacing or is too small to contain a chest.')
    if any(code not in ('R', 'A', 'S') for code in aff2axcodes(image.affine)):
        raise ValueError('Could not orient the CT volume into canonical RAS coordinates.')
    return image, vol, spacing, description


def analyse_ct(path: str, series_uid: Optional[str] = None,
               progress: Optional[Callable[[str], None]] = None) -> CTCase:
    """Load a CT, segment lung lobes and trachea, and return a reviewable case."""
    try:
        import nibabel as nib
        from nibabel.processing import resample_from_to
    except ImportError as e:
        raise RuntimeError('CT ingestion needs nibabel. Install the optional CT dependencies.') from e

    report = progress or (lambda _message: None)
    source = Path(path)
    digest = _file_sha256(source)
    with tempfile.TemporaryDirectory(prefix='leon_ct_') as td:
        work = Path(td)
        report('Loading and orienting CT volume…')
        image, volume, spacing, description = _load_ct_image(path, series_uid, work)
        ct_path = work / 'ct_canonical.nii.gz'
        nib.save(nib.Nifti1Image(volume, image.affine), str(ct_path))
        seg_dir = work / 'segments'
        report('Segmenting lung lobes and trachea… first run may download model weights.')
        try:
            import torch
            from totalsegmentator.python_api import totalsegmentator
        except ImportError as e:
            raise RuntimeError('CT segmentation needs torch and TotalSegmentator. See README.md for installation.') from e
        device = 'gpu' if torch.cuda.is_available() else 'cpu'
        totalsegmentator(str(ct_path), str(seg_dir), task='total', fast=(device == 'cpu'),
                         device=device, roi_subset=list(SEGMENT_CLASSES), nr_thr_saving=1)

        def mask_for(label: str, required: bool = True) -> np.ndarray:
            file = seg_dir / f'{label}.nii.gz'
            if not file.exists():
                file = seg_dir / f'{label}.nii'
            if not file.exists():
                if required:
                    raise ValueError(f'TotalSegmentator did not produce the required {label} mask.')
                return np.zeros(volume.shape, dtype=bool)
            seg_img = nib.load(str(file))
            if seg_img.shape != image.shape or not np.allclose(seg_img.affine, image.affine, atol=1e-3):
                seg_img = resample_from_to(seg_img, (image.shape, image.affine), order=0)
            return np.asarray(seg_img.dataobj) > 0

        lobes = {label: mask_for(label) for label in LOBE_CLASSES}
        trachea = mask_for('trachea', required=False)
        lung = np.logical_or.reduce(list(lobes.values()))
        if lung.sum() < 500:
            raise ValueError('Lung lobe segmentation is empty or implausibly small; CT cannot be connected.')
        report('Preparing patient-specific 3D fit…')
        case_id = hashlib.sha256(f'{digest}:{description}'.encode()).hexdigest()[:12]
        return CTCase(case_id=case_id, source_name=source.name,
                      series_description=description, volume_hu=volume, affine=image.affine.copy(),
                      lobes=lobes, trachea=trachea, spacing_mm=spacing, source_path=str(source))


def save_ct_case(case: CTCase, root: str) -> Path:
    """Save original CT, canonical volume and masks for local reuse."""
    try:
        import nibabel as nib
    except ImportError as e:
        raise RuntimeError('Saving CT cases needs nibabel. Install the optional CT dependencies.') from e

    d = Path(root) / f'ct_{case.case_id}'
    d.mkdir(parents=True, exist_ok=True)
    ext = '.nii.gz' if case.source_name.lower().endswith('.nii.gz') else Path(case.source_name).suffix.lower()
    if ext not in ('.zip', '.nii', '.nii.gz'):
        ext = '.nii.gz'
    if case.source_path:
        original = d / f'original{ext}'
        if Path(case.source_path).resolve() != original.resolve():
            shutil.copy2(case.source_path, original)
    nib.save(nib.Nifti1Image(np.asarray(case.volume_hu, dtype=np.float32), case.affine), str(d / 'volume.nii.gz'))
    np.savez_compressed(d / 'masks.npz', **case.lobes, trachea=case.trachea)
    (d / 'profile.json').write_text(json.dumps({
        'case_id': case.case_id, 'source_name': case.source_name,
        'series_description': case.series_description, 'spacing_mm': case.spacing_mm,
        'confirmed_by': case.confirmed_by, 'segmentation': 'TotalSegmentator total task',
    }, indent=2))
    return d


def load_ct_case(case_dir: str) -> CTCase:
    try:
        import nibabel as nib
    except ImportError as e:
        raise RuntimeError('Loading CT cases needs nibabel. Install the optional CT dependencies.') from e

    d = Path(case_dir)
    meta = json.loads((d / 'profile.json').read_text())
    image = nib.load(str(d / 'volume.nii.gz'))
    with np.load(d / 'masks.npz') as data:
        lobes = {k: data[k].astype(bool) for k in LOBE_CLASSES}
        trachea = data['trachea'].astype(bool)
    originals = [p for p in d.glob('original.*')]
    return CTCase(case_id=meta['case_id'], source_name=meta['source_name'],
                  series_description=meta['series_description'],
                  volume_hu=np.asarray(image.dataobj, dtype=np.float32), affine=image.affine.copy(),
                  lobes=lobes, trachea=trachea, spacing_mm=tuple(meta['spacing_mm']),
                  confirmed_by=meta.get('confirmed_by', ''),
                  source_path=str(originals[0]) if originals else None)


def list_saved_ct_cases(root: str) -> list[Path]:
    return sorted((p for p in Path(root).glob('ct_*') if (p / 'profile.json').exists()),
                  key=lambda p: p.stat().st_mtime, reverse=True)
