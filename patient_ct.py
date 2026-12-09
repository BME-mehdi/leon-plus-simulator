"""Patient-specific 3D airway geometry derived from reviewed CT lobe masks."""
from __future__ import annotations

import numpy as np

from ct_ingest import LOBE_CLASSES
from patient_lung import grow_tree, predicted_frc_l, predicted_tlc_l

N_SEED = 4000
LOBE_NAMES = ('Right upper', 'Right middle', 'Right lower', 'Left upper', 'Left lower')


class PatientCTLungModel:
    """A volume-filling display tree confined to the reviewed five-lobe CT mask.

    Global resistance/compliance still come from the ventilator fit. This class
    supplies CT-derived geometry and lobe volumes, not CT-derived mechanics.
    Everything below works on the lungs' bounding box (`self.affine` is shifted to it),
    which is several times smaller than the full scan.
    """

    def __init__(self, case, n_seed: int = N_SEED, rng_seed: int = 0) -> None:
        self.case = case
        lobes = [np.asarray(case.lobes[k], bool) for k in LOBE_CLASSES]
        if lobes[0].ndim != 3:
            raise ValueError('CT lung mask is not three-dimensional.')
        if any(not m.any() for m in lobes):
            raise ValueError('At least one lung lobe mask is empty; inspect or replace the CT segmentation.')
        # Union bounding box from per-axis projections of each lobe (no full-volume union needed)
        lo, hi = [], []
        for axis in range(3):
            other = tuple(a for a in range(3) if a != axis)
            hits = np.flatnonzero(np.logical_or.reduce([m.any(axis=other) for m in lobes]))
            lo.append(int(hits[0]))
            hi.append(int(hits[-1]) + 1)
        box = tuple(slice(a, b) for a, b in zip(lo, hi))
        self.lobe_masks = [m[box] for m in lobes]
        self.affine = np.asarray(case.affine, float).copy()
        self.affine[:3, 3] += self.affine[:3, :3] @ np.asarray(lo, float)
        self.inv_affine = np.linalg.inv(self.affine)
        self.labels = np.full(self.lobe_masks[0].shape, -1, dtype=np.int8)
        for i, mask in enumerate(self.lobe_masks):
            self.labels[mask] = i
        self.mask = self.labels >= 0
        voxel_mm3 = abs(float(np.linalg.det(self.affine[:3, :3])))
        counts = np.bincount(self.labels[self.mask], minlength=5)
        self.lobe_volume_l = counts * voxel_mm3 / 1e6
        self.region_fraction = self.lobe_volume_l / self.lobe_volume_l.sum()
        self.region_involvement = np.zeros(5)
        self.K = 5
        self.lung_volume_l = float(self.lobe_volume_l.sum())
        # Approximate anaesthetised FRC from CT lung volume and reference FRC/TLC.
        # CT acquisition lung volume is phase-dependent; this is a prior, not measurement.
        self.set_demographics(175.0, 'M', 40.0)
        rng = np.random.default_rng(rng_seed)
        self._choose_carina(rng)
        self._seed_points(n_seed, rng)
        self.start, self.end, self.gen, self.parent, self.terminal_point = grow_tree(
            self.points, self.points[:, 0] < 0, np.array([0., 0., 0.04]), self.inside, tries=8)
        self._assign_lobes()
        self._make_meshes()

    def set_demographics(self, height_cm: float, sex: str, age: float) -> None:
        """Set the demographic FRC prior while preserving the CT-measured lung volume."""
        ratio = predicted_frc_l(height_cm, sex, age) / predicted_tlc_l(height_cm, sex)
        self.frc_l = self.lung_volume_l * ratio * 0.75 * 0.80

    @staticmethod
    def _world(ijk: np.ndarray, affine: np.ndarray) -> np.ndarray:
        return ijk @ affine[:3, :3].T + affine[:3, 3]

    @staticmethod
    def _sample_voxels(mask: np.ndarray, n: int, rng) -> np.ndarray:
        """Uniform rejection sampling avoids materializing coordinates for every CT voxel."""
        flat = mask.ravel()
        count = int(flat.sum())
        if count < 1:
            raise ValueError('Cannot sample an empty CT segmentation mask.')
        size = len(flat)
        chunks, found = [], 0
        while found < n:
            batch = max(256, int((n - found) * size / count * 1.2))
            candidates = rng.integers(0, size, min(batch, max(n * 200, 1_000_000)))
            valid = candidates[flat[candidates]]
            if len(valid):
                chunks.append(valid)
                found += len(valid)
        idx = np.concatenate(chunks)[:n]
        return np.column_stack(np.unravel_index(idx, mask.shape))

    def _choose_carina(self, rng) -> None:
        # The trachea reaches above the lung box, so it stays in full-scan voxels / affine.
        tr = np.asarray(self.case.trachea, bool)
        if tr.shape == self.case.lobes[LOBE_CLASSES[0]].shape and tr.any():
            zmin = int(np.flatnonzero(tr.any(axis=(0, 1)))[0])
            near = tr[:, :, zmin:min(zmin + 3, tr.shape[2])]
            coords = self._sample_voxels(near, min(3000, max(100, int(near.sum()))), rng)
            coords[:, 2] += zmin
            carina_mm = self._world(coords.astype(float), np.asarray(self.case.affine, float)).mean(axis=0)
        else:
            z_active = np.flatnonzero(self.mask.any(axis=(0, 1)))
            z0, z1 = int(z_active[0]), int(z_active[-1])
            zc = z0 + int(0.72 * (z1 - z0))
            coords = self._sample_voxels(self.mask[:, :, zc:z1 + 1], 4000, rng)
            coords[:, 2] += zc
            carina_mm = self._world(coords.astype(float), self.affine).mean(axis=0)
            center = self._sample_voxels(self.mask, 4000, rng)
            carina_mm[0] = float(self._world(center.astype(float), self.affine).mean(axis=0)[0])
        self.carina_mm = carina_mm
        self.carina_m = carina_mm * 1e-3

    def _seed_points(self, n: int, rng) -> None:
        if int(self.mask.sum()) < 2:
            raise ValueError('CT lung segmentation contains too few voxels to build a tree.')
        self.point_vox = self._sample_voxels(self.mask, n, rng) + rng.uniform(-0.5, 0.5, (n, 3))
        self.points = (self._world(self.point_vox, self.affine) - self.carina_mm) * 1e-3

    def inside(self, local_m: np.ndarray) -> bool:
        p_mm = local_m * 1000.0 + self.carina_mm
        ijk = np.rint(self.inv_affine[:3, :3] @ p_mm + self.inv_affine[:3, 3]).astype(int)
        if np.any(ijk < 0) or np.any(ijk >= self.mask.shape):
            return False
        return bool(self.mask[tuple(ijk)])

    def _assign_lobes(self) -> None:
        terminal_ids = np.flatnonzero(self.terminal_point >= 0)
        ijk = np.rint(self.point_vox[self.terminal_point[terminal_ids]]).astype(int)
        ijk = np.clip(ijk, 0, np.asarray(self.mask.shape) - 1)
        terminal_lobe = self.labels[tuple(ijk.T)].astype(int)
        # Every segment is coloured by the most represented lobe among its descendant terminals.
        counts = np.zeros((len(self.gen), 5), dtype=np.int32)
        ok = terminal_lobe >= 0                      # jitter can land a seed just outside the mask
        counts[terminal_ids[ok], terminal_lobe[ok]] = 1
        for b in range(len(self.gen) - 1, 0, -1):    # children have larger indices than parents
            counts[self.parent[b]] += counts[b]
        self.region = np.where(counts.any(axis=1), counts.argmax(axis=1), -1)
        self.term_region = terminal_lobe
        self.term_branches = terminal_ids

    def _make_meshes(self) -> None:
        from skimage.measure import marching_cubes

        self.meshes = []
        # Decimate volume masks before surface extraction to keep the interactive view light.
        stride = np.maximum(1, np.ceil(np.asarray(self.mask.shape) / 128).astype(int))
        affine = self.affine.copy()
        affine[:3, :3] = self.affine[:3, :3] @ np.diag(stride)
        for mask in self.lobe_masks:
            reduced = mask[::stride[0], ::stride[1], ::stride[2]]
            if min(reduced.shape) < 2 or reduced.sum() < 8:
                self.meshes.append((np.empty((0, 3)), np.empty((0, 3), dtype=np.int32)))
                continue
            vertices, faces, _, _ = marching_cubes(np.pad(reduced, 1).astype(np.uint8), level=0.5)
            world = self._world(vertices - 1.0, affine)   # undo the 1-voxel pad
            self.meshes.append((((world - self.carina_mm) * 1e-3).astype(np.float32), faces.astype(np.uint32)))
