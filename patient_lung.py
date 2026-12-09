"""
patient_lung.py
===============
Patient-specific lung built from a frontal (PA) chest X-ray's anatomy masks.

    masks ──► 3-D envelope ──► TLC / anaesthetised FRC ──► volume-filling airway tree
          ──► 8 regions (generation-3 subtrees) ──► RegionalMechanics for the plant / twin

The X-ray says WHERE (shape, left/right split, which regions are not aerated);
the ventilator says HOW MUCH (total compliance, resistance — see digital_twin.py).

Sources for the numbers below:
* TLC / FRC reference equations: ECSC/ERS 1993 (Quanjer et al.).
* FRC: upright→supine ≈ −25 % (Attali 2024), induction of GA ≈ −20 % (Wahba 1991).
* PA-only radiographic volume error ≈ ±0.5–0.7 L even for CT-pretrained DL (Kim, Radiology 2022),
  hence the image TLC is blended with the prediction, never trusted alone.
* Volume-filling tree: Tawhai et al. 2000/2004 — daughter grows 0.4 × distance to the
  centre of mass of its seed points, branch angle ≤ 60°, stop at one seed point.
* Regional compliance ∝ aerated volume ("baby lung", Gattinoni).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from airway_tree import (ETT_8MM, FIT_Q, MU_AIR, RHO_AIR, TISSUE, TONE_WEIGHT, WEIBEL_D_CM,
                         WEIBEL_L_CM, airway_scale, lung_stretch, predicted_frc_l, rohrer_flow, series_si)
from lung import LungMechanics
from utils import cc

ZONES = ('R_upper', 'R_mid', 'R_lower', 'L_upper', 'L_mid', 'L_lower')
# ponytail: antero-posterior depth of a lung row = DEPTH_RATIO × its width (elliptical section).
# Calibration knob: set it from paired PA/lateral or CT data when available.
DEPTH_RATIO = 1.2
SUPINE_FACTOR, ANESTHESIA_FACTOR = 0.75, 0.80
SIGMA_IMG_L = 0.6                     # PA-only image TLC uncertainty (L)
TLC_RSD_L = {'M': 0.70, 'F': 0.60}    # ERS 1993 residual SD of predicted TLC
N_SEED = 4000
BRANCH_FRACTION = 0.4
MAX_ANGLE = math.radians(60.0)
REGION_GEN = 3                        # regions = generation-3 subtrees (8)
K_MAX = 2 ** REGION_GEN
Q_OPERATING = 0.5e-3                  # m³/s at which peripheral (laminar) resistances are evaluated
TONE_STEPS = np.linspace(0.0, 0.9, 19)
WEIBEL_TRACHEA_M = WEIBEL_D_CM[0] * 1e-2


def predicted_tlc_l(height_cm: float, sex: str) -> float:
    h = height_cm / 100.0
    return 7.99 * h - 7.08 if sex == 'M' else 6.60 * h - 5.79


@dataclass
class LungImage:
    """What the twin needs from an X-ray (produced by cxr_ingest.py, or synthetic in tests)."""
    right: np.ndarray                 # bool H×W, patient's RIGHT lung
    left: np.ndarray                  # bool H×W, patient's LEFT lung
    trachea: np.ndarray               # bool H×W (TorchXRayVision label 'Weasand'); may be empty
    mm_per_px: Optional[float] = None  # None for PNG/JPEG: shape only, size from equations
    involvement: Dict[str, float] = field(default_factory=lambda: {z: 0.0 for z in ZONES})


def envelope_depth(mask: np.ndarray, ratio: float = DEPTH_RATIO) -> np.ndarray:
    """Antero-posterior thickness (px) at each mask pixel: elliptical section of each row.
    Exact for an ellipsoid whose depth/width ratio equals `ratio`."""
    depth = np.zeros(mask.shape)
    for r in np.flatnonzero(mask.any(axis=1)):
        cols = np.flatnonzero(mask[r])
        a, b = cols[0], cols[-1]
        half = (b - a + 1) / 2.0
        u = (cols - (a + b) / 2.0) / half
        depth[r, cols] = ratio * 2 * half * np.sqrt(np.clip(1 - u * u, 0, 1))
    return depth


def _limit_angle(v: np.ndarray, p: np.ndarray, max_angle: float) -> np.ndarray:
    """Unit vector along v, rotated toward p if it deviates more than max_angle."""
    v = v / np.linalg.norm(v)
    if np.dot(v, p) >= math.cos(max_angle):
        return v
    w = v - np.dot(v, p) * p
    n = np.linalg.norm(w)
    w = w / n if n > 1e-12 else np.cross(p, [1.0, 0, 0]) / np.linalg.norm(np.cross(p, [1.0, 0, 0]))
    return math.cos(max_angle) * p + math.sin(max_angle) * w


def grow_tree(points: np.ndarray, right: np.ndarray, root_start: np.ndarray, inside, tries: int):
    """Volume-filling tree (Tawhai 2000) from the carina (origin) into seed `points` (m).
    Root segment runs root_start → origin; the two main bronchi take the `right` / ~`right` points.
    Returns (start, end, gen, parent, terminal_point); children always have larger indices than parents."""
    start, end, gen, parent, term = [np.asarray(root_start, float)], [np.zeros(3)], [0], [-1], [-1]
    stack = [(0, ids) for ids in (np.flatnonzero(right), np.flatnonzero(~right)) if len(ids)]
    P = points
    while stack:
        par, idx = stack.pop()
        p0 = end[par]
        pdir = (end[par] - start[par]) / np.linalg.norm(end[par] - start[par])
        com = P[idx].mean(axis=0)
        v = com - p0
        dist = np.linalg.norm(v)
        d = _limit_angle(v, pdir, MAX_ANGLE) if dist > 1e-9 else pdir
        L = max(BRANCH_FRACTION * dist, 1e-3)
        for _ in range(tries):                  # shorten branches that leave the envelope
            if inside(p0 + L * d):
                break
            L *= 0.5
        me = len(start)
        start.append(p0)
        end.append(p0 + L * d)
        gen.append(gen[par] + 1)
        parent.append(par)
        term.append(-1)
        if len(idx) == 1:
            term[me] = idx[0]
            continue
        # split by the plane that contains the branch and the point cloud's long axis
        X = P[idx] - com
        X_perp = X - np.outer(X @ d, d)
        n = np.linalg.eigh(X_perp.T @ X_perp)[1][:, -1]
        side = X @ n > 0
        if side.all() or not side.any():
            side = np.arange(len(idx)) < len(idx) // 2
        stack.append((me, idx[side]))
        stack.append((me, idx[~side]))
    return np.array(start), np.array(end), np.array(gen), np.array(parent), np.array(term)


class PatientLungModel:
    """Envelope, volumes, airway tree and regions of one patient."""

    def __init__(self, img: LungImage, height_cm: float, sex: str, age: float,
                 n_seed: int = N_SEED, rng_seed: int = 0) -> None:
        self.img = img
        self.tlc_pred_l = predicted_tlc_l(height_cm, sex)
        depth = envelope_depth(img.right) + envelope_depth(img.left)
        vol_px = depth.sum()
        if vol_px <= 0:
            raise ValueError("empty lung masks")
        # TLC: inverse-variance blend of image and prediction (image weight 0 without physical scale)
        if img.mm_per_px:
            self.tlc_img_l = vol_px * (img.mm_per_px * 1e-3) ** 3 * 1e3
            wi, wp = 1 / SIGMA_IMG_L ** 2, 1 / TLC_RSD_L[sex] ** 2
            self.tlc_l = (wi * self.tlc_img_l + wp * self.tlc_pred_l) / (wi + wp)
        else:
            self.tlc_img_l, self.tlc_l = None, self.tlc_pred_l
        # airway calibre scales with lung size (as airway_tree.AirwayTree); only the trachea is measured
        self.size_scale = (self.tlc_l / predicted_tlc_l(175.0, 'M')) ** (1 / 3)
        self.frc_l = (self.tlc_l * predicted_frc_l(height_cm, sex, age) / self.tlc_pred_l
                      * SUPINE_FACTOR * ANESTHESIA_FACTOR)
        self.s = (self.tlc_l * 1e-3 / vol_px) ** (1 / 3)          # m per px after rescaling to TLC
        self.depth = depth
        self._place_trachea()
        self._seed(n_seed, np.random.default_rng(rng_seed))
        self._grow()
        self._regions()
        self._resistance_grids()

    # ---------------------------------------------------------------- geometry
    def _xyz(self, row, col):
        return np.array([(col - self.cx) * self.s, 0.0, -(row - self.cz) * self.s])

    def _place_trachea(self) -> None:
        t, img = self.img.trachea, self.img
        if t is not None and t.any():
            rows = np.flatnonzero(t.any(axis=1))
            widths = t[rows].sum(axis=1)
            self.cz = float(rows[-1])                                   # carina = lowest trachea row
            # centre line = median row centre (the mask's lower edge is often lopsided at the carina)
            self.cx = float(np.median([np.flatnonzero(t[r]).mean() for r in rows]))
            top = float(rows[0])
            self.trachea_d_m = float(np.median(widths))
            self.trachea_measured = True
        else:   # no trachea mask: carina between the lungs at the top quarter, Weibel diameter
            both = img.right | img.left
            rows = np.flatnonzero(both.any(axis=1))
            self.cz = float(rows[0] + 0.25 * (rows[-1] - rows[0]))
            self.cx = float(np.flatnonzero(both.any(axis=0)).mean())
            top = self.cz - WEIBEL_L_CM[0] * 1e-2 / self.s
            self.trachea_d_m = None
            self.trachea_measured = False
        self.trachea_d_m = (self.trachea_d_m * self.s if self.trachea_measured
                            else WEIBEL_TRACHEA_M * (self.tlc_l / predicted_tlc_l(175.0, 'M')) ** (1 / 3))
        self.trachea_top = self._xyz(top, self.cx)

    def _seed(self, n: int, rng) -> None:
        """Seed points uniform in the envelope volume; each carries its side and radiological zone."""
        img = self.img
        rr, cc_ = np.nonzero(self.depth > 0)
        w = self.depth[rr, cc_]
        pick = rng.choice(len(rr), size=n, p=w / w.sum())
        r = rr[pick] + rng.uniform(-0.5, 0.5, n)
        c = cc_[pick] + rng.uniform(-0.5, 0.5, n)
        y = (rng.uniform(-0.5, 0.5, n) * w[pick]) * self.s
        self.points = np.column_stack([(c - self.cx) * self.s, y, -(r - self.cz) * self.s])
        right = img.right[rr[pick], cc_[pick]]
        zone = np.empty(n, dtype=int)
        for side, mask, off in ((True, img.right, 0), (False, img.left, 3)):
            rows = np.flatnonzero(mask.any(axis=1))
            third = np.minimum(2, ((rr[pick] - rows[0]) * 3) // (rows[-1] - rows[0] + 1))
            zone[right == side] = off + third[right == side]
        self.point_right, self.point_zone = right, zone

    def inside(self, p: np.ndarray) -> bool:
        col = int(round(p[0] / self.s + self.cx))
        row = int(round(-p[2] / self.s + self.cz))
        H, W = self.depth.shape
        return 0 <= row < H and 0 <= col < W and abs(p[1]) <= self.depth[row, col] * self.s / 2

    def _grow(self) -> None:
        self.start, self.end, self.gen, self.parent, self.terminal_point = grow_tree(
            self.points, self.point_right, self.trachea_top, self.inside, tries=4)
        gen = self.gen
        self.length = np.linalg.norm(self.end - self.start, axis=1)
        n_term = (self.terminal_point >= 0).astype(float)
        for b in range(len(gen) - 1, 0, -1):        # children always have larger indices than parents
            n_term[self.parent[b]] += n_term[b]
        self.n_term = n_term

    def _regions(self) -> None:
        roots = np.flatnonzero(self.gen == REGION_GEN)
        self.region_root = roots
        self.K = len(roots)
        if not 1 <= self.K <= K_MAX:
            raise ValueError(f"tree produced {self.K} generation-{REGION_GEN} branches")
        region = np.full(len(self.gen), -1)
        region[roots] = np.arange(self.K)
        for b in range(len(self.gen)):
            if region[b] < 0 and self.gen[b] > REGION_GEN:
                region[b] = region[self.parent[b]]
        self.region = region
        terms = np.flatnonzero(self.terminal_point >= 0)
        inv = np.array([self.img.involvement.get(z, 0.0) for z in ZONES])
        n_pts = len(self.points)
        self.region_fraction = np.zeros(self.K)       # share of lung volume (seed points)
        self.region_involvement = np.zeros(self.K)
        self.region_zones = np.zeros((self.K, len(ZONES)))
        for b in terms:
            k = region[b]
            if k < 0:
                continue
            z = self.point_zone[self.terminal_point[b]]
            self.region_fraction[k] += 1 / n_pts
            self.region_zones[k, z] += 1
            self.region_involvement[k] += inv[z]
        counts = self.region_zones.sum(axis=1)
        self.region_involvement /= np.maximum(counts, 1)
        self.region_zones /= np.maximum(counts, 1)[:, None]
        self.frc_aerated_k = self.frc_l * 1e-3 * self.region_fraction * (1 - self.region_involvement)

    # ---------------------------------------------------------------- resistance
    def diameters(self, tone: float, lam: float = 1.0) -> np.ndarray:
        """Weibel calibre per generation scaled by lung size; generation 0 = measured trachea.
        (Scaling every generation by the trachea would turn a 10 % width error into ~45 % of R.)
        lam: tissue stretch above FRC (airway_tree.airway_scale)."""
        g = np.minimum(self.gen, 23)
        d = WEIBEL_D_CM[g] * 1e-2 * self.size_scale
        d[self.gen == 0] = self.trachea_d_m
        return d * (1 - tone * TONE_WEIGHT[g]) * airway_scale(lam, g)[1]

    def _branch_R(self, tone: float, lam: float = 1.0) -> np.ndarray:
        """Linear resistance (Pa·s/m³) of each branch at its share of Q_OPERATING (Poiseuille–Pedley),
        with the Weibel acinar generations below each terminal lumped in."""
        N = len(self.points)
        d = self.diameters(tone, lam)
        r = d / 2
        length = self.length * airway_scale(lam, self.gen)[0]
        q = Q_OPERATING * self.n_term / N
        Re = RHO_AIR * q / (math.pi * r * r) * d / MU_AIR
        Z = np.maximum(1.0, 1.85 / (4 * math.sqrt(2)) * np.sqrt(Re * d / length))
        R = Z * 8 * MU_AIR * length / (math.pi * r ** 4)
        k = self.size_scale
        for b in np.flatnonzero(self.terminal_point >= 0):
            g = np.arange(min(self.gen[b], 23) + 1, 24)
            if len(g):
                sL, sD = airway_scale(lam, g)
                rg = WEIBEL_D_CM[g] * 1e-2 * k / 2 * (1 - tone * TONE_WEIGHT[g]) * sD
                R[b] += np.sum(8 * MU_AIR * WEIBEL_L_CM[g] * 1e-2 * k * sL / (math.pi * rg ** 4)
                               / 2.0 ** (g - self.gen[b]))
        return R

    def _region_R(self, tone: float, lam: float = 1.0) -> np.ndarray:
        R = self._branch_R(tone, lam)
        Rsub = R.copy()
        G = np.zeros(len(R))
        for b in range(len(R) - 1, 0, -1):
            if G[b] > 0:
                Rsub[b] = R[b] + 1 / G[b]
            G[self.parent[b]] += 1 / Rsub[b]
        out = np.empty(self.K)
        for k, root in enumerate(self.region_root):
            Rk, a = Rsub[root], self.parent[root]
            while a > 0:   # shared ancestors (gens 1–2), equivalent under flow ∝ terminal count
                Rk += R[a] * self.n_term[a] / self.n_term[root]
                a = self.parent[a]
            out[k] = Rk
        return out

    def _trachea_rohrer(self, tone: float):
        d = self.diameters(tone)[0]
        L = self.length[0]
        Re = RHO_AIR * FIT_Q / (math.pi * d * d / 4) * d / MU_AIR
        Z = np.maximum(1.0, 1.85 / (4 * math.sqrt(2)) * np.sqrt(Re * d / L))
        dp = Z * 8 * MU_AIR * L / (math.pi * (d / 2) ** 4) * FIT_Q
        return np.linalg.lstsq(np.column_stack([FIT_Q, FIT_Q ** 2]), dp, rcond=None)[0]

    def _resistance_grids(self) -> None:
        self.Rk_grid = np.array([self._region_R(t) for t in TONE_STEPS])          # (T, K)
        self.trachea_grid = np.array([self._trachea_rohrer(t) for t in TONE_STEPS])  # (T, 2)
        # Inflation: R_k(λ_k) = R_k(1)·λ_k^(−p_k), p_k from each region's own generations (−dlnR/dlnλ)
        lam = 1.1
        self.region_R_exponent = -np.log(self._region_R(0.1, lam) / self._region_R(0.1)) / math.log(lam)
        self.frc_k = self.frc_l * 1e-3 * self.region_fraction           # anatomical regional FRC, m³

    def region_R(self, tone: float) -> np.ndarray:
        return np.array([np.interp(tone, TONE_STEPS, self.Rk_grid[:, k]) for k in range(self.K)])

    def trachea_K(self, tone: float):
        return (float(np.interp(tone, TONE_STEPS, self.trachea_grid[:, 0])),
                float(np.interp(tone, TONE_STEPS, self.trachea_grid[:, 1])))


class RegionalMechanics(LungMechanics):
    """
    Central Rohrer airway (tube + tissue + trachea) feeding K parallel linear regions:
        Paw − P_c = K1·Q + K2·Q|Q|,   Q_k = (P_c − (Pel_k − Pmus)) / R_k,   Pel_k = V_k / C_k
    Closed form:  K2·Q|Q| + (K1 + 1/G)·Q = Paw + Pmus − S/G,  G = Σ1/R_k,  S = ΣPel_k/R_k
                  Q_k = ((Q + S)/G − Pel_k) / R_k
    C_k = C_total · (aerated FRC_k / Σ aerated FRC).
    """
    regional = True

    def __init__(self, model: PatientLungModel, C_ml_cmh2o: float = 50.0, tone: float = 0.1,
                 ett=ETT_8MM, tissue=TISSUE) -> None:
        super().__init__(5.0, C_ml_cmh2o)
        self.model, self.ett, self.tissue = model, ett, tissue
        self.K = model.K
        self.w = model.frc_aerated_k / model.frc_aerated_k.sum()
        self.Ck = self.C * self.w
        self.K1_fixed, self.K2_fixed = series_si(ett, tissue)
        # Regions inflate with their own volume; models without these attributes stay rigid (tests).
        self.p_k = getattr(model, 'region_R_exponent', np.zeros(self.K))
        self.frc_k = getattr(model, 'frc_k', None)
        self.set_tone(tone)

    def with_compliance(self, C_ml_cmh2o: float) -> 'RegionalMechanics':
        return RegionalMechanics(self.model, C_ml_cmh2o, self.tone, self.ett, self.tissue)

    def set_tone(self, tone: float) -> None:
        self.tone = float(tone)
        self.Rk = self.model.region_R(tone)
        k1, k2 = self.model.trachea_K(tone)
        self.K1, self.K2 = k1 + self.K1_fixed, k2 + self.K2_fixed
        self.R = self.K1 + 1 / np.sum(1 / self.Rk)          # effective linear resistance
        self.R_cmh2o_s_l = cc.pa_to_cmh2o(self.R) * 1e-3

    def Rk_at(self, Vk):
        """Regional resistances at regional volume(s) Vk above FRC (…, K)."""
        if self.frc_k is None:
            return self.Rk * np.ones_like(np.asarray(Vk, float))
        lam = lung_stretch(self.frc_k, Vk)
        return self.Rk * lam ** (-self.p_k)

    def resistive_dp(self, Q, V):
        """Quasi-static pressure drop for flow(s) Q at total volume(s) V (distributed ∝ C_k)."""
        Q, V = np.asarray(Q, float), np.asarray(V, float)
        G = np.sum(1 / self.Rk_at(V[..., None] * self.w), axis=-1)
        return (self.K1 + 1 / G) * Q + self.K2 * Q * np.abs(Q)

    def regional_flows(self, Paw: float, Pmus: float, Vk: np.ndarray):
        Pel = Vk / self.Ck
        Rk = self.Rk_at(Vk)
        G = np.sum(1 / Rk)
        S = np.sum(Pel / Rk)
        Q = rohrer_flow(self.K1 + 1 / G, self.K2, Paw + Pmus - S / G)
        return Q, ((Q + S) / G - Pel) / Rk

    def flow(self, Paw: float, Pmus: float, V: float) -> float:
        """Single-volume view: volume distributed ∝ C_k (the quasi-static distribution)."""
        return self.regional_flows(Paw, Pmus, V * self.w)[0]
