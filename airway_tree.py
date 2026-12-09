"""
airway_tree.py
==============
Population-prior airway tree (Weibel model A, generations 0–23) sized to the
patient's height / sex / age, and lung mechanics derived from it.

What is MEASURED vs INFERRED: a ventilator only sees pressure and flow at the
mouth, so per-generation radii and resistances are never measured — they are
this model's distribution of the measured total resistance (see digital_twin.py).

Resistance of generation g (2^g identical tubes in parallel):
    R_g(Q) = Z · 8 μ L_g / (π r_g⁴) / 2^g,   Z = max(1, 1.85/(4√2) · √(Re·d/L))   (Pedley 1970)
The flow-dependent sum is fitted to Rohrer's form ΔP = K1·Q + K2·Q·|Q|.

Smooth-muscle tone τ ∈ [0, 1] narrows conducting airways: r_g → r_g·(1 − τ·w_g),
w_g = 0 in the respiratory zone (gen ≥ 17) where there is no airway smooth muscle.

Inflation (parenchymal tethering): intraparenchymal airways are pulled open by the lung
tissue around them, so with λ = ((FRC + V)/FRC)^(1/3) the tissue's linear stretch,
    L_g → L_g·λ^βL_g,   d_g → d_g·λ^βd_g
βd = 1 in non-cartilaginous airways (bronchioles, gen ≥ 11, and the acini): laminar R_g ∝ λ⁻³ ∝ 1/V,
i.e. constant specific conductance there (Briscoe & DuBois 1958).  Cartilage makes bronchi
stretch less in calibre (Hughes, Hoppin & Mead 1972); the extrathoracic trachea not at all.
Weibel's dimensions are taken as the FRC (λ = 1) state, as before.
"""
from __future__ import annotations

import math

import numpy as np

from lung import LungMechanics
from utils import cc

# Weibel 1963, model A, at ~3/4 TLC: diameter and length per generation (cm)
WEIBEL_D_CM = np.array([1.80, 1.22, 0.83, 0.56, 0.45, 0.35, 0.28, 0.23, 0.186, 0.154, 0.130, 0.109,
                        0.095, 0.082, 0.074, 0.066, 0.060, 0.054, 0.050, 0.047, 0.045, 0.043, 0.041, 0.041])
WEIBEL_L_CM = np.array([12.0, 4.76, 1.90, 0.76, 1.27, 1.07, 0.90, 0.76, 0.64, 0.54, 0.46, 0.39,
                        0.33, 0.27, 0.23, 0.20, 0.165, 0.141, 0.117, 0.099, 0.083, 0.070, 0.059, 0.050])
N_GEN = len(WEIBEL_D_CM)            # 24 generations: 0 (trachea) … 23 (alveolar sacs)
FIRST_RESPIRATORY_GEN = 17

# Smooth-muscle weight per generation: partial in the cartilaginous trachea/main bronchi,
# full in bronchi and bronchioles, none in the respiratory zone.
TONE_WEIGHT = np.clip(np.interp(np.arange(N_GEN), [0, 3, 14, 16, 17], [0.3, 1.0, 1.0, 0.5, 0.0]), 0, 1)

# ponytail: stretch exponents are a qualitative cartilage profile, not a fitted table — calibration knob.
# Upgrade path: replace d_g(λ) by a transmural-pressure tube law (Lambert et al. 1982) in airway_scale().
BETA_L = np.where(np.arange(N_GEN) == 0, 0.0, 1.0)
BETA_D = np.interp(np.arange(N_GEN), [0, 1, 10, 11], [0.0, 0.5, 0.8, 1.0])
LAMBDA_GRID = np.linspace(0.85, 1.45, 25)       # λ from below FRC to about TLC
_LAM0, _LAM1, _DLAM = float(LAMBDA_GRID[0]), float(LAMBDA_GRID[-1]), float(LAMBDA_GRID[1] - LAMBDA_GRID[0])

MU_AIR = 1.85e-5      # Pa·s (37 °C)
RHO_AIR = 1.12        # kg/m³
FIT_Q = np.linspace(0.05, 1.5, 12) * 1e-3     # m³/s: 0.05–1.5 L/s, the ventilation range
TONE_GRID = np.linspace(0.0, 0.9, 91)

# Fixed series resistances outside the tree (Rohrer K1 cmH₂O·s/L, K2 cmH₂O·s²/L²).
# ponytail: approximate textbook magnitudes for an 8.0 mm tube and chest-wall/tissue;
# replace with the tube's datasheet curve when the twin is fed by a real machine.
ETT_8MM = (1.5, 4.0)
TISSUE = (1.0, 0.0)


def series_si(*elements):
    """Sum of Rohrer elements given in clinical units (K1 cmH₂O·s/L, K2 cmH₂O·s²/L²) → SI."""
    k1 = sum(e[0] for e in elements)
    k2 = sum(e[1] for e in elements)
    return cc.cmh2o_to_pa(k1) / 1e-3, cc.cmh2o_to_pa(k2) / 1e-6


def rohrer_flow(K1: float, K2: float, dp: float) -> float:
    """Q solving K1·Q + K2·Q|Q| = dp (closed form, smooth)."""
    if K2 == 0.0:
        return dp / K1
    return math.copysign((-K1 + math.sqrt(K1 * K1 + 4 * K2 * abs(dp))) / (2 * K2), dp)


def predicted_frc_l(height_cm: float, sex: str, age: float) -> float:
    """ECSC/ERS 1993 reference equation for FRC (L)."""
    h = height_cm / 100.0
    if sex == 'M':
        return 2.34 * h + 0.009 * age - 1.09
    return 2.24 * h + 0.001 * age - 1.00


REF_FRC_L = predicted_frc_l(175.0, 'M', 40.0)


def lung_stretch(frc_m3: float, V):
    """Tissue linear stretch λ at volume V above FRC (scalar or array), clipped to LAMBDA_GRID."""
    return np.clip(np.cbrt((frc_m3 + np.asarray(V, float)) / frc_m3), LAMBDA_GRID[0], LAMBDA_GRID[-1])


def airway_scale(lam, gen):
    """(length factor, diameter factor) of generation(s) `gen` at tissue stretch λ."""
    g = np.minimum(gen, N_GEN - 1)
    lam = np.asarray(lam, float)
    return lam ** BETA_L[g], lam ** BETA_D[g]


class AirwayTree:
    """Symmetric 23-generation tree scaled isotropically by (FRC/FRC_ref)^(1/3)."""

    def __init__(self, height_cm: float = 175.0, sex: str = 'M', age: float = 40.0) -> None:
        if sex not in ('M', 'F'):
            raise ValueError("sex must be 'M' or 'F'")
        self.height_cm, self.sex, self.age = float(height_cm), sex, float(age)
        self.frc_l = predicted_frc_l(height_cm, sex, age)
        self.scale = (self.frc_l / REF_FRC_L) ** (1.0 / 3.0)
        self.d0 = WEIBEL_D_CM * 1e-2 * self.scale     # m
        self.L = WEIBEL_L_CM * 1e-2 * self.scale      # m
        self.n = 2.0 ** np.arange(N_GEN)
        # Rohrer fit of the whole tree on a (tone, λ) grid, all cells in one least-squares solve
        dp = self.generation_dp(FIT_Q[:, None, None], TONE_GRID[None, :, None],
                                LAMBDA_GRID[None, None, :]).sum(axis=-1)        # (Q, T, Λ)
        k = np.linalg.lstsq(np.column_stack([FIT_Q, FIT_Q ** 2]), dp.reshape(len(FIT_Q), -1), rcond=None)[0]
        self._K1_grid, self._K2_grid = (k[i].reshape(len(TONE_GRID), len(LAMBDA_GRID)) for i in (0, 1))

    def diameters(self, tone: float, lam=1.0) -> np.ndarray:
        return self.d0 * (1.0 - tone * TONE_WEIGHT) * airway_scale(lam, np.arange(N_GEN))[1]

    def generation_dp(self, Q, tone, lam=1.0) -> np.ndarray:
        """Pressure drop (Pa) across each generation (last axis) at total flow Q (m³/s, ≥ 0).
        Q, tone and lam broadcast against each other (leading axes)."""
        Q, tone, lam = (np.asarray(x, float)[..., None] for x in (Q, tone, lam))
        sL, sD = airway_scale(lam, np.arange(N_GEN))
        d = self.d0 * (1.0 - tone * TONE_WEIGHT) * sD
        L = self.L * sL
        r = d / 2
        q = Q / self.n                                     # flow per tube
        Re = RHO_AIR * (q / (math.pi * r * r)) * d / MU_AIR
        Z = np.maximum(1.0, 1.85 / (4 * math.sqrt(2)) * np.sqrt(Re * d / L))
        return Z * 8 * MU_AIR * L / (math.pi * r ** 4) * q

    def rohrer_rows(self, tone: float):
        """Tree-only (K1, K2) as functions of λ at this tone: two arrays over LAMBDA_GRID."""
        x = float(np.clip(tone, TONE_GRID[0], TONE_GRID[-1]))
        i = min(int((x - TONE_GRID[0]) / (TONE_GRID[1] - TONE_GRID[0])), len(TONE_GRID) - 2)
        f = (x - TONE_GRID[i]) / (TONE_GRID[i + 1] - TONE_GRID[i])
        return ((1 - f) * self._K1_grid[i] + f * self._K1_grid[i + 1],
                (1 - f) * self._K2_grid[i] + f * self._K2_grid[i + 1])

    def rohrer(self, tone: float, lam: float = 1.0):
        """Tree-only (K1 Pa·s/m³, K2 Pa·s²/m⁶) at tone and tissue stretch λ (precomputed grid)."""
        k1, k2 = self.rohrer_rows(tone)
        return float(np.interp(lam, LAMBDA_GRID, k1)), float(np.interp(lam, LAMBDA_GRID, k2))

    def geometry(self, max_gen: int = 11, angle_deg: float = 35.0):
        """
        Deterministic 3D branching for drawing: returns (segments, gens, parent) where segments is
        (N, 2, 3) start/end points in m, gens the generation and parent the parent index
        (−1 for the trachea; parents precede children).  Each
        daughter pair branches ±angle in a plane rotated 90° from the parent's plane.
        ponytail: symmetric H-tree layout, branches can overlap in deep generations;
        a space-filling (Kitaoka) layout would need a thorax envelope.
        """
        a = math.radians(angle_deg)
        segs, gens, parent = [], [], []
        stack = [(np.zeros(3), np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), 0, -1)]
        while stack:
            p0, u, n, g, par = stack.pop()
            p1 = p0 + u * self.L[g]
            me = len(segs)
            segs.append((p0, p1))
            gens.append(g)
            parent.append(par)
            if g < max_gen:
                for s in (1, -1):
                    child = math.cos(a) * u + s * math.sin(a) * np.cross(n, u)
                    nn = np.cross(child, n)
                    stack.append((p1, child / np.linalg.norm(child), nn / np.linalg.norm(nn), g + 1, me))
        return np.array(segs), np.array(gens), np.array(parent)


class TreeMechanics(LungMechanics):
    """
    LungMechanics whose resistive term comes from the airway tree (+ tube + tissue):
        Paw + Pmus − Pel(V) = K1(τ, λ(V))·Q + K2(τ, λ(V))·Q·|Q|
    The tree's airways widen as the lung inflates (λ, see module doc); tube and tissue do not.
    `tone` can be changed between steps (the plant sets it from the agent PD model).
    K1 / K2 / R attributes are the values at FRC (λ = 1).
    """

    def __init__(self, tree: AirwayTree, C_ml_cmh2o: float = 50.0, E2_cmh2o_l2: float = 0.0,
                 tone: float = 0.1, ett=ETT_8MM, tissue=TISSUE, frc_l: float = None) -> None:
        super().__init__(5.0, C_ml_cmh2o, E2_cmh2o_l2)
        self.tree, self.ett, self.tissue = tree, ett, tissue
        self.frc = (tree.frc_l if frc_l is None else float(frc_l)) * 1e-3    # m³, the λ = 1 volume
        self.K1_fixed, self.K2_fixed = series_si(ett, tissue)
        self.set_tone(tone)

    def with_compliance(self, C_ml_cmh2o: float) -> 'TreeMechanics':
        return TreeMechanics(self.tree, C_ml_cmh2o, self.E2_cmh2o_l2, self.tone, self.ett, self.tissue,
                             self.frc * 1e3)

    def set_tone(self, tone: float) -> None:
        if not (0.0 <= tone <= TONE_GRID[-1]):
            raise ValueError(f"tone={tone} outside [0, {TONE_GRID[-1]}]")
        self.tone = float(tone)
        k1, k2 = self.tree.rohrer_rows(tone)
        self._k1_row, self._k2_row = k1.tolist(), k2.tolist()     # plain lists: fast scalar lookups in flow()
        i0 = float(np.interp(1.0, LAMBDA_GRID, k1)), float(np.interp(1.0, LAMBDA_GRID, k2))
        self.K1, self.K2 = i0[0] + self.K1_fixed, i0[1] + self.K2_fixed
        self.R = self.K1                                   # linear part at FRC, used by tau()
        self.R_cmh2o_s_l = cc.pa_to_cmh2o(self.K1) * 1e-3

    def rohrer_at(self, V):
        """Total (K1, K2) at volume(s) V above FRC."""
        lam = lung_stretch(self.frc, V)
        return (np.interp(lam, LAMBDA_GRID, self._k1_row) + self.K1_fixed,
                np.interp(lam, LAMBDA_GRID, self._k2_row) + self.K2_fixed)

    def resistive_dp(self, Q, V):
        """Airway-opening-to-alveolar pressure drop (Pa) for flow(s) Q at volume(s) V above FRC."""
        k1, k2 = self.rohrer_at(V)
        Q = np.asarray(Q, float)
        return k1 * Q + k2 * Q * np.abs(Q)

    def flow(self, Paw: float, Pmus: float, V: float) -> float:
        # scalar hot path (called every integrator stage): same as rohrer_at, without numpy overhead
        lam = min(max(((self.frc + V) / self.frc) ** (1.0 / 3.0) if self.frc + V > 0 else 0.0,
                      _LAM0), _LAM1)
        x = (lam - _LAM0) / _DLAM
        i = min(int(x), len(LAMBDA_GRID) - 2)
        f = x - i
        r1, r2 = self._k1_row, self._k2_row
        k1 = r1[i] + (r1[i + 1] - r1[i]) * f + self.K1_fixed
        k2 = r2[i] + (r2[i + 1] - r2[i]) * f + self.K2_fixed
        return rohrer_flow(k1, k2, Paw + Pmus - self.elastic_pressure(V))


if __name__ == '__main__':
    t = AirwayTree()
    for tone in (0.0, 0.1, 0.4):
        k1, k2 = t.rohrer(tone)
        print(f"tone {tone}: tree K1 = {cc.pa_to_cmh2o(k1) * 1e-3:.2f} cmH2O·s/L, "
              f"K2 = {cc.pa_to_cmh2o(k2) * 1e-6:.2f} cmH2O·s²/L²")
    dp = t.generation_dp(0.5e-3, 0.0)
    print("share of ΔP at 0.5 L/s, gens 0-5 / 6-16 / 17-23:",
          [round(x, 2) for x in (dp[:6].sum() / dp.sum(), dp[6:17].sum() / dp.sum(), dp[17:].sum() / dp.sum())])
    segs, gens, _ = t.geometry()
    for lam in (1.0, 1.05, 1.1):
        k1, _ = t.rohrer(0.1, lam)
        print(f"λ {lam}: tree K1 = {cc.pa_to_cmh2o(k1) * 1e-3:.2f} cmH2O·s/L")
    print("drawable segments:", len(segs))
