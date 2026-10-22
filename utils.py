"""
utils.py
========
Utility classes and helpers for the simulation.
Usage: `from utils import cc`
Provides `ClinicalConverter` (alias `cc`) to easily convert SI units to clinical units (e.g., cmH2O to Pa, mL to m3).
"""
from __future__ import annotations

from constants import *

# 1.  ClinicalConverter
# ---------------------------------------------------------------------------

class ClinicalConverter:
    """Static helpers – SI ↔ clinical units."""

    @staticmethod
    def cmh2o_to_pa(v: float) -> float:  return v * 98.0665
    @staticmethod
    def pa_to_cmh2o(v: float) -> float:  return v / 98.0665
    @staticmethod
    def ml_to_m3(v: float)    -> float:  return v * 1.0e-6
    @staticmethod
    def m3_to_ml(v: float)    -> float:  return v / 1.0e-6
    @staticmethod
    def lpm_to_m3s(v: float)  -> float:  return v / 60_000.0
    @staticmethod
    def m3s_to_lpm(v: float)  -> float:  return v * 60_000.0
    @staticmethod
    def lps_to_m3s(v: float)  -> float:  return v * 1.0e-3
    @staticmethod
    def pa_to_bar(v: float)   -> float:  return v / 1.0e5


cc = ClinicalConverter


# ---------------------------------------------------------------------------
