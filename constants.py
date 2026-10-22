"""
constants.py
============
Defines the physical constants, gas properties, and simulation constants.
Usage: `from constants import P_ATM, R_GAS`
Provides the foundational values used across the physics simulation.
"""

from __future__ import annotations



# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
R_GAS: float  = 8.314        # J/(mol·K)
P_ATM: float  = 101_325.0   # Pa
T_BODY: float = 310.0        # K  (37 °C)
T_ROOM: float = 293.0        # K  (20 °C)

# Sevoflurane
SEVO_MW: float       = 200.055   # g/mol
SEVO_PSAT_REF: float = 26_700.0  # Pa at 20 °C
SEVO_PSAT_A: float   = 0.045     # K⁻¹  Antoine-like coefficient
SEVO_TREF: float     = 293.0     # K

# Soda-lime CO₂ capacity  (1 kg ≈ 150 L CO₂ at STP)
STP_MOLAR_VOL: float      = 0.022_414  # m³/mol
CO2_CAPACITY_MOLES: float = (1.0 * 0.150) / STP_MOLAR_VOL   # ≈ 6.69 mol

# Metabolic CO₂ production (adult ≈ 200 mL/min STP)
VCO2_PROD_MOL_S: float = (200e-3 / 60.0 * 1e-3) * P_ATM / (R_GAS * 273.15)


# Metabolic O₂ consumption (adult ≈ 250 mL/min STP, respiratory quotient 0.8)
VO2_CONS_MOL_S: float = (250e-3 / 60.0 * 1e-3) * P_ATM / (R_GAS * 273.15)
