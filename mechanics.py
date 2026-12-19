"""Engineering equations that are compared with the ML models (units: mm, MPa, kN)."""
import numpy as np


def aci_shear(b, d, fc, rho):
    """ACI 318-19 shear strength of a beam without stirrups in kN; rho in %."""
    size = min(np.sqrt(2 / (1 + 0.004 * d)), 1)
    return min(0.66 * size * (rho / 100) ** (1 / 3), 0.42) * min(np.sqrt(fc), 8.3) * b * d / 1000


def column_ratio(circular, D, B, L, fc, P, rho, fy, hoop, fyt):
    """Shear force at flexural yielding divided by the shear capacity of a column; rho and hoop in %."""
    Ag = np.pi / 4 * D ** 2 if circular else B * D
    N = 1000 * P
    M = (0.3 if circular else 0.4) * rho / 100 * Ag * fy * D + 0.5 * max(N, 0) * D * max(1 - N / (0.85 * fc * Ag), 0)
    V = max(0.17 * (1 + N / (14 * Ag)), 0) * np.sqrt(fc) * 0.8 * Ag + hoop / 100 * B * fyt * 0.8 * D
    return M / L / V
