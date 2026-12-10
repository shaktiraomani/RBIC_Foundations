"""
Exact RBIC Cobaya Theory Class (subclassing Cobaya's native CAMB).

Provides all standard CAMB outputs (Cl, Pk_interpolator, angular_diameter_distance,
Hubble, fsigma8, sigma8, rdrag, etc.) while injecting the exact RBIC dark-energy
equation-of-state table w_eff(a) into CAMB's DarkEnergyPPF module for every sample.
"""

import numpy as np
from cobaya.theories.camb.camb import CAMB, CambTransfers


def compute_rbic_wa_table(Omega_m, h, gamma_T, xi_RB, n_pts=400):
    """
    Solve the exact RBIC modified Friedmann equation:
        E^2 = Omega_m (1+z)^3 + Omega_r (1+z)^4
              + Omega_L0 (1+z)^{gamma_T} exp[-xi_RB (E - 1)]
    using vectorized Newton-Raphson, and return (a_grid, w_eff) for CAMB PPF.
    """
    a_grid = np.geomspace(1e-4, 1.0, n_pts)
    zp1 = 1.0 / a_grid  # 1 + z, decreasing from 1e4 to 1.0

    Omega_gamma = 2.469e-5 / (h * h)
    Omega_r = Omega_gamma * (1.0 + 0.2271 * 3.044)
    Omega_L0 = max(1.0 - Omega_m - Omega_r, 1e-6)

    base = Omega_m * (zp1 ** 3) + Omega_r * (zp1 ** 4)
    # Clamp (1+z)^gamma_T to prevent float overflow at z=1e4; Boltzmann factor kills DE there anyway
    zp1_g = np.minimum(zp1 ** gamma_T, 1e15)
    pref = Omega_L0 * zp1_g

    # Vectorized Newton-Raphson for f(E) = E^2 - base - pref * exp(-xi_RB*(E-1)) = 0
    # Initial guess: exact LCDM-like E
    E = np.sqrt(base + Omega_L0)
    for _ in range(15):
        # Clamp exponent to avoid underflow/overflow
        arg = np.clip(-xi_RB * (E - 1.0), -700.0, 50.0)
        de_term = pref * np.exp(arg)
        f = E * E - base - de_term
        df = 2.0 * E + xi_RB * de_term
        step = f / df
        E = np.maximum(E - step, 0.1)
        if np.max(np.abs(step / E)) < 1e-12:
            break

    # Exact analytical derivative dE/dz from implicit differentiation:
    # 2 E dE/dz = d(base)/dz + de_term * (gamma_T/(1+z) - xi_RB dE/dz)
    arg = np.clip(-xi_RB * (E - 1.0), -700.0, 50.0)
    de_term = pref * np.exp(arg)
    d_base = 3.0 * Omega_m * (zp1 ** 2) + 4.0 * Omega_r * (zp1 ** 3)
    dE_dz = (d_base + de_term * (gamma_T / zp1)) / (2.0 * E + xi_RB * de_term)

    w_eff = -1.0 + (1.0 / 3.0) * (gamma_T - xi_RB * zp1 * dE_dz)
    # Physical clamp for CAMB PPF stability at early times where rho_DE -> 0 exponentially
    w_eff = np.clip(w_eff, -3.0, 1.0)
    return a_grid, w_eff, E


class RBICTransfers(CambTransfers):
    """Helper theory extending CambTransfers to accept RBIC parameters gamma_T and xi_RB."""

    def get_can_support_params(self):
        return super().get_can_support_params() | {"gamma_T", "xi_RB"}


class RBICCAMB(CAMB):
    """Cobaya Theory subclassing CAMB to inject exact RBIC w_eff(a) into DarkEnergyPPF."""

    def get_helper_theories(self):
        self._camb_transfers = RBICTransfers(
            self,
            "camb.transfers",
            {"stop_at_error": self.stop_at_error},
            timing=self.timer,
        )
        self._camb_transfers.requires = self._transfer_requires
        return {"camb.transfers": self._camb_transfers}

    def set(self, params_values_dict, state):
        clean_dict = dict(params_values_dict)
        gamma_T = float(clean_dict.pop("gamma_T", 0.0))
        xi_RB = float(clean_dict.pop("xi_RB", 0.0))

        params = super().set(clean_dict, state)
        if params is not None:
            h = params.H0 / 100.0
            Omega_m = (params.ombh2 + params.omch2 + params.omnuh2) / (h * h)
            a_grid, w_eff, _ = compute_rbic_wa_table(Omega_m, h, gamma_T, xi_RB)
            params.DarkEnergy.set_w_a_table(a_grid, w_eff)
        return params
