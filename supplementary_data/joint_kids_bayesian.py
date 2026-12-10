"""
Joint Bayesian Marginalization of RBIC (Planck 2018 TT/TE/EE + Lensing + DESI DR2 + Pantheon+)
with KiDS-Legacy DR5 4-bin real-space shear variance (13.5M galaxies, bins 4-6).
Samples inv_kstar = 1/k* in [0, 3.0] h^-1 Mpc (uniform prior; 0 = unsuppressed CDM limit)
using the BEC Jeans filter P_BEC(k) = P_CDM(k) / [1 + (k / k*)^2].
"""

import os
import json
import numpy as np
from scipy.special import j1
from scipy.integrate import simpson
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHAIN_PATH = r"D:\research\RBIC_Perturbations\chains\rbic_exact.1.txt"
KIDS_NPZ = r"D:\research\RBIC_Overleaf_Uploads\RBIC_Foundations_PDU_R2\supplementary_data\kids_legacy_summary.npz"
FIG_DIR = r"D:\research\RBIC_Perturbations\figures"
OUT_JSON = r"D:\research\RBIC_Perturbations\chains\joint_kids_summary.json"
os.makedirs(FIG_DIR, exist_ok=True)


def T_EH(k_hMpc, Om, Ob, h):
    omh2 = Om * h * h
    obh2 = Ob * h * h
    f_b = Ob / Om
    s = 44.5 * np.log(9.83 / omh2) / np.sqrt(1.0 + 10.0 * obh2 ** 0.75)
    ag = 1.0 - 0.328 * np.log(431.0 * omh2) * f_b + 0.38 * np.log(22.3 * omh2) * f_b ** 2
    ge = Om * h * (ag + (1.0 - ag) / (1.0 + (0.43 * k_hMpc * s) ** 4))
    q = k_hMpc * (2.7255 / 2.7) ** 2 / ge
    L0 = np.log(2.0 * np.e + 1.8 * q)
    C0 = 14.2 + 731.0 / (1.0 + 62.5 * q)
    return L0 / (L0 + C0 * q ** 2)


def E_rbic(z, Om, gT, xi):
    z = np.asarray(z, dtype=float)
    a = 1.0 + z
    OL0 = 1.0 - Om
    E = np.sqrt(Om * a ** 3 + OL0)
    for _ in range(10):
        ev = np.exp(-xi * (E - 1.0))
        f = E * E - Om * a ** 3 - OL0 * (a ** gT) * ev
        df = 2 * E + OL0 * (a ** gT) * xi * ev
        E = np.maximum(E - f / df, 1e-6)
    return E


def main():
    with open(CHAIN_PATH) as f:
        header = f.readline().strip().lstrip("#").split()
    data = np.loadtxt(CHAIN_PATH)
    d_post = data[int(0.3 * len(data)):]
    w_base = d_post[:, 0]

    rng = np.random.default_rng(42)
    probs = w_base / w_base.sum()
    idx_sub = rng.choice(len(d_post), size=400, replace=True, p=probs)

    kd = np.load(KIDS_NPZ)
    z_edges = kd["z_edges"]
    z_mids = 0.5 * (z_edges[:-1] + z_edges[1:])
    nz_high = kd["nz_hist"][3:6].sum(axis=0)
    nz_high = nz_high / np.trapezoid(nz_high, z_mids)
    scales_deg = kd["scales_deg"]
    obs_var = kd["excess_var"]
    obs_err = kd["excess_err"]

    C_LIGHT = 299792.458
    z_grid = np.linspace(0.0, 2.2, 120)
    dz = z_grid[1] - z_grid[0]
    ell_grid = np.logspace(1.0, 3.8, 80)
    k_norm = np.logspace(-4, 2, 800)
    x8 = k_norm * 8.0
    W8 = 3.0 * (np.sin(x8) - x8 * np.cos(x8)) / (x8 ** 3)

    inv_k_grid = np.linspace(0.0, 3.0, 61)
    logL_mat = np.zeros((len(idx_sub), len(inv_k_grid)))
    s8_bec_mat = np.zeros((len(idx_sub), len(inv_k_grid)))

    iH0 = header.index("H0")
    iOm = header.index("omegam")
    iObh2 = header.index("ombh2")
    ins = header.index("ns")
    is8 = header.index("sigma8")
    igT = header.index("gamma_T")
    ixi = header.index("xi_RB")

    for m, ii in enumerate(idx_sub):
        row = d_post[ii]
        H0, Om, obh2, ns, sig8, gT, xi = (
            row[iH0], row[iOm], row[iObh2], row[ins], row[is8], row[igT], row[ixi]
        )
        h = H0 / 100.0
        Ob = obh2 / (h * h)
        E_g = E_rbic(z_grid, Om, gT, xi)
        chi_g = np.zeros_like(z_grid)
        chi_g[1:] = np.cumsum(0.5 * (1.0 / E_g[:-1] + 1.0 / E_g[1:]) * dz) * (C_LIGHT / H0)

        a_g = np.linspace(0.05, 1.0, 80)
        da = a_g[1] - a_g[0]
        E_ag = E_rbic(1.0 / a_g - 1.0, Om, gT, xi)
        dlne = np.gradient(np.log(E_ag), np.log(a_g))
        D, Dp = 0.05, 1.0
        Ds = [D]
        for i in range(len(a_g) - 1):
            k1 = (Dp, 1.5 * Om / (a_g[i] ** 5 * E_ag[i] ** 2) * D - (3 / a_g[i] + dlne[i] / a_g[i]) * Dp)
            D += da * k1[0]
            Dp += da * k1[1]
            Ds.append(D)
        Ds = np.array(Ds) / Ds[-1]
        D_of_z = interp1d(1.0 / a_g - 1.0, Ds, fill_value="extrapolate")

        P0_raw = (k_norm ** ns) * (T_EH(k_norm, Om, Ob, h) ** 2)
        sig8_raw = np.sqrt(simpson(k_norm ** 2 * P0_raw * W8 ** 2 / (2 * np.pi ** 2), x=k_norm))
        A = (sig8 / sig8_raw) ** 2

        nz_interp = np.interp(z_grid, z_mids, nz_high, left=0.0, right=0.0)
        n_chi = nz_interp * (H0 * E_g / C_LIGHT)
        W_chi = np.zeros_like(chi_g)
        for i in range(1, len(chi_g)):
            ci = chi_g[i]
            tail = (chi_g[i:] - ci) / np.maximum(chi_g[i:], 1e-9)
            W_chi[i] = 1.5 * Om * ((H0 / C_LIGHT) ** 2) * (1.0 + z_grid[i]) * ci * np.trapezoid(n_chi[i:] * tail, chi_g[i:])

        k_mat = (ell_grid[:, None] + 0.5) / np.maximum(chi_g[None, 1:], 1.0) / h
        Plin = A * (k_mat ** ns) * (T_EH(k_mat, Om, Ob, h) ** 2) * (D_of_z(z_grid[None, 1:]) ** 2)
        D2L = (k_mat ** 3) * Plin / (2.0 * np.pi ** 2)
        Pnl0 = Plin * np.where(D2L > 0.05, (1.0 + 1.2 * D2L) / (1.0 + 0.12 * (D2L ** 0.4)), 1.0)
        geom = (W_chi[None, 1:] ** 2 / chi_g[None, 1:] ** 2) / (h ** 3)

        for j_k, invk in enumerate(inv_k_grid):
            Pnl = Pnl0 / (1.0 + (k_mat * invk) ** 2)
            Cell = np.trapezoid(geom * Pnl, chi_g[1:], axis=1)
            preds = np.array([
                np.trapezoid(
                    ell_grid * Cell * ((2.0 * j1(ell_grid * (np.deg2rad(td) / np.sqrt(np.pi))) / (ell_grid * (np.deg2rad(td) / np.sqrt(np.pi)))) ** 2) / (2 * np.pi),
                    ell_grid
                )
                for td in scales_deg
            ])
            logL_mat[m, j_k] = -0.5 * np.sum(((obs_var - preds) / obs_err) ** 2)
            P0_f = A * P0_raw / (1.0 + (k_norm * invk) ** 2)
            s8_b = np.sqrt(simpson(k_norm ** 2 * P0_f * W8 ** 2 / (2 * np.pi ** 2), x=k_norm))
            s8_bec_mat[m, j_k] = s8_b * np.sqrt(Om / 0.3)

    L_max = logL_mat.max()
    w_joint = np.exp(logL_mat - L_max)
    p_invk = w_joint.mean(axis=0)
    p_invk /= p_invk.sum()
    cdf_invk = np.cumsum(p_invk)
    q16, q50, q84, q95 = np.interp([0.16, 0.50, 0.84, 0.95], cdf_invk, inv_k_grid)
    best_j = int(np.argmax(p_invk))

    s8_flat = s8_bec_mat.ravel()
    w_flat = w_joint.ravel()
    w_flat /= w_flat.sum()
    idx_s = np.argsort(s8_flat)
    cdf_s = np.cumsum(w_flat[idx_s])
    s16, s50, s84 = np.interp([0.16, 0.50, 0.84], cdf_s, s8_flat[idx_s])

    chi2_cdm_mean = float(-2.0 * np.log(np.exp(logL_mat[:, 0]).mean()))
    chi2_best_mean = float(-2.0 * np.log(np.exp(logL_mat[:, best_j]).mean()))

    summary = {
        "n_planck_draws": int(len(idx_sub)),
        "best_inv_kstar": float(inv_k_grid[best_j]),
        "best_kstar_hMpc": float(1.0 / max(inv_k_grid[best_j], 1e-6)),
        "inv_kstar_q50": float(q50),
        "inv_kstar_err_plus": float(q84 - q50),
        "inv_kstar_err_minus": float(q50 - q16),
        "inv_kstar_q95": float(q95),
        "kstar_95_lower_hMpc": float(1.0 / q95),
        "S8_BEC_q50": float(s50),
        "S8_BEC_err_plus": float(s84 - s50),
        "S8_BEC_err_minus": float(s50 - s16),
        "chi2_KiDS_CDM_marginalized": chi2_cdm_mean,
        "chi2_KiDS_best_marginalized": chi2_best_mean,
        "dchi2_KiDS": float(chi2_best_mean - chi2_cdm_mean),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    # Plot 2-panel posterior figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    ax.plot(inv_k_grid, p_invk / p_invk.max(), color="#C83E37", lw=2.2, label="Joint Planck+DESI+PP++KiDS-DR5")
    ax.axvline(inv_k_grid[best_j], color="#C83E37", ls="--", lw=1.2, label=rf"Peak $k_\star = {1.0/inv_k_grid[best_j]:.2f}\,h/\mathrm{{Mpc}}$")
    ax.axvline(q95, color="k", ls=":", lw=1.3, label=rf"95% CL: $k_\star > {1.0/q95:.2f}\,h/\mathrm{{Mpc}}$")
    ax.axvline(0.0, color="#264653", ls="-.", lw=1.2, label=r"$\Lambda$CDM ($k_\star^{-1}=0$)")
    ax.set_xlabel(r"Inverse Jeans Scale $k_\star^{-1}\;[h^{-1}\,\mathrm{Mpc}]$")
    ax.set_ylabel("Normalized Posterior")
    ax.set_title(r"(a) Joint Marginalized Posterior on $k_\star^{-1}$")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    bins = np.linspace(0.75, 0.86, 45)
    hist_vals, edges = np.histogram(s8_flat, bins=bins, weights=w_flat, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax.plot(centers, hist_vals / hist_vals.max(), color="#C83E37", lw=2.2, label=rf"Joint $S_8^{{\rm BEC}} = {s50:.3f}^{{+{s84-s50:.3f}}}_{{-{s50-s16:.3f}}}$")
    ax.axvspan(0.815 - 0.018, 0.815 + 0.018, color="#2A9D8F", alpha=0.25, label=r"KiDS-Legacy DR5 ($0.815 \pm 0.018$)")
    ax.axvspan(0.8293 - 0.0097, 0.8293 + 0.0097, color="#3B6998", alpha=0.20, label=r"RBIC Linear ($0.829 \pm 0.010$)")
    ax.set_xlabel(r"$S_8^{\rm BEC}$")
    ax.set_ylabel("Normalized Posterior")
    ax.set_title(r"(b) Marginalized $S_8^{\rm BEC}$ vs.\ KiDS-Legacy DR5")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_joint_kids_posterior.png"), dpi=300)
    fig.savefig(os.path.join(FIG_DIR, "fig4_joint_kids_posterior.pdf"))
    plt.close(fig)
    print("Saved fig4_joint_kids_posterior!")


if __name__ == "__main__":
    main()
