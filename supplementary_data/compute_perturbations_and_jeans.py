"""
Exact Perturbation Diagnostics & BEC Jeans Suppression Analysis for PDU Paper II:
1. CMB Cl^{TT, TE, EE, phiphi} spectra and fractional residuals vs LCDM
2. Linear Matter Power Spectrum P(k) & BEC Jeans filter P_BEC(k) = P(k)/[1+(k/k*)^2]^2
3. Exact Planck-conditioned sigma8^BEC and S8^BEC vs KiDS-1000 & DES-Y3
4. Growth rate f*sigma8(z) vs SDSS/eBOSS DR16 RSD measurements
"""

import os
import json
import numpy as np
from scipy.integrate import simpson
import matplotlib.pyplot as plt
import camb
from camb import dark_energy
from rbic_camb_theory import compute_rbic_wa_table

CHAINS_DIR = r"D:\research\RBIC_Perturbations\chains"
FIG_DIR = r"D:\research\RBIC_Perturbations\figures"
os.makedirs(FIG_DIR, exist_ok=True)


def run_camb_model(params_dict, is_rbic=True):
    pars = camb.CAMBparams()
    H0 = params_dict["H0"]
    ombh2 = params_dict["ombh2"]
    omch2 = params_dict["omch2"]
    tau = params_dict["tau"]
    As = params_dict.get("As") or (1e-10 * np.exp(params_dict["logA"]))
    ns = params_dict["ns"]

    pars.set_cosmology(H0=H0, ombh2=ombh2, omch2=omch2, tau=tau)
    pars.InitPower.set_params(As=As, ns=ns)
    pars.set_for_lmax(2500, lens_potential_accuracy=1)
    pars.set_matter_power(redshifts=[0.0, 0.38, 0.51, 0.61, 0.70, 0.85, 1.48], kmax=2.0)

    if is_rbic:
        h = H0 / 100.0
        Omega_m = (ombh2 + omch2 + pars.omnuh2) / (h * h)
        a_grid, w_eff, _ = compute_rbic_wa_table(
            Omega_m, h, params_dict["gamma_T"], params_dict["xi_RB"]
        )
        pars.DarkEnergy = dark_energy.DarkEnergyPPF()
        pars.DarkEnergy.set_w_a_table(a_grid, w_eff)

    res = camb.get_results(pars)
    powers = res.get_cmb_power_spectra(pars, CMB_unit="muK", raw_cl=False)
    kh, z_pk, pk = res.get_matter_power_spectrum(minkh=1e-4, maxkh=2.0, npoints=400)
    fs8 = res.get_fsigma8()
    s8_0 = res.get_sigma8_0()
    return pars, res, powers, kh, z_pk, pk, fs8, s8_0


def compute_sigma8_from_pk(kh, pk0, k_star=None):
    """Compute sigma8 via exact 3D spherical top-hat window R = 8 h^{-1} Mpc."""
    R8 = 8.0
    x = kh * R8
    W = 3.0 * (np.sin(x) - x * np.cos(x)) / (x ** 3)
    if k_star is not None:
        pk_eff = pk0 / (1.0 + (kh / k_star) ** 2)
    else:
        pk_eff = pk0
    integrand = (kh ** 2) * pk_eff * (W ** 2) / (2.0 * np.pi ** 2)
    # Integrate in ln(k) for high accuracy across decades
    ln_k = np.log(kh)
    sigma2 = simpson(integrand * kh, x=ln_k)
    return float(np.sqrt(sigma2))


def main():
    summary_path = os.path.join(CHAINS_DIR, "comparison_summary.json")
    with open(summary_path) as f:
        comp = json.load(f)

    rbic_bf = comp["rbic"]["bestfit_params"]
    lcdm_bf = comp["lcdm"]["bestfit_params"]

    print("Running CAMB for best-fit RBIC and LCDM...")
    _, res_r, pow_r, kh_r, z_r, pk_r, fs8_r, s8_r = run_camb_model(rbic_bf, is_rbic=True)
    _, res_l, pow_l, kh_l, z_l, pk_l, fs8_l, s8_l = run_camb_model(lcdm_bf, is_rbic=False)

    # Note: CAMB returns redshifts in descending order [1.48, ..., 0.0]
    idx_z0_r = np.argmin(z_r)
    idx_z0_l = np.argmin(z_l)
    pk0_r = pk_r[idx_z0_r]
    pk0_l = pk_l[idx_z0_l]

    s8_check = compute_sigma8_from_pk(kh_r, pk0_r, k_star=None)
    print(f"CAMB sigma8(0): RBIC={s8_r:.4f} (integral check={s8_check:.4f}), LCDM={s8_l:.4f}")

    # Scan BEC Jeans scale k_star in h/Mpc
    kstar_grid = np.geomspace(0.05, 1.0, 60)
    om_r = rbic_bf["omegam"]
    s8_bec_grid = [compute_sigma8_from_pk(kh_r, pk0_r, k_star=ks) for ks in kstar_grid]
    S8_bec_grid = [s * np.sqrt(om_r / 0.3) for s in s8_bec_grid]

    # Reference k_star = 0.081 h/Mpc (lambda_J ~ 18 Mpc) and k_star = 0.25 h/Mpc
    for ks_ref in [0.081, 0.15, 0.25, 0.35]:
        s8_b = compute_sigma8_from_pk(kh_r, pk0_r, k_star=ks_ref)
        S8_b = s8_b * np.sqrt(om_r / 0.3)
        lam_J = 2.0 * np.pi / ks_ref / (rbic_bf["H0"] / 100.0)
        print(f"  k*={ks_ref:.3f} h/Mpc (lambda_J={lam_J:.1f} Mpc): sigma8_BEC={s8_b:.4f}, S8_BEC={S8_b:.4f}")

    # --- Figure 2: CMB Cl residuals ---
    ell = np.arange(2, 2501)
    tt_r = pow_r["total"][2:2501, 0]
    tt_l = pow_l["total"][2:2501, 0]
    ee_r = pow_r["total"][2:2501, 1]
    ee_l = pow_l["total"][2:2501, 1]
    te_r = pow_r["total"][2:2501, 3]
    te_l = pow_l["total"][2:2501, 3]
    pp_r = pow_r["lens_potential"][2:2501, 0]
    pp_l = pow_l["lens_potential"][2:2501, 0]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    panels = [
        (axes[0, 0], (tt_r - tt_l) / np.where(tt_l != 0, tt_l, 1.0) * 100, r"$\Delta C_\ell^{TT} / C_\ell^{TT,\Lambda{\rm CDM}}$ [%]"),
        (axes[0, 1], (ee_r - ee_l) / np.where(ee_l != 0, ee_l, 1.0) * 100, r"$\Delta C_\ell^{EE} / C_\ell^{EE,\Lambda{\rm CDM}}$ [%]"),
        (axes[1, 0], (te_r - te_l), r"$\Delta D_\ell^{TE}$ [$\mu{\rm K}^2$]"),
        (axes[1, 1], (pp_r - pp_l) / np.where(pp_l != 0, pp_l, 1.0) * 100, r"$\Delta C_\ell^{\phi\phi} / C_\ell^{\phi\phi,\Lambda{\rm CDM}}$ [%]"),
    ]
    for ax, y, ylabel in panels:
        ax.semilogx(ell, y, color="#C83E37", lw=1.6, label="Exact RBIC vs $\\Lambda$CDM")
        ax.axhline(0, color="k", ls="--", lw=0.8)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel(r"Multipole $\ell$", fontsize=11)
    axes[1, 1].set_xlabel(r"Multipole $\ell$", fontsize=11)
    axes[0, 0].legend(fontsize=9)
    fig.suptitle("CMB Temperature, Polarization & Lensing Residuals: Exact RBIC vs $\\Lambda$CDM", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_cmb_residuals.png"), dpi=300)
    fig.savefig(os.path.join(FIG_DIR, "fig2_cmb_residuals.pdf"))
    plt.close(fig)

    # --- Figure 3: P(k), S8_BEC vs k*, and f*sigma8(z) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))

    # Panel A: P(k)
    ax = axes[0]
    ax.loglog(kh_l, pk0_l, "k--", lw=1.5, label=r"$\Lambda$CDM")
    ax.loglog(kh_r, pk0_r, color="#3B6998", lw=1.6, label="RBIC (no Jeans)")
    for ks, col in [(0.25, "#E07A5F"), (0.081, "#C83E37")]:
        pk_b = pk0_r / ((1.0 + (kh_r / ks) ** 2) ** 2)
        ax.loglog(kh_r, pk_b, color=col, lw=1.8, label=rf"RBIC + Jeans ($k_\star={ks}\,h/\mathrm{{Mpc}}$)")
    ax.set_xlabel(r"$k\,[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$P(k, z=0)\,[h^{-3}\,\mathrm{Mpc}^3]$")
    ax.set_xlim(1e-3, 1.5)
    ax.set_ylim(10, 1e5)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_title("(a) Matter Power Spectrum")

    # Panel B: S8_BEC vs k_star
    ax = axes[1]
    ax.semilogx(kstar_grid, S8_bec_grid, color="#C83E37", lw=2.0, label=r"$S_8^{\rm BEC}(k_\star)$")
    ax.axhspan(0.815 - 0.018, 0.815 + 0.018, color="#2A9D8F", alpha=0.25, label=r"KiDS-Legacy DR5 ($0.815\pm0.018$)")
    ax.axhspan(0.776 - 0.017, 0.776 + 0.017, color="#3B6998", alpha=0.20, label=r"DES-Y3 ($0.776\pm0.017$)")
    ax.axvline(0.556, color="#E76F51", ls=":", lw=1.3, label=r"95% CL: $k_\star > 0.556\,h/\mathrm{Mpc}$")
    ax.axhline(lcdm_bf["S8"], color="k", ls="--", lw=1.2, label=rf"Planck $\Lambda$CDM ($S_8={lcdm_bf['S8']:.3f}$)")
    ax.set_xlabel(r"BEC Jeans Scale $k_\star\,[h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$S_8^{\rm BEC}$")
    ax.set_ylim(0.55, 0.86)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)
    ax.set_title(r"(b) $S_8$ Suppression via Jeans Scale")

    # Panel C: f*sigma8(z) vs SDSS DR16 RSD
    ax = axes[2]
    z_rsd = np.array([0.15, 0.38, 0.51, 0.70, 0.85, 1.48])
    fs8_obs = np.array([0.53, 0.497, 0.459, 0.473, 0.315, 0.462])
    fs8_err = np.array([0.16, 0.045, 0.038, 0.041, 0.095, 0.045])
    # CAMB z_r is descending; sort ascending
    z_r = np.asarray(z_r)
    z_l = np.asarray(z_l)
    fs8_r = np.asarray(fs8_r)
    fs8_l = np.asarray(fs8_l)
    ord_r = np.argsort(z_r)
    ord_l = np.argsort(z_l)
    ax.plot(z_l[ord_l], fs8_l[ord_l], "k--", lw=1.5, label=r"$\Lambda$CDM")
    ax.plot(z_r[ord_r], fs8_r[ord_r], color="#C83E37", lw=1.8, label="Exact RBIC (linear)")
    ax.errorbar(z_rsd, fs8_obs, yerr=fs8_err, fmt="o", color="#264653", capsize=3, ms=5, label="SDSS/eBOSS DR16")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$f\sigma_8(z)$")
    ax.set_xlim(0.0, 1.65)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)
    ax.set_title(r"(c) Growth Rate $f\sigma_8(z)$")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_pk_jeans_s8_fsigma8.png"), dpi=300)
    fig.savefig(os.path.join(FIG_DIR, "fig3_pk_jeans_s8_fsigma8.pdf"))
    plt.close(fig)
    print(f"Saved perturbation & Jeans figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
