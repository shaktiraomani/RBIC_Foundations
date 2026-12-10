"""
Publication-grade MCMC Chain Analysis & GetDist Corner Plot Generator
Compares Exact RBIC (rbic_exact) vs LCDM Baseline (lcdm_baseline)
on Planck 2018 TT/TE/EE + Lensing + DESI DR2 BAO + Pantheon+.
"""

import os
import json
import numpy as np
from getdist import MCSamples, plots
import matplotlib.pyplot as plt

CHAINS_DIR = r"D:\research\RBIC_Perturbations\chains"
FIG_DIR = r"D:\research\RBIC_Perturbations\figures"
os.makedirs(FIG_DIR, exist_ok=True)

LATEX_MAP = {
    "H0": r"H_0",
    "ombh2": r"\Omega_b h^2",
    "omch2": r"\Omega_c h^2",
    "tau": r"\tau",
    "logA": r"\ln(10^{10} A_s)",
    "ns": r"n_s",
    "gamma_T": r"\gamma_T",
    "xi_RB": r"\xi_{\rm RB}",
    "A_planck": r"A_{\rm Planck}",
    "sigma8": r"\sigma_8",
    "S8": r"S_8",
    "rdrag": r"r_{\rm drag}",
    "omegal": r"\Omega_\Lambda",
    "omegam": r"\Omega_m",
}


def load_cobaya_chain_as_mcsamples(prefix, label, burn_frac=0.3):
    chain_path = os.path.join(CHAINS_DIR, f"{prefix}.1.txt")
    if not os.path.exists(chain_path):
        raise FileNotFoundError(f"Chain not found: {chain_path}")

    with open(chain_path, "r") as f:
        header = f.readline().strip().lstrip("#").split()

    data = np.loadtxt(chain_path)
    burn = int(burn_frac * len(data))
    d = data[burn:]

    weights = d[:, 0]
    loglikes = d[:, 1]  # -logpost

    # Columns after weight and minuslogpost
    param_cols = header[2:]
    samples_mat = d[:, 2:]

    # Filter out chi2__ and minuslogprior columns for GetDist parameter list
    keep_idx = [
        i for i, col in enumerate(param_cols)
        if not col.startswith("chi2") and not col.startswith("minuslogprior") and col != "As"
    ]
    names = [param_cols[i] for i in keep_idx]
    labels = [LATEX_MAP.get(n, n) for n in names]
    mat = samples_mat[:, keep_idx]

    # Ensure S8 exists if sigma8 and omegam are present
    if "S8" not in names and "sigma8" in names and "omegam" in names:
        i_s8 = names.index("sigma8")
        i_om = names.index("omegam")
        s8_col = mat[:, i_s8] * np.sqrt(mat[:, i_om] / 0.3)
        mat = np.column_stack([mat, s8_col])
        names.append("S8")
        labels.append(r"S_8")

    mc = MCSamples(samples=mat, weights=weights, loglikes=loglikes, names=names, labels=labels, label=label)
    return mc, header, d


def weighted_quantiles(arr, weights, qs=(0.16, 0.50, 0.84, 0.95)):
    mean = np.average(arr, weights=weights)
    std = np.sqrt(np.average((arr - mean) ** 2, weights=weights))
    idx = np.argsort(arr)
    cdf = np.cumsum(weights[idx]) / np.sum(weights)
    vals = np.interp(qs, cdf, arr[idx])
    return mean, std, vals


def summarize_chain(prefix, label):
    mc, header, d = load_cobaya_chain_as_mcsamples(prefix, label)
    w = d[:, 0]
    best_idx = np.argmin(d[:, 1])
    best_row = d[best_idx]

    summary = {
        "label": label,
        "n_samples_total": int(len(d) / 0.7),
        "n_samples_post_burn": int(len(d)),
        "best_minuslogpost": float(best_row[1]),
        "best_chi2_total": float(best_row[header.index("chi2")]) if "chi2" in header else float(2.0 * best_row[1]),
        "params": {},
        "bestfit_params": {},
        "chi2_breakdown_bestfit": {},
        "chi2_breakdown_mean": {},
    }

    for col in header[2:]:
        idx = header.index(col)
        if col.startswith("chi2"):
            summary["chi2_breakdown_bestfit"][col] = float(best_row[idx])
            summary["chi2_breakdown_mean"][col] = float(np.average(d[:, idx], weights=w))
        elif not col.startswith("minuslogprior"):
            mean, std, qs = weighted_quantiles(d[:, idx], w)
            summary["params"][col] = {
                "mean": float(mean),
                "std": float(std),
                "q16": float(qs[0]),
                "median": float(qs[1]),
                "q84": float(qs[2]),
                "q95": float(qs[3]),
            }
            summary["bestfit_params"][col] = float(best_row[idx])

    if "S8" not in summary["params"] and "sigma8" in header and "omegam" in header:
        s8_arr = d[:, header.index("sigma8")] * np.sqrt(d[:, header.index("omegam")] / 0.3)
        mean, std, qs = weighted_quantiles(s8_arr, w)
        summary["params"]["S8"] = {
            "mean": float(mean), "std": float(std),
            "q16": float(qs[0]), "median": float(qs[1]), "q84": float(qs[2]), "q95": float(qs[3]),
        }
        summary["bestfit_params"]["S8"] = float(best_row[header.index("sigma8")] * np.sqrt(best_row[header.index("omegam")] / 0.3))

    return mc, summary


def main():
    rbic_mc, rbic_sum = summarize_chain("rbic_exact", "RBIC (Exact $w_{\\rm eff}(a)$)")
    lcdm_mc, lcdm_sum = summarize_chain("lcdm_baseline", "$\\Lambda$CDM")

    # Model comparison (N_data: Planck lowl TT (29) + lowl EE (29) + highl lite (613) + lensing (9) + DESI DR2 (13) + Pantheon+ (1590) ~ 2283)
    # Using standard delta_k = 2 (gamma_T, xi_RB)
    chi2_rbic = rbic_sum["best_chi2_total"]
    chi2_lcdm = lcdm_sum["best_chi2_total"]
    d_chi2 = chi2_rbic - chi2_lcdm
    d_aic = d_chi2 + 2 * 2
    N_eff = 2283
    d_bic = d_chi2 + 2 * np.log(N_eff)

    print("=" * 72)
    print("EXACT RBIC vs LCDM — FULL PERTURBATION MODEL COMPARISON")
    print("=" * 72)
    print(f"Best-fit chi2 (LCDM) : {chi2_lcdm:.3f}")
    print(f"Best-fit chi2 (RBIC) : {chi2_rbic:.3f}")
    print(f"Delta chi2 (RBIC-LCDM): {d_chi2:+.3f}")
    print(f"Delta AIC             : {d_aic:+.3f} (k_extra = 2)")
    print(f"Delta BIC             : {d_bic:+.3f} (N_eff ~ {N_eff})")
    print("-" * 72)
    print("Per-likelihood best-fit chi2:")
    for k in rbic_sum["chi2_breakdown_bestfit"]:
        v_r = rbic_sum["chi2_breakdown_bestfit"][k]
        v_l = lcdm_sum["chi2_breakdown_bestfit"].get(k, np.nan)
        print(f"  {k:48s}: RBIC={v_r:8.3f} | LCDM={v_l:8.3f} | diff={v_r - v_l:+.3f}")

    print("-" * 72)
    print("Parameter Constraints (Mean +/- 1sigma):")
    for p in ["H0", "ombh2", "omch2", "tau", "ns", "omegam", "sigma8", "S8", "rdrag", "gamma_T", "xi_RB"]:
        if p in rbic_sum["params"]:
            rp = rbic_sum["params"][p]
            lp = lcdm_sum["params"].get(p)
            l_str = f"{lp['mean']:.5f} +/- {lp['std']:.5f}" if lp else "---"
            print(f"  {p:10s}: RBIC = {rp['mean']:.5f} +/- {rp['std']:.5f} (95%<{rp['q95']:.4f}) | LCDM = {l_str}")

    out_json = os.path.join(CHAINS_DIR, "comparison_summary.json")
    with open(out_json, "w") as f:
        json.dump({
            "rbic": rbic_sum,
            "lcdm": lcdm_sum,
            "delta_chi2": float(d_chi2),
            "delta_aic": float(d_aic),
            "delta_bic": float(d_bic),
        }, f, indent=2)
    print(f"\nSaved JSON summary: {out_json}")

    # Corner Plot 1: Cosmological parameters comparison (RBIC vs LCDM)
    g = plots.get_subplot_plotter(width_inch=9)
    g.settings.figure_legend_frame = True
    g.settings.axes_fontsize = 11
    g.settings.lab_fontsize = 13
    g.settings.legend_fontsize = 12
    g.triangle_plot(
        [lcdm_mc, rbic_mc],
        ["H0", "omegam", "sigma8", "S8", "rdrag"],
        filled=True,
        contour_colors=["#3B6998", "#C83E37"],
        legend_labels=[r"$\Lambda$CDM (Planck+DESI+Pantheon+)", r"RBIC Exact $w_{\rm eff}(a)$"],
    )
    fig1_png = os.path.join(FIG_DIR, "fig1_rbic_vs_lcdm_corner.png")
    fig1_pdf = os.path.join(FIG_DIR, "fig1_rbic_vs_lcdm_corner.pdf")
    g.export(fig1_png)
    g.export(fig1_pdf)
    print(f"Saved corner plot 1: {fig1_png}")

    # Corner Plot 2: RBIC parameters + S8/H0
    g2 = plots.get_subplot_plotter(width_inch=8)
    g2.settings.figure_legend_frame = True
    g2.triangle_plot(
        [rbic_mc],
        ["gamma_T", "xi_RB", "H0", "omegam", "S8"],
        filled=True,
        contour_colors=["#C83E37"],
        legend_labels=[r"RBIC Exact $w_{\rm eff}(a)$ (68% & 95% CL)"],
    )
    fig2_png = os.path.join(FIG_DIR, "fig1b_rbic_params_corner.png")
    fig2_pdf = os.path.join(FIG_DIR, "fig1b_rbic_params_corner.pdf")
    g2.export(fig2_png)
    g2.export(fig2_pdf)
    print(f"Saved corner plot 2: {fig2_png}")


if __name__ == "__main__":
    main()
