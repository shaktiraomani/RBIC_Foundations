"""
Run Cobaya's maximum-likelihood / MAP minimizer for BOTH Exact RBIC and LCDM
across all 4 dataset suites:
  1. Planck + Lensing + DESI DR2 + Pantheon+
  2. Planck + Lensing + DESI DR2 + DES-SN5YR
  3. Planck + Lensing + DESI DR2 + Union3
  4. Planck + Lensing + DESI DR2 + SDSS DR16 (LRG+QSO) + Pantheon+

Initializes each minimizer from the best-fit point of the converged chain
(or LCDM PP+ best-fit) for fast, accurate global chi2_min.
"""

import os
import json
import copy
import yaml
import numpy as np
from cobaya.run import run

os.chdir(r"D:\research\RBIC_Perturbations")
CHAINS_DIR = r"D:\research\RBIC_Perturbations\chains"


def get_chain_bestfit(prefix):
    path = os.path.join(CHAINS_DIR, f"{prefix}.1.txt")
    with open(path) as f:
        header = f.readline().strip().lstrip("#").split()
    d = np.loadtxt(path)
    best_row = d[np.argmin(d[:, 1])]
    sampled = {}
    for col in header[2:]:
        if not col.startswith("chi2") and not col.startswith("minuslogprior") and col not in ("As", "sigma8", "S8", "rdrag", "omegal", "omegam"):
            sampled[col] = float(best_row[header.index(col)])
    return sampled


def make_lcdm_info(rbic_yaml_path):
    info = yaml.safe_load(open(rbic_yaml_path))
    info["theory"] = {
        "camb": {
            "extra_args": {
                "lens_potential_accuracy": 1,
                "dark_energy_model": "ppf",
            }
        }
    }
    info["params"].pop("gamma_T", None)
    info["params"].pop("xi_RB", None)
    return info


SUITES = [
    ("pp", "rbic_exact_cobaya.yaml", "rbic_exact", "lcdm_baseline"),
    ("desy5", "rbic_desy5_cobaya.yaml", "rbic_exact_desy5", "lcdm_baseline"),
    ("union3", "rbic_union3_cobaya.yaml", "rbic_exact_union3", "lcdm_baseline"),
    ("rsd", "rbic_sdss_fs8_cobaya.yaml", "rbic_exact_rsd", "lcdm_baseline"),
]

results = {}

for tag, ypath, rbic_prefix, lcdm_prefix in SUITES:
    print(f"\n==================== SUITE: {tag} ====================", flush=True)
    rbic_bf = get_chain_bestfit(rbic_prefix)
    lcdm_bf = get_chain_bestfit(lcdm_prefix)

    # 1. Minimize Exact RBIC
    info_r = yaml.safe_load(open(ypath))
    for k, v in rbic_bf.items():
        if k in info_r["params"] and isinstance(info_r["params"][k], dict) and "prior" in info_r["params"][k]:
            info_r["params"][k]["ref"] = v
    info_r["sampler"] = {"minimize": {"method": "bobyqa", "override_bobyqa": {"rhobeg": 0.05, "rhoend": 1e-4}, "max_evals": 300}}
    info_r["output"] = os.path.join(CHAINS_DIR, f"min_rbic_{tag}")
    _, prod_r = run(info_r, force=True)
    row_r = prod_r.minimum.data.iloc[0].to_dict()
    chi2_r_val = float(row_r["chi2"])
    print(f"[MIN RBIC {tag}] chi2_min = {chi2_r_val:.3f}", flush=True)

    # 2. Minimize LCDM
    info_l = make_lcdm_info(ypath)
    for k, v in lcdm_bf.items():
        if k in info_l["params"] and isinstance(info_l["params"][k], dict) and "prior" in info_l["params"][k]:
            info_l["params"][k]["ref"] = v
    info_l["sampler"] = {"minimize": {"method": "bobyqa", "override_bobyqa": {"rhobeg": 0.05, "rhoend": 1e-4}, "max_evals": 250}}
    info_l["output"] = os.path.join(CHAINS_DIR, f"min_lcdm_{tag}")
    _, prod_l = run(info_l, force=True)
    row_l = prod_l.minimum.data.iloc[0].to_dict()
    chi2_l_val = float(row_l["chi2"])
    print(f"[MIN LCDM {tag}] chi2_min = {chi2_l_val:.3f}", flush=True)

    dchi2 = chi2_r_val - chi2_l_val
    print(f"[DIFF {tag}] Delta chi2 (RBIC - LCDM) = {dchi2:+.3f}", flush=True)

    results[tag] = {
        "chi2_rbic_min": chi2_r_val,
        "chi2_lcdm_min": chi2_l_val,
        "dchi2": dchi2,
        "rbic_min_params": {k: float(v) for k, v in row_r.items() if isinstance(v, (int, float, np.floating))},
        "lcdm_min_params": {k: float(v) for k, v in row_l.items() if isinstance(v, (int, float, np.floating))},
    }

with open(os.path.join(CHAINS_DIR, "minimizer_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print("\nSaved minimizer_results.json!", flush=True)
