import json
from analyze_chains import summarize_chain

chains = [
    ("lcdm_baseline", "LCDM (Planck+DESI+PP+)"),
    ("rbic_exact", "RBIC Exact (Planck+DESI+PP+)"),
    ("rbic_exact_desy5", "RBIC Exact (Planck+DESI+DESY5)"),
    ("rbic_exact_union3", "RBIC Exact (Planck+DESI+Union3)"),
    ("rbic_exact_rsd", "RBIC Exact (Planck+DESI+SDSS_RSD+PP+)"),
]

out = {}
for prefix, label in chains:
    _, s = summarize_chain(prefix, label)
    out[prefix] = s
    p = s["params"]
    print(f"=== {label} ===")
    print(f"  N_post_burn={s['n_samples_post_burn']}, chi2_min={s['best_chi2_total']:.3f}")
    for k in ["H0", "omegam", "sigma8", "S8", "rdrag", "gamma_T", "xi_RB"]:
        if k in p:
            print(f"  {k:8s}: {p[k]['mean']:.5f} +/- {p[k]['std']:.5f}")
    print("  chi2_breakdown_bestfit:", {k: round(v, 3) for k, v in s["chi2_breakdown_bestfit"].items()})

with open(r"D:\research\RBIC_Perturbations\chains\all_chains_summary.json", "w") as f:
    json.dump(out, f, indent=2)
print("Saved all_chains_summary.json!")
