import os, sys
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", _d) for _d in ("features", "train", "eval", "rf_occlusion", "demo", "figures")]
import json
import numpy as np
OLD = os.path.join(os.environ.get("OUT_DIR", "out"), "scaleup_crossenv/results")
OUT_DIR = os.path.join(os.environ.get("OUT_DIR", "out"), "e1_centered")
FRESH = ["S29", "S30", "S39", "S40"]

def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def boot_ci_subj(d, subj, n=10000, seed=0):
    rng = np.random.default_rng(seed); S = sorted(set(subj))
    sums = np.array([d[subj == s].sum() for s in S]); cnts = np.array([(subj == s).sum() for s in S])
    idx = rng.integers(0, len(S), (n, len(S)))
    m = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def mpjpe_seq(P, G):
    return 1000 * np.linalg.norm(P - G, axis=-1).mean((1, 2))

def stats(a, b, subj, na, nb):
    d = b - a
    return {na: float(a.mean()), nb: float(b.mean()), "diff_mean": float(d.mean()), "ci95_seq": boot_ci(d),
            "ci95_subj": boot_ci_subj(d, subj), "frac_seq_improved": float((d < 0).mean()),
            "n_subj_improved": f"{sum(d[subj == s].mean() < 0 for s in sorted(set(subj)))}/{len(set(subj))}"}

out = {}
for P in ["cross40", "loeo_E01", "loeo_E02", "loeo_E03", "loeo_E04"]:
    zo, zc = np.load(f"{OLD}/preds_s9_{P}_mmw.npz"), np.load(f"{OUT_DIR}/results/preds_s10_{P}_mmwc.npz")
    po, pc = np.load(f"{OLD}/perseq_s9_{P}_mmw.npz"), np.load(f"{OUT_DIR}/results/perseq_s10_{P}_mmwc.npz")
    assert (po["seq"] == pc["seq"]).all() and np.array_equal(zo["gt"], zc["gt"])
    G = zo["gt"]; subj = po["subj"]; o = out[P] = {}
    mk = {"all": np.ones(len(subj), bool)}
    if P == "cross40":
        mk["fresh"] = np.isin(subj, FRESH); mk["old4"] = ~mk["fresh"]
    rows = [("RF only", "-")] + [("RGB+RF", c) for c in ["clean", "dark", "blackout75"]]
    for mname, c in rows:
        a, b = mpjpe_seq(zo[f"{mname}|{c}"], G), mpjpe_seq(zc[f"{mname}|{c}"], G)
        o[f"{mname}|{c}"] = {k: stats(a[m], b[m], subj[m], "mmw_s9", "mmwc_s10") for k, m in mk.items()}

    r, f = mpjpe_seq(zc["RGB|clean"], G), mpjpe_seq(zc["RGB+RF|clean"], G)
    o["mmwc_fusion_vs_RGB|clean"] = stats(r, f, subj, "RGB", "RGB+mmwc")
    r, f = mpjpe_seq(zo["RGB|clean"], G), mpjpe_seq(zo["RGB+RF|clean"], G)
    o["mmw_fusion_vs_RGB|clean"] = stats(r, f, subj, "RGB", "RGB+mmw")
json.dump(out, open(f"{OUT_DIR}/results/results_s10b_ci.json", "w"), indent=1)
print(json.dumps(out, indent=1))
